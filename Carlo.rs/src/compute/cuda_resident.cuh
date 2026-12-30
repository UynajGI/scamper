#pragma once

// Included by cuda_worker.cpp after the shared framing and CUDA helpers.
#include <array>
#include <cstring>
#include "cuda_random.cuh"
#include "cuda_sparse.cuh"
#include "cuda_components.cuh"
#include "cuda_kernel.cuh"
#include "cuda_streams.cuh"

namespace {
__global__ void carlo_binary(double* out, const double* a, const double* b, int n,
                             bool multiply, double scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < static_cast<unsigned>(n)) out[i] = multiply ? a[i] * b[i] : scale * a[i] + b[i];
}

__global__ void carlo_scale_complex(double* out, const double* src, const double* factors, int words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < static_cast<unsigned>(words)) out[i] = src[i] * factors[i / 2];
}

__global__ void carlo_power(double* out, const double* src, int count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned>(count)) return;
    const double x = src[2 * i], y = src[2 * i + 1];
    out[2 * i] = fma(x, x, __dmul_rn(y, y));
    out[2 * i + 1] = 0.0;
}

class ResidentWorker {
public:
    ResidentWorker() = default;
    ResidentWorker(const ResidentWorker&) = delete;
    ResidentWorker& operator=(const ResidentWorker&) = delete;

    ~ResidentWorker() {
        if (stream_) cudaStreamSynchronize(stream_);
        release_fft();
        if (blas_) cublasDestroy(blas_);
        if (arena_) cudaFree(arena_);
        for (auto event : copied_) if (event) cudaEventDestroy(event);
        if (host_) cudaFreeHost(host_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void run() {
        elements_ = positive_int(read_le<uint64_t>());
        const size_t bytes = array_bytes(1, elements_, sizeof(double));
        page_ = std::min(8192, elements_);
        cudaDeviceProp device{};
        select_device(device);
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        check(cublasCreate(&blas_), "cublasCreate");
        check(cublasSetStream(blas_, stream_), "cublasSetStream");
        check(cudaMalloc(&arena_, bytes), "cudaMalloc(arena)");
        check(cudaMallocHost(&host_, page_ * sizeof(double)), "cudaMallocHost");
        check(cudaMemsetAsync(arena_, 0, bytes, stream_), "cudaMemsetAsync");
        check(cudaStreamSynchronize(stream_), "arena initialization");

        static_assert(sizeof(device.name) == 256);
        write_exact("RDY!", 4);
        write_exact(device.name, sizeof(device.name));
        flush();

        char tag[4];
        while (read_exact(tag, sizeof(tag), true)) {
            execute(std::string_view(tag, sizeof(tag)));
            flush();
        }
    }

private:
    double* range(uint64_t offset, uint64_t count) const {
        const uint64_t capacity = elements_;
        if (offset > capacity || count > capacity - offset) {
            throw std::runtime_error("CR01 range outside arena");
        }
        return arena_ + offset;
    }

    const double* input(uint64_t offset, uint64_t count, uint64_t dst, uint64_t written) const {
        const double* ptr = range(offset, count);
        // Both ranges are in the arena, so their exclusive ends cannot overflow.
        if (offset < dst + written && dst < offset + count) {
            throw std::runtime_error("CR01 output overlaps input");
        }
        return ptr;
    }

    static void reserved(uint64_t bits) {
        if (bits) throw std::runtime_error("nonzero CR01 reserved field");
    }

    void transfer(double* ptr, size_t count, bool upload) {
        // Split only large transfers so the pinned allocation stays within the session budget.
        const size_t chunk = count <= page_ ? page_ : page_ / 2;
        const size_t chunks = 1 + (count - 1) / chunk;
        const auto bytes = [&](size_t i) {
            return std::min(chunk, count - i * chunk) * sizeof(double);
        };
        const auto page = [&](size_t i) { return host_ + (i % 2) * chunk; };
        const auto wait = [&](size_t i) {
            check(cudaEventSynchronize(copied_[i % 2]), "CR01 transfer");
        };
        const auto enqueue = [&](size_t i) {
            auto& event = copied_[i % 2];
            if (!event) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "transfer event");
            double* device = ptr + i * chunk;
            if (upload) {
                check(cudaMemcpyAsync(device, page(i), bytes(i), cudaMemcpyHostToDevice, stream_), "upload");
            } else {
                check(cudaMemcpyAsync(page(i), device, bytes(i), cudaMemcpyDeviceToHost, stream_), "download");
            }
            check(cudaEventRecord(event, stream_), "record transfer");
        };
        if (upload) {
            for (size_t i = 0; i < chunks; ++i) {
                if (i >= 2) wait(i - 2);
                read_exact(page(i), bytes(i));
                enqueue(i);
            }
            wait(chunks - 1);
            return;
        }
        enqueue(0);
        for (size_t i = 0; i < chunks; ++i) {
            if (i + 1 < chunks) enqueue(i + 1);
            wait(i);
            if (i == 0) write_exact("DATA", 4);
            write_exact(page(i), bytes(i));
        }
    }

    void release_fft() noexcept {
        if (fft_plan_) cufftDestroy(fft_plan_);
        if (fft_work_) cudaFree(fft_work_);
        fft_plan_ = 0;
        fft_work_ = nullptr;
        fft_bytes_ = 0;
    }

    bool prepare_fft(std::array<int, 3> axes, int rank, int distance, int batch, uint64_t limit) {
        if (!fft_plan_ || fft_axes_ != axes || fft_batch_ != batch) {
            // The preceding command has completed; never hold two plans at once.
            release_fft();
            check(cufftCreate(&fft_plan_), "cufftCreate");
            check(cufftSetAutoAllocation(fft_plan_, 0), "cufftSetAutoAllocation");
            check(cufftMakePlanMany(fft_plan_, rank, axes.data(),
                                    axes.data(), 1, distance, axes.data(), 1, distance,
                                    CUFFT_Z2Z, batch, &fft_bytes_), "cufftMakePlanMany");
            check(cufftSetStream(fft_plan_, stream_), "cufftSetStream");
            check(cufftGetSize(fft_plan_, &fft_bytes_), "cufftGetSize");
            fft_axes_ = axes;
            fft_batch_ = batch;
        }

        // Check even on cache hits. A rejected first request can retry the plan.
        if (fft_bytes_ > limit) {
            unsigned char bytes[8];
            for (size_t i = 0; i < sizeof(bytes); ++i) {
                bytes[i] = static_cast<unsigned char>(static_cast<uint64_t>(fft_bytes_) >> (8 * i));
            }
            write_exact("BUDG", 4);
            write_exact(bytes, sizeof(bytes));
            return false;
        }
        if (fft_bytes_ && !fft_work_) {
            check(cudaMalloc(&fft_work_, fft_bytes_), "cudaMalloc(cuFFT work area)");
            check(cufftSetWorkArea(fft_plan_, fft_work_), "cufftSetWorkArea");
        }
        return true;
    }

    void execute(std::string_view tag) {
        uint64_t fields[8];
        for (auto& field : fields) field = read_le<uint64_t>();
        const auto& [dst, a, b, m, k, n, p, q] = fields;
        const int rows = positive_int(m);
        const unsigned blocks = (rows + 255u) / 256u;
        if (tag == "PUT!" || tag == "GET!") {
            reserved(a | b | k | n | p | q);
            transfer(range(dst, m), rows, tag == "PUT!");
            if (tag == "GET!") return;
        } else if (tag == "KERN") {
            carlo_kernel(arena_, elements_, stream_, fields);
        } else if (tag == "STRM") {
            streams_.execute(arena_, elements_, stream_, fields);
        } else if (tag == "SPMV") {
            carlo_sparse(arena_, elements_, stream_, fields);
        } else if (tag == "ZFFT") {
            // [dst, d0, d1, batch, d2, inverse, scale bits, workspace limit]
            if ((dst & 1ULL) || n > 1) throw std::runtime_error("invalid CR01 FFT layout or direction");
            const int batch = rows;
            const uint64_t dims[3] = {a, b, k};
            const int rank = k ? 3 : (b ? 2 : 1);
            std::array<int, 3> axes{};
            int distance = 1;
            for (int i = 0; i < rank; ++i) {
                axes[i] = positive_int(dims[i]);
                // Bound both the complex batch stride and the total f64 count before multiplying.
                if (distance > elements_ / 2 / batch / axes[i]) {
                    throw std::runtime_error("CR01 FFT batch exceeds arena");
                }
                distance *= axes[i];
            }
            const int words = 2 * distance * batch;
            double* out = range(dst, words);
            if (!prepare_fft(axes, rank, distance, batch, q)) return;
            auto* data = reinterpret_cast<cufftDoubleComplex*>(out);
            const int direction = n ? CUFFT_INVERSE : CUFFT_FORWARD;
            check(cufftExecZ2Z(fft_plan_, data, data, direction), "cufftExecZ2Z");
            double scale;
            std::memcpy(&scale, &p, sizeof(scale));
            if (scale != 1.0) {
                check(cublasDscal(blas_, words, &scale, out, 1), "cublasDscal");
            }
        } else if (tag == "CCMP") {
            reserved(b | p | q);
            const int batch = positive_int(n);
            if (k > static_cast<uint64_t>(elements_)) throw std::runtime_error("invalid edge count");
            const uint64_t size = m * n;
            double* out = range(dst, 2 * size);
            const double* packed = input(a, size + (n + 2) * k, dst, 2 * size);
            carlo_components(out, packed, rows, static_cast<int>(k), batch, stream_);
        } else if (tag == "ZPWR") {
            reserved(b | k | n | p | q);
            if ((dst | a | m) & 1ULL) throw std::runtime_error("invalid CR01 power layout");
            double* out = range(dst, m);
            const double* src = input(a, m, dst, m);
            carlo_power<<<(rows / 2 + 255u) / 256u, 256, 0, stream_>>>(out, src, rows / 2);
            check(cudaGetLastError(), "carlo_power");
        } else if (tag == "ZSCM") {
            reserved(k | n | p | q);
            if ((dst | a | m) & 1ULL) throw std::runtime_error("invalid CR01 complex scale layout");
            double* out = range(dst, m);
            const double* src = input(a, m, dst, m);
            const double* factors = input(b, m / 2, dst, m);
            carlo_scale_complex<<<blocks, 256, 0, stream_>>>(out, src, factors, rows);
            check(cudaGetLastError(), "carlo_scale_complex");
        } else if (tag == "DGMB") {
            reserved(p);
            const int inner = positive_int(k), cols = positive_int(n), batch = positive_int(q);
            const auto words = [this, batch](uint64_t stride) {
                if (stride > static_cast<uint64_t>(elements_) / batch)
                    throw std::runtime_error("real batch exceeds arena");
                return stride * batch;
            };
            const auto written = words(m * n);
            double* out = range(dst, written);
            const double* left = input(a, words(m * k), dst, written);
            const double* right = input(b, words(k * n), dst, written);
            const double one = 1.0, zero = 0.0;
            check(cublasDgemmStridedBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner,
                    &one, left, rows, m * k, right, inner, k * n,
                    &zero, out, rows, m * n, batch), "cublasDgemmStridedBatched");
        } else if (tag == "ZGMB") {
            const int inner = positive_int(k), cols = positive_int(n), batch = positive_int(q);
            if ((dst | a | b) & 1ULL || p > 15) throw std::runtime_error("invalid CR01 complex layout");
            const auto operation = [](uint64_t op) {
                if (op == 0) return CUBLAS_OP_N;
                if (op == 1) return CUBLAS_OP_T;
                if (op == 2) return CUBLAS_OP_C;
                throw std::runtime_error("invalid CR01 complex operation");
            };
            const auto words = [this, batch](uint64_t stride) {
                if (stride > static_cast<uint64_t>(elements_) / 2 / batch)
                    throw std::runtime_error("complex batch exceeds arena");
                return 2 * stride * batch;
            };
            const auto op_a = operation(p & 3), op_b = operation(p >> 2);
            const auto written = words(m * n);
            auto* out = reinterpret_cast<cuDoubleComplex*>(range(dst, written));
            const auto* left = reinterpret_cast<const cuDoubleComplex*>(input(a, words(m * k), dst, written));
            const auto* right = reinterpret_cast<const cuDoubleComplex*>(input(b, words(k * n), dst, written));
            const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
            // Transposing the row-major product swaps inputs and preserves each operation.
            check(cublasZgemmStridedBatched(blas_, op_b, op_a, cols, rows, inner,
                    &one, right, op_b == CUBLAS_OP_N ? cols : inner, k * n,
                    left, op_a == CUBLAS_OP_N ? inner : rows, m * k,
                    &zero, out, cols, m * n, batch), "cublasZgemmStridedBatched");
        } else if (tag == "GEMM") {
            if (p > 1 || q > 1) throw std::runtime_error("invalid CR01 transpose flag");
            // Bound all dimensions before multiplying the u64 fields.
            const int inner = positive_int(k), cols = positive_int(n);
            double* out = range(dst, m * n);
            const double* left = input(a, m * k, dst, m * n);
            const double* right = input(b, k * n, dst, m * n);
            // Row-major C = A B becomes C^T = B^T A^T with physical row strides.
            const double one = 1.0, zero = 0.0;
            check(cublasDgemm(blas_, q ? CUBLAS_OP_T : CUBLAS_OP_N,
                              p ? CUBLAS_OP_T : CUBLAS_OP_N, cols, rows, inner,
                              &one, right, q ? inner : cols, left, p ? rows : inner,
                              &zero, out, cols), "cublasDgemm");
        } else if (tag == "MUL!" || tag == "AXPY" || tag == "DOT!") {
            reserved(k | n | q | (tag == "AXPY" ? 0 : p));
            const uint64_t written = tag == "DOT!" ? 1 : m;
            double* out = range(dst, written);
            const double* x = input(a, m, dst, written);
            const double* y = input(b, m, dst, written);
            if (tag == "DOT!") {
                check(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_DEVICE), "device pointer mode");
                check(cublasDdot(blas_, rows, x, 1, y, 1, out), "cublasDdot");
                check(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_HOST), "host pointer mode");
            } else {
                double scale;
                std::memcpy(&scale, &p, sizeof(scale));
                carlo_binary<<<blocks, 256, 0, stream_>>>(out, x, y, rows, tag == "MUL!", scale);
                check(cudaGetLastError(), "carlo_binary");
            }
        } else if (tag == "RNG!") {
            reserved(q);
            if (k > UINT64_MAX - (m - 1)) throw std::runtime_error("CR01 sample overflow");
            double* out = range(dst, m);
            carlo_uniform<<<blocks, 256, 0, stream_>>>(out, rows, a, b, k, n, p);
            check(cudaGetLastError(), "carlo_uniform");
        } else {
            throw std::runtime_error("unknown CR01 command");
        }
        if (tag != "PUT!") check(cudaStreamSynchronize(stream_), "CR01 execution");
        write_exact("OKAY", 4);
    }

    CarloStreams streams_;
    cudaEvent_t copied_[2]{};
    int elements_ = 0;
    size_t page_ = 0;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cufftHandle fft_plan_ = 0;
    std::array<int, 3> fft_axes_{};
    int fft_batch_ = 0;
    size_t fft_bytes_ = 0;
    void* fft_work_ = nullptr;
    double* arena_ = nullptr;
    double* host_ = nullptr;
};
} // namespace
