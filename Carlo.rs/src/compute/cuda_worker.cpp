// CD01: fixed shape. Optional CR01: resident arena, CS01/CS02: dense solver.
// stdout is reserved for binary replies.
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cufft.h>

#include <algorithm>
#include <climits>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using std::size_t;
using std::uint32_t;
using std::uint64_t;

static_assert(CHAR_BIT == 8 && sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(cuDoubleComplex) == 16 && sizeof(cufftDoubleComplex) == 16);
static_assert(sizeof(size_t) <= sizeof(uint64_t));

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + ": cuBLAS status " + std::to_string(status));
    }
}

void check(cufftResult status, const char* call) {
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error(std::string(call) + ": cuFFT status " + std::to_string(status));
    }
}

// Only EOF between complete frames is a normal shutdown.
bool read_exact(void* dst, size_t bytes, bool frame_start = false) {
    const size_t count = std::fread(dst, 1, bytes, stdin);
    if (count == bytes) return true;
    if (std::ferror(stdin)) throw std::runtime_error("stdin read failed");
    if (frame_start && count == 0 && std::feof(stdin)) return false;
    throw std::runtime_error("truncated CUDA worker frame");
}

template <typename UInt>
UInt read_le() {
    unsigned char bytes[sizeof(UInt)];
    read_exact(bytes, sizeof(bytes));
    UInt value = 0;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        value |= static_cast<UInt>(bytes[i]) << (8 * i);
    }
    return value;
}

void write_exact(const void* src, size_t bytes) {
    if (std::fwrite(src, 1, bytes, stdout) != bytes) {
        throw std::runtime_error("stdout write failed");
    }
}

void flush() {
    if (std::fflush(stdout) != 0) throw std::runtime_error("stdout flush failed");
}

void fail(const char* message) noexcept {
    char text[1024]{};
    std::snprintf(text, sizeof(text), "%s", message);
    std::fwrite("FAIL", 1, 4, stdout);
    std::fwrite(text, 1, sizeof(text), stdout);
    std::fflush(stdout);
}

void select_device(cudaDeviceProp& device) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count != 1) throw std::runtime_error("expected exactly one visible CUDA device");
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties");
}

int positive_int(uint64_t value) {
    if (value == 0 || value > INT_MAX) {
        throw std::runtime_error("CUDA dimension or batch outside 1..INT_MAX");
    }
    return static_cast<int>(value);
}

size_t array_bytes(int rows, int cols, size_t width) {
    const uint64_t count = static_cast<uint64_t>(rows) * cols;
    if (count > UINT32_MAX) throw std::runtime_error("array exceeds u32 element limit");
    if (count > SIZE_MAX / width) throw std::runtime_error("array byte count overflow");
    return static_cast<size_t>(count) * width;
}

enum class Mode { Dgem, Zgem, Zfft };

struct Layout {
    Mode mode;
    int m = 0, k = 0, n = 0;
    int batch = 0, rank = 0, axes[3]{}, distance = 1;
    size_t left_bytes = 0, input_bytes = 0, output_bytes = 0;
    uint64_t work_limit = 0;
};

Layout read_layout() {
    char tag[4];
    read_exact(tag, sizeof(tag));
    const std::string_view mode(tag, sizeof(tag));
    Layout layout{};
    if (mode == "DGEM") layout.mode = Mode::Dgem;
    else if (mode == "ZGEM") layout.mode = Mode::Zgem;
    else if (mode == "ZFFT") layout.mode = Mode::Zfft;
    else throw std::runtime_error("unknown CD01 mode");

    uint32_t dims[4];
    for (auto& dim : dims) dim = read_le<uint32_t>();
    layout.work_limit = read_le<uint64_t>();
    if (layout.mode == Mode::Zfft) {
        layout.batch = positive_int(dims[0]);
        for (int i = 0; i < 3; ++i) {
            if (dims[i + 1] == 0) continue;
            if (i != layout.rank) throw std::runtime_error("non-trailing zero FFT axis");
            const int axis = positive_int(dims[i + 1]);
            if (layout.distance > INT_MAX / axis) {
                throw std::runtime_error("cuFFT batch distance exceeds INT_MAX");
            }
            layout.axes[layout.rank++] = axis;
            layout.distance *= axis;
        }
        if (!layout.rank) throw std::runtime_error("missing FFT axes");
        layout.input_bytes = array_bytes(layout.batch, layout.distance, sizeof(cufftDoubleComplex));
        layout.output_bytes = layout.input_bytes;
    } else {
        if (dims[3] != 0) throw std::runtime_error("nonzero GEMM reserved dimension");
        layout.m = positive_int(dims[0]);
        layout.k = positive_int(dims[1]);
        layout.n = positive_int(dims[2]);
        const size_t width = layout.mode == Mode::Dgem ? sizeof(double) : sizeof(cuDoubleComplex);
        layout.left_bytes = array_bytes(layout.m, layout.k, width);
        layout.input_bytes = array_bytes(layout.k, layout.n, width);
        layout.output_bytes = array_bytes(layout.m, layout.n, width);
    }
    return layout;
}

class Worker {
public:
    explicit Worker(Layout layout) : layout_(layout) {}
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    ~Worker() {
        // A failed enqueue can leave earlier copies in flight.
        if (stream_) cudaStreamSynchronize(stream_);
        if (plan_) cufftDestroy(plan_);
        if (blas_) cublasDestroy(blas_);
        if (work_) cudaFree(work_);
        if (output_) cudaFree(output_);
        if (input_) cudaFree(input_);
        if (left_) cudaFree(left_);
        if (host_) cudaFreeHost(host_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void run() {
        cudaDeviceProp device{};
        select_device(device);
        int driver = 0, runtime = 0;
        check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
        check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        char description[256]{};
        std::snprintf(description, sizeof(description), "%.192s; CUDA driver=%d runtime=%d",
                      device.name, driver, runtime);

        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        if (layout_.mode == Mode::Zfft) {
            prepare_fft();
        } else {
            check(cublasCreate(&blas_), "cublasCreate");
            check(cublasSetStream(blas_, stream_), "cublasSetStream");
            check(cudaMalloc(&left_, layout_.left_bytes), "cudaMalloc(left)");
            check(cudaMalloc(&output_, layout_.output_bytes), "cudaMalloc(output)");
        }
        check(cudaMalloc(&input_, layout_.input_bytes), "cudaMalloc(input)");
        // One pinned staging area suffices: H2D and D2H are ordered on the same stream.
        const size_t capacity = std::max({layout_.left_bytes, layout_.input_bytes, layout_.output_bytes});
        check(cudaMallocHost(&host_, capacity), "cudaMallocHost");

        write_exact("LOAD", 4);
        flush();
        if (layout_.mode != Mode::Zfft) {
            upload(left_, layout_.left_bytes);
            check(cudaStreamSynchronize(stream_), "left upload");
        }
        write_exact("RDY!", 4);
        write_exact(description, sizeof(description));
        unsigned char bytes[8];
        for (size_t i = 0; i < sizeof(bytes); ++i) {
            bytes[i] = static_cast<unsigned char>(static_cast<uint64_t>(work_bytes_) >> (8 * i));
        }
        write_exact(bytes, sizeof(bytes));
        flush();

        char command[4];
        while (read_exact(command, sizeof(command), true)) {
            execute(std::string_view(command, sizeof(command)));
        }
    }

private:
    void prepare_fft() {
        check(cufftCreate(&plan_), "cufftCreate");
        check(cufftSetAutoAllocation(plan_, 0), "cufftSetAutoAllocation");
        check(cufftMakePlanMany(plan_, layout_.rank, layout_.axes,
                                layout_.axes, 1, layout_.distance,
                                layout_.axes, 1, layout_.distance,
                                CUFFT_Z2Z, layout_.batch, &work_bytes_), "cufftMakePlanMany");
        if (work_bytes_ > layout_.work_limit) {
            throw std::runtime_error("cuFFT work area requires " + std::to_string(work_bytes_)
                                     + " bytes, limit " + std::to_string(layout_.work_limit));
        }
        if (work_bytes_ != 0) {
            check(cudaMalloc(&work_, work_bytes_), "cudaMalloc(cuFFT work area)");
            check(cufftSetWorkArea(plan_, work_), "cufftSetWorkArea");
        }
        check(cufftSetStream(plan_, stream_), "cufftSetStream");
    }

    void upload(void* dst, size_t bytes) {
        // Payloads stay in the GPU's little-endian f64 / interleaved f64 representation.
        read_exact(host_, bytes);
        check(cudaMemcpyAsync(dst, host_, bytes, cudaMemcpyHostToDevice, stream_), "upload");
    }

    void gemm() {
        // Row-major C = A B is column-major C^T = B^T A^T in the same bytes.
        // Both views are already transposed by interpretation, never conjugated.
        const int m = layout_.m, k = layout_.k, n = layout_.n;
        if (layout_.mode == Mode::Dgem) {
            const double one = 1.0, zero = 0.0;
            check(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                              &one, static_cast<const double*>(input_), n,
                              static_cast<const double*>(left_), k,
                              &zero, static_cast<double*>(output_), n), "cublasDgemm");
        } else {
            const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
            check(cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                              &one, static_cast<const cuDoubleComplex*>(input_), n,
                              static_cast<const cuDoubleComplex*>(left_), k,
                              &zero, static_cast<cuDoubleComplex*>(output_), n), "cublasZgemm");
        }
    }

    void execute(std::string_view command) {
        const void* result = output_;
        if (layout_.mode == Mode::Zfft) {
            if (command != "FWD!" && command != "INV!") {
                throw std::runtime_error("expected FWD! or INV! for ZFFT");
            }
            upload(input_, layout_.input_bytes);
            auto* data = static_cast<cufftDoubleComplex*>(input_);
            const int direction = command == "FWD!" ? CUFFT_FORWARD : CUFFT_INVERSE;
            check(cufftExecZ2Z(plan_, data, data, direction), "cufftExecZ2Z");
            result = data; // In place, unnormalized in both directions.
        } else {
            if (command != "EXEC") throw std::runtime_error("expected EXEC for GEMM");
            upload(input_, layout_.input_bytes);
            gemm();
        }
        check(cudaMemcpyAsync(host_, result, layout_.output_bytes, cudaMemcpyDeviceToHost, stream_),
              "download");
        // Surface asynchronous failures before committing the DATA tag.
        check(cudaStreamSynchronize(stream_), "execution");
        write_exact("DATA", 4);
        write_exact(host_, layout_.output_bytes);
        flush();
    }

    Layout layout_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cufftHandle plan_ = 0;
    size_t work_bytes_ = 0;
    void* work_ = nullptr;
    void* left_ = nullptr;
    void* input_ = nullptr;
    void* output_ = nullptr;
    void* host_ = nullptr;
};
} // namespace

#ifdef CARLO_RESIDENT
#include "cuda_resident.cuh"
#endif
#ifdef CARLO_SOLVER
#include "cuda_solver.cuh"
#endif

int main() {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    try {
        char magic[4];
        if (!read_exact(magic, sizeof(magic), true)) return 0;
        const std::string_view protocol(magic, sizeof(magic));
#ifdef CARLO_RESIDENT
        if (protocol == "CR01") {
            ResidentWorker worker;
            worker.run();
            return 0;
        }
#endif
#ifdef CARLO_SOLVER
        if (protocol == "CS01" || protocol == "CS02") {
            run_solver(protocol);
            return 0;
        }
#endif
        if (protocol != "CD01") {
            throw std::runtime_error("invalid CD01 magic");
        }
        Worker worker(read_layout());
        worker.run();
        return 0;
    } catch (const std::exception& error) {
        fail(error.what());
    } catch (...) {
        fail("unknown CUDA worker failure");
    }
    return 1;
}
