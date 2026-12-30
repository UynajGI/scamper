#pragma once

// Included by cuda_worker.cpp under CARLO_SOLVER, after the shared framing helpers.
#include <cusolverDn.h>
#include <cstring>

namespace {
void check(cusolverStatus_t status, const char* call) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + ": cuSOLVER status " + std::to_string(status));
    }
}

class SolverWorker {
public:
    SolverWorker() = default;
    SolverWorker(const SolverWorker&) = delete;
    SolverWorker& operator=(const SolverWorker&) = delete;

    ~SolverWorker() {
        if (stream_) cudaStreamSynchronize(stream_);
        if (solver_) cusolverDnDestroy(solver_);
        if (work_) cudaFree(work_);
        if (info_) cudaFree(info_);
        if (pivots_) cudaFree(pivots_);
        if (rhs_) cudaFree(rhs_);
        if (a_) cudaFree(a_);
        if (host_) cudaFreeHost(host_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void run() {
        // devInfo and IPIV are read as native ints; pivot output is native f64.
        static_assert(sizeof(int) == 4);
        const uint32_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1) {
            throw std::runtime_error("CS01 requires a little-endian host");
        }
        n_ = positive_int(read_le<uint32_t>());
        nrhs_ = positive_int(read_le<uint32_t>());
        const uint64_t budget = read_le<uint64_t>();
        // Legacy Dgetrf may need n*n doubles in an int-sized Lwork.
        if (n_ > INT_MAX / n_ || nrhs_ > INT_MAX / n_) {
            throw std::runtime_error("CS01 matrix exceeds 32-bit solver indexing");
        }
        a_bytes_ = array_bytes(n_, n_, sizeof(double));
        b_bytes_ = array_bytes(n_, nrhs_, sizeof(double));
        const size_t pivot_bytes = array_bytes(n_, 1, sizeof(int));
        const size_t host_bytes = std::max(array_bytes(n_, n_, 2 * sizeof(double)), b_bytes_);

        cudaDeviceProp device{};
        select_device(device);
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        check(cusolverDnCreate(&solver_), "cusolverDnCreate");
        check(cusolverDnSetStream(solver_, stream_), "cusolverDnSetStream");
        lwork_ = workspace_size();
        const size_t work_bytes = array_bytes(lwork_, 1, sizeof(double));

        // Charge every explicit allocation before making any. Subtraction also
        // guards the sum against overflow, even with a UINT64_MAX budget.
        uint64_t reserved = 0;
        for (size_t bytes : {a_bytes_, b_bytes_, pivot_bytes, sizeof(int), work_bytes, host_bytes}) {
            if (bytes > budget - reserved) throw std::runtime_error("CS01 memory budget exceeded");
            reserved += bytes;
        }
        check(cudaMalloc(&a_, a_bytes_), "cudaMalloc(A)");
        check(cudaMalloc(&rhs_, b_bytes_), "cudaMalloc(B/tau)");
        check(cudaMalloc(&pivots_, pivot_bytes), "cudaMalloc(pivots)");
        check(cudaMalloc(&info_, sizeof(int)), "cudaMalloc(devInfo)");
        check(cudaMalloc(&work_, work_bytes), "cudaMalloc(solver work area)");
        check(cudaMallocHost(&host_, host_bytes), "cudaMallocHost(solver staging)");

        static_assert(sizeof(device.name) == 256);
        write_exact("RDY!", 4);
        write_exact(device.name, sizeof(device.name));
        write_le(reserved);
        flush();

        char tag[4];
        while (read_exact(tag, sizeof(tag), true)) {
            execute(std::string_view(tag, sizeof(tag)));
            flush();
        }
    }

private:
    template <typename UInt>
    static void write_le(UInt value) {
        unsigned char bytes[sizeof(UInt)];
        for (size_t i = 0; i < sizeof(bytes); ++i) {
            bytes[i] = static_cast<unsigned char>(value >> (8 * i));
        }
        write_exact(bytes, sizeof(bytes));
    }

    int workspace_size() const {
        // CUDA 12.0 permits null device pointers for _bufferSize queries.
        // These typed routines report elements, not bytes, and never overlap.
        int lu = 0, qr = 0, q = 0, chol = 0;
        check(cusolverDnDgetrf_bufferSize(solver_, n_, n_, nullptr, n_, &lu),
              "cusolverDnDgetrf_bufferSize");
        check(cusolverDnDgeqrf_bufferSize(solver_, n_, n_, nullptr, n_, &qr),
              "cusolverDnDgeqrf_bufferSize");
        check(cusolverDnDorgqr_bufferSize(solver_, n_, n_, n_, nullptr, n_, nullptr, &q),
              "cusolverDnDorgqr_bufferSize");
        check(cusolverDnDpotrf_bufferSize(solver_, CUBLAS_FILL_MODE_LOWER, n_, nullptr, n_, &chol),
              "cusolverDnDpotrf_bufferSize");
        if (std::min({lu, qr, q, chol}) < 0) throw std::runtime_error("invalid CS01 workspace size");
        return std::max({1, lu, qr, q, chol});
    }

    void upload(double* dst, size_t bytes) {
        read_exact(host_, bytes);
        check(cudaMemcpyAsync(dst, host_, bytes, cudaMemcpyHostToDevice, stream_), "CS01 upload");
    }

    void download(void* dst, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_), "CS01 download");
    }

    bool succeeded() {
        // The first staging slot is free once the input has been uploaded.
        int info;
        download(host_, info_, sizeof(info));
        check(cudaStreamSynchronize(stream_), "CS01 execution");
        std::memcpy(&info, host_, sizeof(info));
        if (info < 0) throw std::runtime_error("cuSOLVER devInfo " + std::to_string(info));
        if (info == 0) return true;
        write_exact("INFO", 4);
        write_le(static_cast<uint32_t>(info));
        return false;
    }

    void pack_pivots(double* out) {
        // Stage the one-based swaps in the still unused LU output slot.
        download(host_, pivots_, n_ * sizeof(int));
        check(cudaStreamSynchronize(stream_), "CS01 pivots");
        for (int i = 0; i < n_; ++i) {
            int pivot;
            std::memcpy(&pivot, reinterpret_cast<const unsigned char*>(host_) + i * sizeof(int),
                        sizeof(pivot));
            if (pivot <= i || pivot > n_) throw std::runtime_error("invalid cuSOLVER pivot");
            out[i] = static_cast<double>(pivot - 1);
        }
    }

    void execute(std::string_view tag) {
        if (tag != "LU!!" && tag != "QR!!" && tag != "CHOL" && tag != "SOLV") {
            throw std::runtime_error("unknown CS01 command");
        }
        upload(a_, a_bytes_);
        if (tag == "SOLV") {
            // Reuse the pinned slot and consume B even when A turns out singular.
            check(cudaStreamSynchronize(stream_), "CS01 A upload");
            upload(rhs_, b_bytes_);
        }

        double* second = host_ + a_bytes_ / sizeof(double);
        size_t result_bytes = a_bytes_;
        if (tag == "QR!!") {
            // B is unused for QR; its first n entries hold the reflector scalars.
            double* tau = rhs_;
            check(cusolverDnDgeqrf(solver_, n_, n_, a_, n_, tau, work_, lwork_, info_),
                  "cusolverDnDgeqrf");
            if (!succeeded()) return;
            // Save R before orgqr overwrites A. The stream orders both operations.
            download(second, a_, a_bytes_);
            check(cusolverDnDorgqr(solver_, n_, n_, n_, a_, n_, tau, work_, lwork_, info_),
                  "cusolverDnDorgqr");
            if (!succeeded()) return;
            for (int col = 0; col < n_; ++col) {
                std::fill_n(second + col * n_ + col + 1, n_ - col - 1, 0.0);
            }
            result_bytes += a_bytes_;
        } else if (tag == "CHOL") {
            check(cusolverDnDpotrf(solver_, CUBLAS_FILL_MODE_LOWER, n_, a_, n_, work_, lwork_, info_),
                  "cusolverDnDpotrf");
            if (!succeeded()) return;
        } else {
            check(cusolverDnDgetrf(solver_, n_, n_, a_, n_, work_, pivots_, info_),
                  "cusolverDnDgetrf");
            if (!succeeded()) return;
            if (tag == "SOLV") {
                check(cusolverDnDgetrs(solver_, CUBLAS_OP_N, n_, nrhs_, a_, n_, pivots_, rhs_, n_,
                                       info_), "cusolverDnDgetrs");
                if (!succeeded()) return;
                result_bytes = b_bytes_;
            } else {
                pack_pivots(second);
                result_bytes += n_ * sizeof(double);
            }
        }

        // Complete all CUDA work before committing a DATA frame.
        if (tag == "SOLV") download(host_, rhs_, b_bytes_);
        else download(host_, a_, a_bytes_);
        check(cudaStreamSynchronize(stream_), "CS01 result");
        if (tag == "CHOL") {
            for (int col = 0; col < n_; ++col) std::fill_n(host_ + col * n_, col, 0.0);
        }
        write_exact("DATA", 4);
        write_exact(host_, result_bytes);
    }

    int n_ = 0, nrhs_ = 0, lwork_ = 0;
    size_t a_bytes_ = 0, b_bytes_ = 0;
    cudaStream_t stream_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    double* a_ = nullptr;
    double* rhs_ = nullptr;
    int* pivots_ = nullptr;
    int* info_ = nullptr;
    double* work_ = nullptr;
    double* host_ = nullptr;
};
} // namespace
