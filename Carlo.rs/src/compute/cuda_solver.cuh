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

// The typed CUDA 12 APIs use scalar element counts for all four workspaces.
template <typename T>
struct SolverApi;

template <>
struct SolverApi<double> {
    static constexpr auto getrf_size = cusolverDnDgetrf_bufferSize;
    static constexpr auto geqrf_size = cusolverDnDgeqrf_bufferSize;
    static constexpr auto form_q_size = cusolverDnDorgqr_bufferSize;
    static constexpr auto potrf_size = cusolverDnDpotrf_bufferSize;
    static constexpr auto getrf = cusolverDnDgetrf;
    static constexpr auto getrs = cusolverDnDgetrs;
    static constexpr auto geqrf = cusolverDnDgeqrf;
    static constexpr auto form_q = cusolverDnDorgqr;
    static constexpr auto potrf = cusolverDnDpotrf;
    static double pivot(int index) { return static_cast<double>(index); }
};

template <>
struct SolverApi<cuDoubleComplex> {
    static constexpr auto getrf_size = cusolverDnZgetrf_bufferSize;
    static constexpr auto geqrf_size = cusolverDnZgeqrf_bufferSize;
    static constexpr auto form_q_size = cusolverDnZungqr_bufferSize;
    static constexpr auto potrf_size = cusolverDnZpotrf_bufferSize;
    static constexpr auto getrf = cusolverDnZgetrf;
    static constexpr auto getrs = cusolverDnZgetrs;
    static constexpr auto geqrf = cusolverDnZgeqrf;
    static constexpr auto form_q = cusolverDnZungqr;
    static constexpr auto potrf = cusolverDnZpotrf;
    static cuDoubleComplex pivot(int index) { return {static_cast<double>(index), 0.0}; }
};

template <typename T>
class SolverWorker {
    using Api = SolverApi<T>;

public:
    SolverWorker(int rows, int cols, int nrhs)
        : m_(rows), n_(cols), r_(std::min(rows, cols)), nrhs_(nrhs) {}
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

    void run(uint64_t budget) {
        // The legacy typed routines use int indexing and int-sized Lwork.
        const bool square = m_ == n_;
        if (n_ > INT_MAX / m_ || (square && nrhs_ > INT_MAX / n_)) {
            throw std::runtime_error("matrix exceeds 32-bit solver indexing");
        }
        a_bytes_ = array_bytes(m_, n_, sizeof(T));
        q_bytes_ = array_bytes(m_, r_, sizeof(T));
        r_bytes_ = array_bytes(r_, n_, sizeof(T));
        if (r_bytes_ > SIZE_MAX - q_bytes_) throw std::runtime_error("QR byte count overflow");
        // Only square sessions need B and pivots. The B allocation doubles as tau.
        const size_t pivot_bytes = square ? array_bytes(n_, 1, sizeof(int)) : 0;
        b_bytes_ = square ? array_bytes(n_, nrhs_, sizeof(T)) : 0;
        const size_t aux_bytes = square ? b_bytes_ : array_bytes(r_, 1, sizeof(T));
        // Q or R alone is as large as A; together they also cover packed LU + swaps.
        const size_t host_bytes = std::max(q_bytes_ + r_bytes_, b_bytes_);

        cudaDeviceProp device{};
        select_device(device);
        max_pitch_ = device.memPitch;
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        check(cusolverDnCreate(&solver_), "cusolverDnCreate");
        check(cusolverDnSetStream(solver_, stream_), "cusolverDnSetStream");
        lwork_ = workspace_size();
        const size_t work_bytes = array_bytes(lwork_, 1, sizeof(T));

        // Charge every explicit allocation before making any. Subtraction also
        // guards the sum against overflow, even with a UINT64_MAX budget.
        uint64_t reserved = 0;
        for (size_t bytes : {a_bytes_, aux_bytes, pivot_bytes, sizeof(int), work_bytes, host_bytes}) {
            if (bytes > budget - reserved) throw std::runtime_error("solver memory budget exceeded");
            reserved += bytes;
        }
        check(cudaMalloc(&a_, a_bytes_), "cudaMalloc(A)");
        check(cudaMalloc(&rhs_, aux_bytes), "cudaMalloc(B/tau)");
        if (square) check(cudaMalloc(&pivots_, pivot_bytes), "cudaMalloc(pivots)");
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
        check(Api::geqrf_size(solver_, m_, n_, nullptr, m_, &qr), "geqrf_bufferSize");
        check(Api::form_q_size(solver_, m_, r_, r_, nullptr, m_, nullptr, &q),
              "orgqr/ungqr_bufferSize");
        if (m_ == n_) {
            check(Api::getrf_size(solver_, n_, n_, nullptr, n_, &lu), "getrf_bufferSize");
            check(Api::potrf_size(solver_, CUBLAS_FILL_MODE_LOWER, n_, nullptr, n_, &chol),
                  "potrf_bufferSize");
        }
        if (std::min({lu, qr, q, chol}) < 0) throw std::runtime_error("invalid solver workspace size");
        return std::max({1, lu, qr, q, chol});
    }

    void upload(T* dst, size_t bytes) {
        read_exact(host_, bytes);
        check(cudaMemcpyAsync(dst, host_, bytes, cudaMemcpyHostToDevice, stream_), "solver upload");
    }

    void download(void* dst, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_), "solver download");
    }

    bool succeeded() {
        // The first staging slot is free once the input has been uploaded.
        int info;
        download(host_, info_, sizeof(info));
        check(cudaStreamSynchronize(stream_), "solver execution");
        std::memcpy(&info, host_, sizeof(info));
        if (info < 0) throw std::runtime_error("cuSOLVER devInfo " + std::to_string(info));
        if (info == 0) return true;
        write_exact("INFO", 4);
        write_le(static_cast<uint32_t>(info));
        return false;
    }

    void pack_pivots(T* out) {
        // Stage the one-based swaps in the still unused LU output slot.
        download(host_, pivots_, n_ * sizeof(int));
        check(cudaStreamSynchronize(stream_), "solver pivots");
        for (int i = 0; i < n_; ++i) {
            int pivot;
            std::memcpy(&pivot, reinterpret_cast<const unsigned char*>(host_) + i * sizeof(int),
                        sizeof(pivot));
            if (pivot <= i || pivot > n_) throw std::runtime_error("invalid cuSOLVER pivot");
            out[i] = Api::pivot(pivot - 1);
        }
    }

    bool factor_qr() {
        T* tau = rhs_;
        check(Api::geqrf(solver_, m_, n_, a_, m_, tau, work_, lwork_, info_), "geqrf");
        if (!succeeded()) return false;

        // Preserve the first r rows of every column before forming Q in place.
        // The host layout is [Q(m,r), R(r,n)]; devInfo still uses the first Q slot.
        T* upper = host_ + q_bytes_ / sizeof(T);
        const size_t pitch = r_ * sizeof(T);
        if (m_ == r_) {
            download(upper, a_, r_bytes_);
        } else if (m_ * sizeof(T) <= max_pitch_) {
            check(cudaMemcpy2DAsync(upper, pitch, a_, m_ * sizeof(T), pitch, n_,
                                    cudaMemcpyDeviceToHost, stream_), "solver R download");
        } else {
            // Very tall, narrow matrices can exceed the 2D copy byte stride limit.
            for (int col = 0; col < n_; ++col) {
                download(upper + col * r_, a_ + col * m_, pitch);
            }
        }
        check(Api::form_q(solver_, m_, r_, r_, a_, m_, tau, work_, lwork_, info_), "orgqr/ungqr");
        if (!succeeded()) return false;
        // All columns beyond the leading r-by-r block already belong entirely to R.
        for (int col = 0; col < r_ - 1; ++col) {
            std::fill_n(upper + col * r_ + col + 1, r_ - col - 1, T{});
        }
        return true;
    }

    void execute(std::string_view tag) {
        if (tag != "LU!!" && tag != "QR!!" && tag != "CHOL" && tag != "SOLV") {
            throw std::runtime_error("unknown solver command");
        }
        if (m_ != n_ && tag != "QR!!") {
            throw std::runtime_error("rectangular solver requires QR!!");
        }
        upload(a_, a_bytes_);
        if (tag == "SOLV") {
            // Reuse the pinned slot and consume B even when A turns out singular.
            check(cudaStreamSynchronize(stream_), "solver A upload");
            upload(rhs_, b_bytes_);
        }

        const T* result = a_;
        size_t result_bytes = a_bytes_;
        size_t trailing_bytes = 0;
        if (tag == "QR!!") {
            if (!factor_qr()) return;
            result_bytes = q_bytes_;
            trailing_bytes = r_bytes_;
        } else if (tag == "CHOL") {
            check(Api::potrf(solver_, CUBLAS_FILL_MODE_LOWER, n_, a_, n_, work_, lwork_, info_),
                  "potrf");
            if (!succeeded()) return;
        } else {
            check(Api::getrf(solver_, n_, n_, a_, n_, work_, pivots_, info_), "getrf");
            if (!succeeded()) return;
            if (tag == "SOLV") {
                check(Api::getrs(solver_, CUBLAS_OP_N, n_, nrhs_, a_, n_, pivots_, rhs_, n_, info_),
                      "getrs");
                if (!succeeded()) return;
                result = rhs_;
                result_bytes = b_bytes_;
            } else {
                pack_pivots(host_ + a_bytes_ / sizeof(T));
                trailing_bytes = n_ * sizeof(T);
            }
        }

        // Complete all CUDA work before committing a DATA frame.
        download(host_, result, result_bytes);
        check(cudaStreamSynchronize(stream_), "solver result");
        if (tag == "CHOL") {
            for (int col = 0; col < n_; ++col) std::fill_n(host_ + col * n_, col, T{});
        }
        write_exact("DATA", 4);
        write_exact(host_, result_bytes + trailing_bytes);
    }

    const int m_, n_, r_, nrhs_;
    int lwork_ = 0;
    size_t max_pitch_ = 0;
    size_t a_bytes_ = 0, b_bytes_ = 0, q_bytes_ = 0, r_bytes_ = 0;
    cudaStream_t stream_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    T* a_ = nullptr;
    T* rhs_ = nullptr;
    int* pivots_ = nullptr;
    int* info_ = nullptr;
    T* work_ = nullptr;
    T* host_ = nullptr;
};

void run_solver(std::string_view protocol) {
    // Scalars, devInfo and IPIV are copied in native little-endian representation.
    static_assert(sizeof(int) == 4);
    const uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) {
        throw std::runtime_error("solver requires a little-endian host");
    }
    const bool legacy = protocol == "CS01";
    const uint32_t kind = legacy ? 0 : read_le<uint32_t>();
    const int rows = positive_int(read_le<uint32_t>());
    const int cols = legacy ? rows : positive_int(read_le<uint32_t>());
    const int nrhs = positive_int(read_le<uint32_t>());
    const uint64_t budget = read_le<uint64_t>();
    if (kind == 0) SolverWorker<double>(rows, cols, nrhs).run(budget);
    else if (kind == 1) SolverWorker<cuDoubleComplex>(rows, cols, nrhs).run(budget);
    else throw std::runtime_error("unknown CS02 scalar kind");
}
} // namespace
