#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace {
// Defined by cuda_resident.cuh after its includes.
__global__ void carlo_binary(double*, const double*, const double*, int, bool, double);

class CarloStreams {
    static constexpr int max_streams = 8;
    static constexpr int max_commands = 4096;
    enum Op { Multiply, Axpy, Dot, Copy };

    struct Command {
        Op op;
        int stream, dst, a, b, count;
        double alpha;
        bool record;
        std::array<int, max_streams> waits{};
    };

    // The worker's stream coordinates the batch; the compute streams live as
    // long as their cuBLAS handles. Only cross-stream producers and tails need events.
    using Tails = std::array<int, max_streams>;
    std::array<cudaStream_t, max_streams> streams_{};
    std::array<cublasHandle_t, max_streams> dot_{};
    cudaEvent_t start_ = nullptr;
    std::vector<cudaEvent_t> done_;
    std::vector<double> payload_;
    std::vector<Command> commands_;

    static int integer(double value, int limit) {
        if (!(value >= 0 && value <= limit) || value != std::floor(value)) {
            throw std::runtime_error("invalid STRM integer");
        }
        return static_cast<int>(value);
    }

    Tails decode(int elements, int lanes, int count) {
        Tails tails{};
        // CR01 f64 rows: opcode, stream, dst, a, b, length, alpha, then one
        // predecessor per source stream (0 = none, otherwise node index + 1).
        const int width = 7 + lanes;
        payload_.resize(count * width);
        read_exact(payload_.data(), payload_.size() * sizeof(double));
        commands_.resize(count);
        for (int i = 0; i < count; ++i) {
            const double* row = payload_.data() + i * width;
            auto& cmd = commands_[i];
            cmd.op = static_cast<Op>(integer(row[0], Copy));
            cmd.stream = integer(row[1], lanes - 1);
            cmd.record = false;
            tails[cmd.stream] = i + 1;
            cmd.count = integer(row[5], elements);
            cmd.alpha = row[6];
            if (!cmd.count || !std::isfinite(cmd.alpha) || (cmd.op != Axpy && cmd.alpha != 0)) {
                throw std::runtime_error("invalid STRM length or scale");
            }
            const int written = cmd.op == Dot ? 1 : cmd.count;
            cmd.dst = integer(row[2], elements - written);
            cmd.a = integer(row[3], elements - cmd.count);
            cmd.b = integer(row[4], elements - cmd.count);
            for (int src : {cmd.a, cmd.b}) {
                if (src < cmd.dst + written && cmd.dst < src + cmd.count) {
                    throw std::runtime_error("STRM output overlaps input");
                }
            }
            if (cmd.op == Copy && cmd.a != cmd.b) throw std::runtime_error("invalid STRM copy");
            for (int lane = 0; lane < lanes; ++lane) {
                const int id = integer(row[7 + lane], i);
                if (id && (lane == cmd.stream || commands_[id - 1].stream != lane)) {
                    throw std::runtime_error("invalid STRM predecessor");
                }
                if (id) commands_[id - 1].record = true;
                cmd.waits[lane] = id;
            }
        }
        for (int id : tails) if (id) commands_[id - 1].record = true;
        return tails;
    }

    static void event(cudaEvent_t& handle) {
        if (!handle) {
            check(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), "STRM event");
        }
    }

    void prepare() {
        event(start_);
        if (done_.size() < commands_.size()) done_.resize(commands_.size(), nullptr);
        for (size_t i = 0; i < commands_.size(); ++i) {
            const auto& cmd = commands_[i];
            if (cmd.record) event(done_[i]);
            auto& stream = streams_[cmd.stream];
            if (!stream) {
                check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "STRM stream");
            }
            auto& handle = dot_[cmd.stream];
            if (cmd.op == Dot && !handle) {
                check(cublasCreate(&handle), "STRM cuBLAS");
                check(cublasSetStream(handle, streams_[cmd.stream]), "STRM dot stream");
                check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE), "STRM dot result");
            }
        }
    }

    void dispatch(double* arena, const Command& cmd, cudaStream_t stream) {
        double* out = arena + cmd.dst;
        const double* a = arena + cmd.a;
        const double* b = arena + cmd.b;
        if (cmd.op == Dot) {
            check(cublasDdot(dot_[cmd.stream], cmd.count, a, 1, b, 1, out), "STRM dot");
        } else if (cmd.op == Copy) {
            check(cudaMemcpyAsync(out, a, cmd.count * sizeof(double), cudaMemcpyDeviceToDevice,
                                  stream), "STRM copy");
        } else {
            const unsigned blocks = (cmd.count + 255u) / 256u;
            carlo_binary<<<blocks, 256, 0, stream>>>(out, a, b, cmd.count, cmd.op == Multiply,
                                                     cmd.alpha);
            check(cudaGetLastError(), "STRM binary");
        }
    }

public:
    CarloStreams() = default;
    CarloStreams(const CarloStreams&) = delete;
    CarloStreams& operator=(const CarloStreams&) = delete;

    ~CarloStreams() {
        for (auto handle : dot_) if (handle) cublasDestroy(handle);
        for (auto handle : done_) if (handle) cudaEventDestroy(handle);
        if (start_) cudaEventDestroy(start_);
        for (auto stream : streams_) if (stream) cudaStreamDestroy(stream);
    }

    void execute(double* arena, int elements, cudaStream_t main, const uint64_t* fields) {
        const int lanes = positive_int(fields[0]);
        const int count = positive_int(fields[3]);
        if (lanes > max_streams || count > max_commands || fields[1] || fields[2] ||
            fields[4] || fields[5] || fields[6] || fields[7]) {
            throw std::runtime_error("invalid STRM header");
        }
        const auto tails = decode(elements, lanes, count);
        prepare();
        try {
            check(cudaEventRecord(start_, main), "STRM start");
            for (int lane = 0; lane < lanes; ++lane) {
                if (tails[lane]) check(cudaStreamWaitEvent(streams_[lane], start_, 0), "STRM fork");
            }
            for (int i = 0; i < count; ++i) {
                const auto& cmd = commands_[i];
                const auto stream = streams_[cmd.stream];
                for (int lane = 0; lane < lanes; ++lane) {
                    const int id = cmd.waits[lane];
                    if (id) check(cudaStreamWaitEvent(stream, done_[id - 1], 0), "STRM wait");
                }
                dispatch(arena, cmd, stream);
                if (cmd.record) check(cudaEventRecord(done_[i], stream), "STRM record");
            }
            // ResidentWorker synchronizes main once before acknowledging STRM.
            for (int id : tails) {
                if (id) check(cudaStreamWaitEvent(main, done_[id - 1], 0), "STRM join");
            }
        } catch (...) {
            // A failed enqueue may leave branches outside the normal join.
            // Drain them before ResidentWorker frees the shared arena.
            for (auto stream : streams_) if (stream) cudaStreamSynchronize(stream);
            throw;
        }
    }
};
} // namespace
