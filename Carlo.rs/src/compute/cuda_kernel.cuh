#pragma once

namespace {
// CR01 KERN: same limits and (opcode, immediate) pairs as resident/kernel.rs.
constexpr int kernel_max_ops = 128;
constexpr int kernel_max_stack = 16;

// Rust validates at registration. Independently guard stack accesses even for
// raw worker frames; malformed arena data produces a non-finite result.
__device__ double carlo_eval_kernel(const double* program, int count, double x, double y) {
    double stack[kernel_max_stack];
    int depth = 0;
    for (int pc = 0; pc < count; ++pc) {
        const double code = program[2 * pc];
        if (!(0 <= code && code <= 20 && floor(code) == code)) return nan("");
        const int op = static_cast<int>(code);
        if (op < 3) {
            if (depth == kernel_max_stack) return nan("");
            const double value = program[2 * pc + 1];
            if (op == 2 && !isfinite(value)) return nan("");
            stack[depth++] = op == 0 ? x : (op == 1 ? y : value);
            continue;
        }
        const bool binary = op >= 14;
        if (depth < (binary ? 2 : 1)) return nan("");
        const double rhs = stack[depth - 1];
        if (binary) --depth;
        double& lhs = stack[depth - 1];
        switch (op) {
            case 3:  lhs = -rhs; break;
            case 4:  lhs = fabs(rhs); break;
            case 5:  lhs = __dmul_rn(rhs, rhs); break;
            case 6:  lhs = sqrt(rhs); break;
            case 7:  lhs = exp(rhs); break;
            case 8:  lhs = log(rhs); break;
            case 9:  lhs = sin(rhs); break;
            case 10: lhs = cos(rhs); break;
            case 11: lhs = tanh(rhs); break;
            case 12: lhs = expm1(rhs); break;
            case 13: lhs = log1p(rhs); break;
            case 14: lhs += rhs; break;
            case 15: lhs -= rhs; break;
            case 16: lhs = __dmul_rn(lhs, rhs); break;
            case 17: lhs /= rhs; break;
            case 18: lhs = pow(lhs, rhs); break;
            case 19: lhs = fmin(lhs, rhs); break;
            case 20: lhs = fmax(lhs, rhs); break;
            default: return nan("");
        }
    }
    return depth == 1 ? stack[0] : nan("");
}

__global__ void carlo_elementwise(double* dst, const double* x, const double* y, int n,
                                  const double* program, int count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < static_cast<unsigned>(n)) dst[i] = carlo_eval_kernel(program, count, x[i], y[i]);
}

// [dst, x, y, vector length, program offset, instruction count, 0, 0]
void carlo_kernel(double* arena, int elements, cudaStream_t stream, const uint64_t* fields) {
    const uint64_t dst = fields[0], x = fields[1], y = fields[2], program = fields[4];
    const int n = positive_int(fields[3]), count = positive_int(fields[5]);
    const uint64_t capacity = elements;
    if (fields[6] || fields[7] || count > kernel_max_ops || dst > capacity || x > capacity ||
        y > capacity || program > capacity)
        throw std::runtime_error("invalid CR01 kernel metadata");
    // Offsets and lengths are now bounded by INT_MAX, so the ends fit in u64.
    const uint64_t end = program + 2 * count;
    if (dst + n > capacity || x + n > capacity || y + n > capacity || end > capacity ||
        (dst < x + n && x < dst + n) || (dst < y + n && y < dst + n) ||
        (program < dst + n && dst < end) || (program < x + n && x < end) ||
        (program < y + n && y < end))
        throw std::runtime_error("invalid CR01 kernel ranges");
    carlo_elementwise<<<(n + 255u) / 256u, 256, 0, stream>>>(
        arena + dst, arena + x, arena + y, n, arena + program, count);
    check(cudaGetLastError(), "resident elementwise kernel");
}
} // namespace
