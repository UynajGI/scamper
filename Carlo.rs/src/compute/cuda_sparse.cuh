#pragma once

namespace {
// Indices in a CR01 arena are exact integer-valued doubles (capacity <= INT_MAX).
__global__ void csr_rows(double* dst, const double* matrix, const double* vector,
                         int rows, int cols, int nnz, bool weighted) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= static_cast<unsigned>(rows)) return;
    const double begin = matrix[row], end = matrix[row + 1];
    if (!(0 <= begin && begin <= end && end <= nnz && floor(begin) == begin && floor(end) == end)) {
        dst[row] = nan("");
        return;
    }
    const double* indices = matrix + rows + 1;
    double sum = 0, correction = 0;
    for (int i = static_cast<int>(begin); i < static_cast<int>(end); ++i) {
        const double col = indices[i];
        if (!(0 <= col && col < cols && floor(col) == col)) {
            dst[row] = nan("");
            return;
        }
        const double value = vector[static_cast<int>(col)];
        const double term = weighted ? __dmul_rn(indices[nnz + i], value) : value;
        const double next = sum + term;
        correction += fabs(sum) >= fabs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    dst[row] = sum + correction;
}

void carlo_sparse(double* arena, int elements, cudaStream_t stream, const uint64_t* fields) {
    const uint64_t dst = fields[0], matrix = fields[1], x = fields[2];
    const int rows = positive_int(fields[3]), cols = positive_int(fields[4]);
    const uint64_t nnz = fields[5], weighted = fields[6], capacity = elements;
    if (fields[7] || weighted > 1 || nnz > capacity || dst > capacity || matrix > capacity || x > capacity)
        throw std::runtime_error("invalid CR01 CSR metadata");
    const uint64_t words = static_cast<uint64_t>(rows) + 1 + nnz * (1 + weighted);
    if (matrix + words > capacity || x + cols > capacity || dst + rows > capacity ||
        (dst < matrix + words && matrix < dst + rows) || (dst < x + cols && x < dst + rows))
        throw std::runtime_error("invalid CR01 CSR ranges");
    csr_rows<<<(rows + 255u) / 256u, 256, 0, stream>>>(arena + dst, arena + matrix, arena + x,
                                                      rows, cols, static_cast<int>(nnz), weighted != 0);
    check(cudaGetLastError(), "resident CSR product");
}
} // namespace
