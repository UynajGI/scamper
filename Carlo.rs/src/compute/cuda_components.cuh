#pragma once

namespace {
using ComponentIndex = unsigned long long;

__global__ void init_parents(ComponentIndex* parents, unsigned vertices, unsigned total) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) parents[i] = i % vertices;
}

__device__ ComponentIndex component_root(ComponentIndex* parents, ComponentIndex node) {
    for (;;) {
        const auto next = atomicCAS(parents + node, 0ULL, 0ULL);
        if (next == node) return node;
        const auto grand = atomicCAS(parents + next, 0ULL, 0ULL);
        if (grand == next) return next;
        atomicCAS(parents + node, next, grand);
        node = grand;
    }
}

__global__ void join_edges(ComponentIndex* parents, const double* endpoints,
                           const double* sites, const double* bonds,
                           unsigned vertices, unsigned edges, unsigned total) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total || !bonds[i]) return;
    const unsigned start = (i / edges) * vertices;
    const unsigned e = 2 * (i % edges);
    const double x = endpoints[e], y = endpoints[e + 1];
    if (!(x >= 0 && x < vertices && y >= 0 && y < vertices)) return;
    ComponentIndex a = static_cast<ComponentIndex>(x), b = static_cast<ComponentIndex>(y);
    if (x != a || y != b || !sites[start + a] || !sites[start + b]) return;
    auto* group = parents + start;
    for (;;) {
        a = component_root(group, a);
        b = component_root(group, b);
        if (a == b) return;
        // Only a root may be linked. Decreasing indices preclude cycles even if the lower root moves.
        const auto hi = a > b ? a : b;
        const auto lo = a > b ? b : a;
        if (atomicCAS(group + hi, hi, lo) == hi) return;
    }
}

__global__ void label_vertices(double* labels, ComponentIndex* parents, const double* sites,
                               unsigned vertices, unsigned total) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const unsigned node = i % vertices;
    labels[i] = sites[i] ? component_root(parents + (i - node), node) : vertices;
}

void carlo_components(double* out, const double* packed, unsigned vertices, unsigned edges,
                      unsigned batch, cudaStream_t stream) {
    static_assert(sizeof(ComponentIndex) == sizeof(double));
    const unsigned total = vertices * batch;
    const unsigned blocks = (total + 255u) / 256u;
    auto* parents = reinterpret_cast<ComponentIndex*>(out + total);
    const double* sites = packed + 2 * edges;
    init_parents<<<blocks, 256, 0, stream>>>(parents, vertices, total);
    check(cudaGetLastError(), "init_parents");
    if (edges) {
        const unsigned count = edges * batch;
        join_edges<<<(count + 255u) / 256u, 256, 0, stream>>>(
            parents, packed, sites, sites + total, vertices, edges, count);
        check(cudaGetLastError(), "join_edges");
    }
    label_vertices<<<blocks, 256, 0, stream>>>(out, parents, sites, vertices, total);
    check(cudaGetLastError(), "label_vertices");
}
} // namespace
