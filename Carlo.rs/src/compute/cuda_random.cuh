#pragma once

__device__ inline uint64_t carlo_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ inline uint64_t carlo_fold(uint64_t x, uint64_t domain, uint64_t value) {
    return carlo_mix(x ^ domain ^ carlo_mix(value + ((domain << 17) | (domain >> 47))));
}

// RngEvent v1 uses only word zero, hence only SplitMix states zero and three.
__global__ void carlo_uniform(double* out, int n, uint64_t parent, uint64_t step,
                              uint64_t sample, uint64_t purpose, uint64_t draw) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned>(n)) return;
    uint64_t s = carlo_mix(parent ^ 0x45564e5400000001ULL ^ 0x53435554544c4552ULL);
    s = carlo_fold(s, 0x5441534bULL, step);
    s = carlo_fold(s, 0x52554e00ULL, sample + i);
    s = carlo_fold(s, 0x434841494e00ULL, purpose);
    s = carlo_fold(s, 0x5245504c49434100ULL, draw);
    s = carlo_fold(s, 0x544852454144ULL, 0);
    s = carlo_fold(s, 0x504841534500ULL, 0);
    s = carlo_fold(s, 0x535542535452ULL, 0);
    const uint64_t first = carlo_mix(s);
    const uint64_t sum = first + carlo_mix(s + 3ULL * 0x9e3779b97f4a7c15ULL);
    const uint64_t word = ((sum << 23) | (sum >> 41)) + first;
    out[i] = static_cast<double>(word >> 11) * 0x1p-53;
}
