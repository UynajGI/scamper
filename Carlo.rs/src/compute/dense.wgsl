// Fixed plan dimensions. All three matrices are unpadded and row-major.
override M: u32;
override K: u32;
override N: u32;

@group(0) @binding(0) var<storage, read> left: array<f64>;
@group(0) @binding(1) var<storage, read> right: array<f64>;
@group(0) @binding(2) var<storage, read_write> output: array<f64>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    let row = id.y;
    if (row >= M || col >= N) {
        return;
    }

    // WGSL zero-initializes the typed accumulator without a float literal.
    var sum: f64;
    for (var i = 0u; i < K; i++) {
        sum += left[row * K + i] * right[i * N + col];
    }
    output[row * N + col] = sum;
}
