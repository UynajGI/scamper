// Bind exact, unpadded arrays: the last workgroup can be partial.
@group(0) @binding(0) var<storage, read_write> left: array<u32>;
@group(0) @binding(1) var<storage, read> right: array<u32>;
@group(0) @binding(2) var<storage, read> ops: array<u32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&left)) {
        return;
    }

    var acc = left[i];
    let rhs = right[i];
    let count = arrayLength(&ops);
    for (var pc = 0u; pc < count; pc++) {
        // WordOp discriminants, in declaration order.
        switch ops[pc] {
            case 0u: { acc = acc & rhs; }
            case 1u: { acc = acc | rhs; }
            case 2u: { acc = acc ^ rhs; }
            case 3u: { acc = acc + rhs; }
            case 4u: { acc = acc - rhs; }
            case 5u: { acc = countOneBits(acc ^ rhs); }
            default: { return; }
        }
    }
    left[i] = acc;
}
