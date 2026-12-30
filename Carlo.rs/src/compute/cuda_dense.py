"""Private worker for the opt-in CuPy process adapter, not a native CUDA backend."""

import os
import struct
import sys


def send(reply, tag, payload=b""):
    reply.write(tag)
    reply.write(payload)
    reply.flush()


def read_matrix(request, host):
    remaining = memoryview(host).cast("B")
    while remaining:
        size = request.readinto(remaining)
        if not size:
            raise EOFError("incomplete matrix")
        remaining = remaining[size:]


def run(request, reply):
    m, k, n = struct.unpack("<III", request.read(12))
    import cupy as cp
    import numpy as np

    runtime = cp.cuda.runtime
    if runtime.is_hip:
        raise RuntimeError("HIP/ROCm is not CUDA")
    count = runtime.getDeviceCount()
    if count != 1:
        raise RuntimeError(
            f"expected exactly one visible CUDA device, found {count}; "
            "restrict CUDA_VISIBLE_DEVICES before starting the process"
        )

    # CUDA_VISIBLE_DEVICES remaps the selected device to visible ordinal zero.
    with cp.cuda.Device(0):
        name = runtime.getDeviceProperties(0)["name"]
        if isinstance(name, str):
            name = name.encode("utf-8")
        left = cp.empty((m, k), dtype=cp.float64, order="C")
        right = cp.empty((k, n), dtype=cp.float64, order="C")
        output = cp.empty((m, n), dtype=cp.float64, order="C")
        host_left = np.empty(left.shape, dtype="<f8", order="C")
        host_right = np.empty(right.shape, dtype="<f8", order="C")
        host_output = np.empty(output.shape, dtype="<f8", order="C")

        # Don't invite a large upload until imports and allocations succeeded.
        send(reply, b"LOAD")
        read_matrix(request, host_left)
        left.set(host_left)
        cp.cuda.get_current_stream().synchronize()
        del host_left
        send(reply, b"RDY!", name[:256].ljust(256, b"\0"))

        while True:
            read_matrix(request, host_right)
            right.set(host_right)
            cp.matmul(left, right, out=output)
            output.get(out=host_output, blocking=True)
            send(reply, b"DATA", memoryview(host_output).cast("B"))


if __name__ == "__main__":
    # Reserve a buffered binary channel under -u. Redirect even native library
    # diagnostics on stdout to stderr before importing CuPy.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as channel:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            run(sys.stdin.buffer, channel)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")
            send(channel, b"FAIL", message[:1024].ljust(1024, b"\0"))
            sys.exit(1)
