# Give it another spin - with the .mojo ending
# Is this really mainly just Python?

from gpu import block_dim, block_idx, thread_idx
from gpu.host import DeviceContext
from math import ceildiv
from memory import UnsafePointer

# 1. Define the device kernel
fn saxpy_kernel(
    a: Float32,
    x: UnsafePointer[Float32],
    y: UnsafePointer[Float32],
    n: Int,
):
    # 0-based global thread index
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx < n:
        y[idx] = a * x[idx] + y[idx]

# 2. Allocate device buffers via DeviceContext and enqueue kernel
def main():
    alias N = 1_000_000
    alias THREADS = 256
    var a: Float32 = 2.0

    with DeviceContext() as ctx:
        # Allocate host and device buffers
        var x_host = ctx.enqueue_create_host_buffer[DType.float32](N)
        var y_host = ctx.enqueue_create_host_buffer[DType.float32](N)
        var x_dev = ctx.enqueue_create_buffer[DType.float32](N)
        var y_dev = ctx.enqueue_create_buffer[DType.float32](N)

        # Initialize host data
        for i in range(N):
            x_host[i] = 1.0
            y_host[i] = 2.0

        # Copy Host -> Device
        ctx.enqueue_copy(x_dev, x_host)
        ctx.enqueue_copy(y_dev, y_host)

        # Launch kernel on the GPU stream
        var blocks = ceildiv(N, THREADS)
        ctx.enqueue_function[saxpy_kernel](
            a,
            x_dev.unsafe_ptr(),
            y_dev.unsafe_ptr(),
            N,
            grid_dim=blocks,
            block_dim=THREADS,
        )

        # Copy Device -> Host and synchronize stream
        ctx.enqueue_copy(y_host, y_dev)
        ctx.synchronize()
