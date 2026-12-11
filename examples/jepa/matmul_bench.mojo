# The five matrix products of predictor.mojo's tuning three ways: cuBLAS
# through MAX's linalg (linalg.matmul.vendor.blas, what predictor.mojo
# calls), and linalg's own GPU matmul in Mojo without and with tensor
# cores. For each shape the milliseconds a product (200 after 20) and how
# far 2000 entries are from the products in f64.
#
#   cd build/mojo && pixi run mojo run ../../examples/jepa/matmul_bench.mojo
#
# RTX 4050 laptop, on mains, Mojo 1.2.0, 2026-12-11: cuBLAS 0.45 to 0.54
# ms, apart 8e-06 to 5e-05 of products up to 20 to 80; without tensor
# cores 0.36 to 0.42 ms, apart 0.005 to 0.024; with them 0.21 to 0.25 ms,
# apart 0.013 to 0.053. So the tuning calls cuBLAS: faster ones are there,
# none of them exact in f32 on this card.
from std.time import perf_counter_ns
from std.random import random_float64, seed
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from linalg.matmul.vendor.blas import matmul as blas_matmul
from linalg.matmul.gpu import _matmul_gpu


def one[M: Int, N: Int, K: Int](ctx: DeviceContext, name: String) raises:
    comptime la = row_major[M, K]()
    comptime lb = row_major[K, N]()
    comptime lc = row_major[M, N]()
    var ba = ctx.enqueue_create_buffer[DType.float32](M * K)
    var bb = ctx.enqueue_create_buffer[DType.float32](K * N)
    var c0 = ctx.enqueue_create_buffer[DType.float32](M * N)
    var c1 = ctx.enqueue_create_buffer[DType.float32](M * N)
    var c2 = ctx.enqueue_create_buffer[DType.float32](M * N)
    with ba.map_to_host() as h:
        for i in range(M * K):
            h[i] = Float32(random_float64(-1.0, 1.0))
    with bb.map_to_host() as h:
        for i in range(K * N):
            h[i] = Float32(random_float64(-1.0, 1.0))
    var a = TileTensor(ba, la)
    var b = TileTensor(bb, lb)
    var t0 = TileTensor(c0, lc)
    var t1 = TileTensor(c1, lc)
    var t2 = TileTensor(c2, lc)
    comptime reps = 200
    var ms = List[Float64]()
    for which in range(3):
        for r in range(reps + 20):
            if r == 20:
                ctx.synchronize()
                ms.append(Float64(perf_counter_ns()))
            if which == 0:
                blas_matmul(ctx, t0, a, b, c_row_major=True)
            elif which == 1:
                _matmul_gpu[use_tensor_core=False](t1, a.as_imm(), b.as_imm(), ctx)
            else:
                _matmul_gpu[use_tensor_core=True](t2, a.as_imm(), b.as_imm(), ctx)
        ctx.synchronize()
        ms[which] = (Float64(perf_counter_ns()) - ms[which]) / 1.0e6 / Float64(reps)
    # how far from the products in f64, of 2000 entries
    var e = List[Float64](length=3, fill=0.0)
    var top = 0.0
    with ba.map_to_host() as ha:
        with bb.map_to_host() as hb:
            with c0.map_to_host() as h0:
                with c1.map_to_host() as h1:
                    with c2.map_to_host() as h2:
                        for s in range(2000):
                            var i = (s * 7919) % M
                            var j = (s * 104729) % N
                            var x = 0.0
                            for k in range(K):
                                x += Float64(ha[i * K + k]) * Float64(hb[k * N + j])
                            top = max(top, abs(x))
                            e[0] = max(e[0], abs(Float64(h0[i * N + j]) - x))
                            e[1] = max(e[1], abs(Float64(h1[i * N + j]) - x))
                            e[2] = max(e[2], abs(Float64(h2[i * N + j]) - x))
    print(name, M, "x", N, "x", K, "ms a product: cuBLAS", ms[0], "native", ms[1], "native tensor cores", ms[2])
    print("   most apart from f64 (largest product", top, "): cuBLAS", e[0], "native", e[1], "tensor cores", e[2])


def main() raises:
    seed(1)
    var ctx = DeviceContext()
    one[4096, 1024, 256](ctx, "forward 1")
    one[4096, 256, 1024](ctx, "forward 2")
    one[4096, 1024, 256](ctx, "back to hidden")
    one[1024, 256, 4096](ctx, "gradient 1")
    one[256, 1024, 4096](ctx, "gradient 2")
