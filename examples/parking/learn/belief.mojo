# The learned belief on the GPU (belief.ent; README.md): check/belief.py's
# network, its layers as products of matrices (MAX's linalg over cuBLAS),
# what is between them a thread a number. In f32.
#
# A batch is B windows of T + A records (A: the furthest look ahead), a
# row for each record: row t * B + b is record starts[b] + t. All rows go
# forward (the later ones are what the guesses ahead are held against);
# the loss is of the rows t < T.
#
# Weights lie a row an output unit (out x in): W1, Wg, Wnx, Wnh, Wa, Wo,
# Wp5, Wp10; the biases one after another in `rest`: b1, bg, bn, ba, bo,
# bp5, bp10.
from std.math import ceildiv, sqrt, tanh, log, cos, sin, exp, atan2, floor
from std.memory import Layout
from std.sys import has_accelerator

from layout import ImmTileTensor, MutTileTensor, TensorLayout, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from linalg.matmul.vendor.blas import matmul as blas_matmul

comptime GBLOCK = 256
comptime RAYS = 734
comptime D = 360
comptime NIN = 4 * RAYS + 4 * D + 8
comptime T = 40
comptime A = 10
comptime SCALE = 15.0
# A record on the device, in u16: the rays' ranges (5 mm; the low 12
# bits, at most 15 m) with their sights above them; the grid and the
# truth along the 360 (5 mm, 65535: nothing); what was known 5 and 10
# records before seen from here, and what the cameras have now along the
# 360 (mm, 65535: nothing). And in f32, 12 a record: how the car moved
# since the record before, its speed and wheel, which vehicle, and how it
# moves in the next 5 and 10 records.
comptime O_R = 0
comptime O_G = RAYS
comptime O_T = O_G + D
comptime O_B5 = O_T + D
comptime O_B10 = O_B5 + D
comptime O_C = O_B10 + D
comptime STRIDE = O_C + D
comptime AUX = 12
comptime NONE = 65535

def mix(x: UInt64) -> UInt64:
    var z = x + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def unit(key: UInt64, n: UInt64) -> Float64:
    return Float64(mix(key ^ mix(n)) >> 11) / 9007199254740992.0


def normal(key: UInt64, n: UInt64) -> Float64:
    var u = unit(key, 2 * n) + 1.0e-12
    var v = unit(key, 2 * n + 1)
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v)


def sigmoid32(x: Float32) -> Float32:
    return 1.0 / (1.0 + exp(-x))


# What the network is given of each row's record.
def feat_kernel[
    LT: TensorLayout
](
    data: ImmTileTensor[.uint16, LT, ImmUntrackedOrigin],
    aux: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    starts: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    x: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    batch: Int32, rows: Int32,
):
    comptime assert x.flat_rank == 1, "rows"
    var tid = global_idx.x
    if tid >= Int(rows) * NIN:
        return
    var row = tid // NIN
    var j = tid % NIN
    var rec = Int(starts[row % Int(batch)]) + row // Int(batch)
    var at = rec * STRIDE
    var v: Float32 = 0.0
    if j < 4 * RAYS:
        var word = Int(data[at + O_R + j % RAYS])
        var sight = word >> 12
        var what = j // RAYS
        if what == 0:
            if sight >= 5:
                v = 1.0
        elif what == 1:
            if sight != 0:
                v = Float32(word & 4095) * 0.005 / Float32(SCALE)
                if v > 1.0:
                    v = 1.0
        elif what == 2:
            if sight == 5:
                v = 1.0
        elif sight == 0:
            v = 1.0
    elif j < 4 * RAYS + D:
        if Int(data[at + O_G + j - 4 * RAYS]) != NONE:
            v = 1.0
    elif j < 4 * RAYS + 2 * D:
        var g = Int(data[at + O_G + j - 4 * RAYS - D])
        v = 1.0
        if g != NONE:
            v = Float32(g) * 0.005 / Float32(SCALE)
    elif j < 4 * RAYS + 3 * D:
        if Int(data[at + O_C + j - 4 * RAYS - 2 * D]) != NONE:
            v = 1.0
    elif j < 4 * RAYS + 4 * D:
        var c = Int(data[at + O_C + j - 4 * RAYS - 3 * D])
        v = 1.0
        if c != NONE:
            v = Float32(c) * 0.001 / Float32(SCALE)
    elif j < 4 * RAYS + 4 * D + 5:
        v = aux[rec * AUX + j - 4 * RAYS - 4 * D]
    else:
        if Int(aux[rec * AUX + 5]) == j - 4 * RAYS - 4 * D - 5:
            v = 1.0
    x[tid] = v


# pre + the bias of its column, and through: 0 relu, 1 tanh, 3 as it is.
def act_kernel[
    LT: TensorLayout
](
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    pre: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    off: Int32, cols: Int32, n: Int32, mode: Int32,
):
    comptime assert pre.flat_rank == 1, "rows"
    var tid = global_idx.x
    if tid >= Int(n):
        return
    var s = pre[tid] + rest[Int(off) + tid % Int(cols)]
    if mode == 0:
        if s < 0.0:
            s = 0.0
    elif mode == 1:
        s = tanh(s)
    pre[tid] = s


# Step t's [u, h before].
def cat_kernel[
    LT: TensorLayout
](
    u: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    cat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    catall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, hid32: Int32,
):
    comptime assert u.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= b * 2 * hid:
        return
    var r = tid // (2 * hid)
    var j = tid % (2 * hid)
    var v: Float32 = 0.0
    if j < hid:
        v = u[(t * b + r) * hid + j]
    elif t > 0:
        v = hall[((t - 1) * b + r) * hid + j - hid]
    cat[tid] = v
    catall[(t * b + r) * 2 * hid + j] = v


# The gates z and r, and r * h before.
def gate_kernel[
    LT: TensorLayout
](
    pre: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zr: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rh: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rhall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, hid32: Int32,
):
    comptime assert pre.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= b * 2 * hid:
        return
    var r = tid // (2 * hid)
    var j = tid % (2 * hid)
    var s = sigmoid32(pre[tid] + rest[hid + j])
    zr[(t * b + r) * 2 * hid + j] = s
    if j >= hid:
        var hp: Float32 = 0.0
        if t > 0:
            hp = hall[((t - 1) * b + r) * hid + j - hid]
        rh[r * hid + j - hid] = s * hp
        rhall[(t * b + r) * hid + j - hid] = s * hp


# n and the h of step t. (hall is read at t - 1 and written at t.)
def h_kernel[
    LT: TensorLayout
](
    un: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    nh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zr: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    nall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, hid32: Int32,
):
    comptime assert un.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= b * hid:
        return
    var r = tid // hid
    var j = tid % hid
    var row = t * b + r
    var n = tanh(un[row * hid + j] + nh[tid] + rest[3 * hid + j])
    var z = zr[row * 2 * hid + j]
    var hp: Float32 = 0.0
    if t > 0:
        hp = hall[(row - b) * hid + j]
    hall[row * hid + j] = (1.0 - z) * n + z * hp
    nall[row * hid + j] = n


# [h, how the car moves in the next k records].
def ci_kernel[
    LT: TensorLayout
](
    hall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    aux: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    starts: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    ci: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    k: Int32, batch: Int32, rows: Int32, hid32: Int32,
):
    comptime assert ci.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var wide = hid + 3
    var tid = global_idx.x
    if tid >= Int(rows) * wide:
        return
    var row = tid // wide
    var j = tid % wide
    if j < hid:
        ci[tid] = hall[row * hid + j]
    else:
        var at = (Int(starts[row % Int(batch)]) + row // Int(batch)) * AUX
        var o = 6 if k == 5 else 9
        ci[tid] = aux[at + o + j - hid]


# The loss along a row's rays and what it asks of the head's output, as
# it lies and turned. k 0: now; else of the record k on.
def loss_kernel[
    LT: TensorLayout
](
    o: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    data: ImmTileTensor[.uint16, LT, ImmUntrackedOrigin],
    starts: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    dout: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    doutt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    loss: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    k: Int32, batch: Int32, rows32: Int32, hid32: Int32, weight: Float32,
):
    comptime assert o.flat_rank == 1, "rows"
    var rows = Int(rows32)
    var b = Int(batch)
    var tid = global_idx.x
    if tid >= rows * D:
        return
    var row = tid // D
    var d = tid % D
    var t = row // b
    var dl: Float32 = 0.0
    var dr: Float32 = 0.0
    if t < T:
        var at = (Int(starts[row % b]) + t + Int(k)) * STRIDE
        # What is known, metres (-1: nothing): now the nearer of the grid
        # and the cameras' points, ahead what was known seen from here.
        var g: Float32 = -1.0
        if k == 0:
            var gw = Int(data[at + O_G + d])
            var cw = Int(data[at + O_C + d])
            if gw != NONE:
                g = Float32(gw) * 0.005
            if cw != NONE:
                var c = Float32(cw) * 0.001
                if g < 0.0 or c < g:
                    g = c
        else:
            var bw = Int(data[at + (O_B5 if k == 5 else O_B10) + d])
            if bw != NONE:
                g = Float32(bw) * 0.001
        var truth: Float32 = -1.0
        var tw = Int(data[at + O_T + d])
        if tw != NONE:
            truth = Float32(tw) * 0.005
        var bo = 5 * Int(hid32)
        var logit = o[row * 2 * D + d] + rest[bo + d]
        var base: Float32 = 1.0
        if g >= 0.0:
            logit += 3.0
            base = g / Float32(SCALE)
        else:
            logit -= 3.0
        var delta = o[row * 2 * D + D + d] + rest[bo + D + d]
        var w = weight / Float32(b * D * T)
        var pr = sigmoid32(logit)
        var l: Float32
        if truth >= 0.0:
            l = -log(pr + 1.0e-7)
            dl = (pr - 1.0) * w
            # (How far: the nearer the truth, the more a centimetre counts.)
            var err = (base + delta) * Float32(SCALE) - truth
            var mag = err if err >= 0.0 else -err
            var near = 1.0 / (0.5 + truth)
            if mag < 0.01:
                l += 0.5 * err * err / 0.01 * near
                dr = err / 0.01 * near * Float32(SCALE) * w
            else:
                l += (mag - 0.005) * near
                dr = (Float32(SCALE) if err > 0.0 else -Float32(SCALE)) * near * w
        else:
            l = -log(1.0 - pr + 1.0e-7)
            dl = pr * w
        loss[tid] = loss[tid] + l * w
    dout[row * 2 * D + d] = dl
    dout[row * 2 * D + D + d] = dr
    doutt[d * rows + row] = dl
    doutt[(D + d) * rows + row] = dr


# Back through a relu: d where the unit was on, and turned.
def relu_back_kernel[
    LT: TensorLayout
](
    q: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rows32: Int32, cols32: Int32,
):
    comptime assert q.flat_rank == 1, "rows"
    var rows = Int(rows32)
    var cols = Int(cols32)
    var tid = global_idx.x
    if tid >= rows * cols:
        return
    var v = d[tid]
    if q[tid] <= 0.0:
        v = 0.0
    d[tid] = v
    dt[(tid % cols) * rows + tid // cols] = v


# A guess ahead: what the head asks of it and the pull to the h of k
# records on (held still), back through its tanh; and turned.
def dp_kernel[
    LT: TensorLayout
](
    dc: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    c: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dp: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dpt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    k: Int32, batch: Int32, rows32: Int32, hid32: Int32, latent: Float32,
):
    comptime assert c.flat_rank == 1, "rows"
    var rows = Int(rows32)
    var hid = Int(hid32)
    var b = Int(batch)
    var tid = global_idx.x
    if tid >= rows * hid:
        return
    var row = tid // hid
    var j = tid % hid
    var v: Float32 = 0.0
    if row // b < T:
        var cv = c[tid]
        var lat = cv - hall[(row + Int(k) * b) * hid + j]
        v = (dc[tid] + latent * lat / Float32(b * hid * T)) * (1.0 - cv * cv)
    dp[tid] = v
    dpt[j * rows + row] = v


# dst += src, the first dcols of each of src's rows of scols.
def add_kernel[
    LT: TensorLayout
](
    src: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dst: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rows: Int32, dcols32: Int32, scols: Int32,
):
    comptime assert src.flat_rank == 1, "rows"
    var dcols = Int(dcols32)
    var tid = global_idx.x
    if tid >= Int(rows) * dcols:
        return
    dst[tid] = dst[tid] + src[(tid // dcols) * Int(scols) + tid % dcols]


# The sums of a turned matrix's rows (cols x rows), into the biases'
# gradient at off: in place of what is there, or added.
def sum_kernel[
    LT: TensorLayout
](
    dt: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    off: Int32, cols: Int32, rows: Int32, more: Int32,
):
    comptime assert dt.flat_rank == 1, "rows"
    var c = global_idx.x
    if c >= Int(cols):
        return
    var s: Float32 = 0.0
    for r in range(Int(rows)):
        s += dt[c * Int(rows) + r]
    if more != 0:
        s += grad[Int(off) + c]
    grad[Int(off) + c] = s


# Back through step t: all that is asked of h, and of n before its tanh.
def back1_kernel[
    LT: TensorLayout
](
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    carry: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zr: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    nall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dhb: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dn: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dnall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dnt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, rows32: Int32, hid32: Int32,
):
    comptime assert dh.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var tid = global_idx.x
    if tid >= b * hid:
        return
    var r = tid // hid
    var j = tid % hid
    var row = Int(t32) * b + r
    var d = dh[row * hid + j] + carry[tid]
    var z = zr[row * 2 * hid + j]
    var n = nall[row * hid + j]
    var v = d * (1.0 - z) * (1.0 - n * n)
    dhb[tid] = d
    dn[tid] = v
    dnall[row * hid + j] = v
    dnt[j * Int(rows32) + row] = v


# Of the gates before their sigmoids.
def back2_kernel[
    LT: TensorLayout
](
    dhb: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    drh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zr: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    nall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dzr: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dzrall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dzrt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, rows32: Int32, hid32: Int32,
):
    comptime assert dhb.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= b * 2 * hid:
        return
    var r = tid // (2 * hid)
    var j = tid % (2 * hid)
    var row = t * b + r
    var jj = j if j < hid else j - hid
    var hp: Float32 = 0.0
    if t > 0:
        hp = hall[(row - b) * hid + jj]
    var g = zr[row * 2 * hid + j]
    var v: Float32
    if j < hid:
        v = dhb[r * hid + jj] * (hp - nall[row * hid + jj]) * g * (1.0 - g)
    else:
        v = drh[r * hid + jj] * hp * g * (1.0 - g)
    dzr[tid] = v
    dzrall[row * 2 * hid + j] = v
    dzrt[j * Int(rows32) + row] = v


# What step t asks of the h before, and of u by way of the gates.
def back3_kernel[
    LT: TensorLayout
](
    dhb: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    drh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dcat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zr: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    carry: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    du: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    t32: Int32, batch: Int32, hid32: Int32,
):
    comptime assert dhb.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var b = Int(batch)
    var tid = global_idx.x
    if tid >= b * hid:
        return
    var r = tid // hid
    var j = tid % hid
    var row = Int(t32) * b + r
    carry[tid] = (
        dhb[tid] * zr[row * 2 * hid + j] + drh[tid] * zr[row * 2 * hid + hid + j]
        + dcat[r * 2 * hid + hid + j]
    )
    du[row * hid + j] = dcat[r * 2 * hid + j]


# All that is asked of u, back through its relu; and turned.
def du_kernel[
    LT: TensorLayout
](
    du2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    u: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    du: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dut: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rows32: Int32, hid32: Int32,
):
    comptime assert u.flat_rank == 1, "rows"
    var rows = Int(rows32)
    var hid = Int(hid32)
    var tid = global_idx.x
    if tid >= rows * hid:
        return
    var v = du[tid] + du2[tid]
    if u[tid] <= 0.0:
        v = 0.0
    du[tid] = v
    dut[(tid % hid) * rows + tid // hid] = v


def adam_kernel[
    LT: TensorLayout
](
    grad: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    m: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    v: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    size: Int32, rate: Float32, c1: Float32, c2: Float32,
):
    comptime assert w.flat_rank == 1, "rows"
    var i = global_idx.x
    if i >= Int(size):
        return
    var g = grad[i]
    if g > 5.0:
        g = 5.0
    elif g < -5.0:
        g = -5.0
    var mi = 0.9 * m[i] + 0.1 * g
    var vi = 0.999 * v[i] + 0.001 * g * g
    m[i] = mi
    v[i] = vi
    w[i] = w[i] - rate * (mi / c1) / (sqrt(vi / c2) + 1.0e-8)


comptime FB = DeviceBuffer[DType.float32]
comptime UB = DeviceBuffer[DType.uint16]


def held(x: List[Float32]):
    pass


def held_whole(x: List[Int32]):
    pass


# A matrix's first weights: normal, gain / sqrt(inputs).
def begin(ctx: DeviceContext, seed: UInt64, buf: FB, n: Int, inputs: Int, gain: Float64, which: Int) raises:
    var w = List[Float32](length=n, fill=0.0)
    var key = mix(seed * 16 + UInt64(which))
    var s = gain / sqrt(Float64(inputs))
    for i in range(n):
        w[i] = Float32(normal(key, UInt64(i)) * s)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=w.unsafe_ptr())
    ctx.synchronize()
    held(w)


# A set of records: made here file by file, then on the device; and where
# its windows begin.
struct Data(Movable):
    var n: Int
    var episodes: Int
    var sent: Bool
    var host: List[UInt16]
    var hostaux: List[Float32]
    var episode: List[Int32]
    var buf: UB
    var aux: FB
    var windows: List[Int32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.n = 0
        self.episodes = 0
        self.sent = False
        self.host = List[UInt16]()
        self.hostaux = List[Float32]()
        self.episode = List[Int32]()
        self.buf = ctx.enqueue_create_buffer[.uint16](1)
        self.aux = ctx.enqueue_create_buffer[.float32](1)
        self.windows = List[Int32]()


struct Net(Movable):
    var ctx: DeviceContext
    var hid: Int
    var batch: Int
    var rows: Int
    var seed: UInt64
    var steps: Int
    var drawn: Int
    var starts: List[Int32]
    var host: List[Float32]
    var bstarts: DeviceBuffer[DType.int32]
    # The weights, their gradients and Adam's moments.
    var w1: FB
    var g1: FB
    var m1: FB
    var v1: FB
    var wg: FB
    var gg: FB
    var mg: FB
    var vg: FB
    var wx: FB
    var gx: FB
    var mx: FB
    var vx: FB
    var wh: FB
    var gh: FB
    var mh: FB
    var vh: FB
    var wa: FB
    var ga: FB
    var ma: FB
    var va: FB
    var wo: FB
    var go: FB
    var mo: FB
    var vo: FB
    var wp: FB
    var gp: FB
    var mp: FB
    var vp: FB
    var wq: FB
    var gq: FB
    var mq: FB
    var vq: FB
    var wr: FB
    var gr: FB
    var mr: FB
    var vr: FB
    var ta: FB
    var to: FB
    # A batch's: all rows.
    var x: FB
    var u: FB
    var un: FB
    var catall: FB
    var zr: FB
    var rhall: FB
    var nall: FB
    var hall: FB
    var ci: FB
    var c: FB
    var q: FB
    var o: FB
    var dout: FB
    var doutt: FB
    var dq: FB
    var dqt: FB
    var dhh: FB
    var dp: FB
    var dpt: FB
    var dci: FB
    var dh: FB
    var dnall: FB
    var dnt: FB
    var dzrall: FB
    var dzrt: FB
    var du: FB
    var dut: FB
    var du2: FB
    var loss: FB
    # A step's.
    var cat: FB
    var zrpre: FB
    var rh: FB
    var nh: FB
    var dhb: FB
    var dn: FB
    var drh: FB
    var dzr: FB
    var dcat: FB
    var carry: FB

    def __init__(out self, hid: Int, batch: Int, seed: UInt64) raises:
        self.ctx = DeviceContext()
        self.hid = hid
        self.batch = batch
        var rows = (T + A) * batch
        self.rows = rows
        self.seed = seed
        self.steps = 0
        self.drawn = 0
        self.starts = List[Int32](length=batch, fill=0)
        self.host = List[Float32](length=rows * D, fill=0.0)
        self.bstarts = self.ctx.enqueue_create_buffer[.int32](batch)
        var n1 = hid * NIN
        var ng = 4 * hid * hid
        var nh = hid * hid
        var no = 2 * D * hid
        var np = hid * (hid + 3)
        var nr = 7 * hid + 2 * D
        self.w1 = self.ctx.enqueue_create_buffer[.float32](n1)
        self.g1 = self.ctx.enqueue_create_buffer[.float32](n1)
        self.m1 = self.ctx.enqueue_create_buffer[.float32](n1)
        self.v1 = self.ctx.enqueue_create_buffer[.float32](n1)
        self.wg = self.ctx.enqueue_create_buffer[.float32](ng)
        self.gg = self.ctx.enqueue_create_buffer[.float32](ng)
        self.mg = self.ctx.enqueue_create_buffer[.float32](ng)
        self.vg = self.ctx.enqueue_create_buffer[.float32](ng)
        self.wx = self.ctx.enqueue_create_buffer[.float32](nh)
        self.gx = self.ctx.enqueue_create_buffer[.float32](nh)
        self.mx = self.ctx.enqueue_create_buffer[.float32](nh)
        self.vx = self.ctx.enqueue_create_buffer[.float32](nh)
        self.wh = self.ctx.enqueue_create_buffer[.float32](nh)
        self.gh = self.ctx.enqueue_create_buffer[.float32](nh)
        self.mh = self.ctx.enqueue_create_buffer[.float32](nh)
        self.vh = self.ctx.enqueue_create_buffer[.float32](nh)
        self.wa = self.ctx.enqueue_create_buffer[.float32](nh)
        self.ga = self.ctx.enqueue_create_buffer[.float32](nh)
        self.ma = self.ctx.enqueue_create_buffer[.float32](nh)
        self.va = self.ctx.enqueue_create_buffer[.float32](nh)
        self.wo = self.ctx.enqueue_create_buffer[.float32](no)
        self.go = self.ctx.enqueue_create_buffer[.float32](no)
        self.mo = self.ctx.enqueue_create_buffer[.float32](no)
        self.vo = self.ctx.enqueue_create_buffer[.float32](no)
        self.wp = self.ctx.enqueue_create_buffer[.float32](np)
        self.gp = self.ctx.enqueue_create_buffer[.float32](np)
        self.mp = self.ctx.enqueue_create_buffer[.float32](np)
        self.vp = self.ctx.enqueue_create_buffer[.float32](np)
        self.wq = self.ctx.enqueue_create_buffer[.float32](np)
        self.gq = self.ctx.enqueue_create_buffer[.float32](np)
        self.mq = self.ctx.enqueue_create_buffer[.float32](np)
        self.vq = self.ctx.enqueue_create_buffer[.float32](np)
        self.wr = self.ctx.enqueue_create_buffer[.float32](nr)
        self.gr = self.ctx.enqueue_create_buffer[.float32](nr)
        self.mr = self.ctx.enqueue_create_buffer[.float32](nr)
        self.vr = self.ctx.enqueue_create_buffer[.float32](nr)
        self.ta = self.ctx.enqueue_create_buffer[.float32](nh)
        self.to = self.ctx.enqueue_create_buffer[.float32](no)
        self.x = self.ctx.enqueue_create_buffer[.float32](rows * NIN)
        self.u = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.un = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.catall = self.ctx.enqueue_create_buffer[.float32](rows * 2 * hid)
        self.zr = self.ctx.enqueue_create_buffer[.float32](rows * 2 * hid)
        self.rhall = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.nall = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.hall = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.ci = self.ctx.enqueue_create_buffer[.float32](rows * (hid + 3))
        self.c = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.q = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.o = self.ctx.enqueue_create_buffer[.float32](rows * 2 * D)
        self.dout = self.ctx.enqueue_create_buffer[.float32](rows * 2 * D)
        self.doutt = self.ctx.enqueue_create_buffer[.float32](rows * 2 * D)
        self.dq = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dqt = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dhh = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dp = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dpt = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dci = self.ctx.enqueue_create_buffer[.float32](rows * (hid + 3))
        self.dh = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dnall = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dnt = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dzrall = self.ctx.enqueue_create_buffer[.float32](rows * 2 * hid)
        self.dzrt = self.ctx.enqueue_create_buffer[.float32](rows * 2 * hid)
        self.du = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.dut = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.du2 = self.ctx.enqueue_create_buffer[.float32](rows * hid)
        self.loss = self.ctx.enqueue_create_buffer[.float32](rows * D)
        self.cat = self.ctx.enqueue_create_buffer[.float32](batch * 2 * hid)
        self.zrpre = self.ctx.enqueue_create_buffer[.float32](batch * 2 * hid)
        self.rh = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.nh = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.dhb = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.dn = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.drh = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.dzr = self.ctx.enqueue_create_buffer[.float32](batch * 2 * hid)
        self.dcat = self.ctx.enqueue_create_buffer[.float32](batch * 2 * hid)
        self.carry = self.ctx.enqueue_create_buffer[.float32](batch * hid)
        self.m1.enqueue_fill(0.0)
        self.v1.enqueue_fill(0.0)
        self.mg.enqueue_fill(0.0)
        self.vg.enqueue_fill(0.0)
        self.mx.enqueue_fill(0.0)
        self.vx.enqueue_fill(0.0)
        self.mh.enqueue_fill(0.0)
        self.vh.enqueue_fill(0.0)
        self.ma.enqueue_fill(0.0)
        self.va.enqueue_fill(0.0)
        self.mo.enqueue_fill(0.0)
        self.vo.enqueue_fill(0.0)
        self.mp.enqueue_fill(0.0)
        self.vp.enqueue_fill(0.0)
        self.mq.enqueue_fill(0.0)
        self.vq.enqueue_fill(0.0)
        self.mr.enqueue_fill(0.0)
        self.vr.enqueue_fill(0.0)
        self.wr.enqueue_fill(0.0)
        self.wo.enqueue_fill(0.0)
        # (The rows t >= T are never written going back.)
        self.dnall.enqueue_fill(0.0)
        self.dnt.enqueue_fill(0.0)
        self.dzrall.enqueue_fill(0.0)
        self.dzrt.enqueue_fill(0.0)
        self.du.enqueue_fill(0.0)
        begin(self.ctx, seed, self.w1, n1, NIN, 1.4, 1)
        begin(self.ctx, seed, self.wg, ng, 2 * hid, 1.0, 2)
        begin(self.ctx, seed, self.wx, nh, hid, 1.0, 3)
        begin(self.ctx, seed, self.wh, nh, hid, 1.0, 4)
        begin(self.ctx, seed, self.wa, nh, hid, 1.4, 5)
        begin(self.ctx, seed, self.wp, np, hid + 3, 1.0, 6)
        begin(self.ctx, seed, self.wq, np, hid + 3, 1.0, 7)
        self.ctx.synchronize()

# The head from `inp` (h, or a guess of it), the loss of pass k, and
# back: the head's gradients (added where `more`), and into dhh what is
# asked of `inp`.
def head(m: MutPointer[Net, MutUntrackedOrigin], data: UB, aux: FB, mut inp: FB, k: Int, weight: Float32, more: Int32, learn: Bool) raises:
    var hid = m[].hid
    var rows = m[].rows
    var h32 = Int32(hid)
    var r32 = Int32(rows)
    var b32 = Int32(m[].batch)
    var lf = row_major(rows * hid)
    var lr = row_major(7 * hid + 2 * D)
    comptime act = act_kernel[type_of(lf)]
    comptime loss = loss_kernel[type_of(lf)]
    comptime relu_back = relu_back_kernel[type_of(lf)]
    comptime add = add_kernel[type_of(lf)]
    comptime sumk = sum_kernel[type_of(lf)]
    var minp = TileTensor(inp, row_major(rows, hid))
    var mq = TileTensor(m[].q, row_major(rows, hid))
    var mo = TileTensor(m[].o, row_major(rows, 2 * D))
    var mwa = TileTensor(m[].wa, row_major(hid, hid))
    var mwo = TileTensor(m[].wo, row_major(2 * D, hid))
    blas_matmul(m[].ctx, mq, minp, mwa, c_row_major=True, transpose_b=True)
    m[].ctx.enqueue_function[act](
        TileTensor(m[].wr, lr).as_imm(), TileTensor(m[].q, lf),
        Int32(4 * hid), h32, Int32(rows * hid), Int32(0),
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, mo, mq, mwo, c_row_major=True, transpose_b=True)
    var lo = row_major(rows * 2 * D)
    m[].ctx.enqueue_function[loss](
        TileTensor(m[].o, lo).as_imm(), TileTensor(m[].wr, lr).as_imm(),
        TileTensor(data, row_major(1)).as_imm(), TileTensor(m[].bstarts, row_major(m[].batch)).as_imm(),
        TileTensor(m[].dout, lo), TileTensor(m[].doutt, lo), TileTensor(m[].loss, row_major(rows * D)),
        Int32(k), b32, r32, h32, weight,
        grid_dim=ceildiv(rows * D, GBLOCK), block_dim=GBLOCK,
    )
    if not learn:
        return
    var mdo = TileTensor(m[].dout, row_major(rows, 2 * D))
    var mdot = TileTensor(m[].doutt, row_major(2 * D, rows))
    var mdq = TileTensor(m[].dq, row_major(rows, hid))
    var mdqt = TileTensor(m[].dqt, row_major(hid, rows))
    var mto = TileTensor(m[].to, row_major(2 * D, hid))
    var mta = TileTensor(m[].ta, row_major(hid, hid))
    var lno = row_major(2 * D * hid)
    var lnh = row_major(hid * hid)
    if more != 0:
        blas_matmul(m[].ctx, mto, mdot, mq, c_row_major=True)
        m[].ctx.enqueue_function[add](
            TileTensor(m[].to, lno).as_imm(), TileTensor(m[].go, lno),
            Int32(2 * D), h32, h32,
            grid_dim=ceildiv(2 * D * hid, GBLOCK), block_dim=GBLOCK,
        )
    else:
        blas_matmul(m[].ctx, TileTensor(m[].go, row_major(2 * D, hid)), mdot, mq, c_row_major=True)
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].doutt, lo).as_imm(), TileTensor(m[].gr, lr),
        Int32(5 * hid), Int32(2 * D), r32, more,
        grid_dim=ceildiv(2 * D, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, mdq, mdo, mwo, c_row_major=True)
    m[].ctx.enqueue_function[relu_back](
        TileTensor(m[].q, lf).as_imm(), TileTensor(m[].dq, lf), TileTensor(m[].dqt, lf), r32, h32,
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    if more != 0:
        blas_matmul(m[].ctx, mta, mdqt, minp, c_row_major=True)
        m[].ctx.enqueue_function[add](
            TileTensor(m[].ta, lnh).as_imm(), TileTensor(m[].ga, lnh), h32, h32, h32,
            grid_dim=ceildiv(hid * hid, GBLOCK), block_dim=GBLOCK,
        )
    else:
        blas_matmul(m[].ctx, TileTensor(m[].ga, row_major(hid, hid)), mdqt, minp, c_row_major=True)
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].dqt, lf).as_imm(), TileTensor(m[].gr, lr),
        Int32(4 * hid), h32, r32, more,
        grid_dim=ceildiv(hid, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, TileTensor(m[].dhh, row_major(rows, hid)), mdq, mwa, c_row_major=True)


# A guess ahead by k records (its weights wp, their gradient gp, its
# bias at `off`): forward, the head on it, and back into dh.
def ahead(m: MutPointer[Net, MutUntrackedOrigin], data: UB, aux: FB, mut wp: FB, mut gp: FB, off: Int, k: Int, latent: Float32, learn: Bool) raises:
    var hid = m[].hid
    var rows = m[].rows
    var wide = hid + 3
    var h32 = Int32(hid)
    var r32 = Int32(rows)
    var b32 = Int32(m[].batch)
    var lf = row_major(rows * hid)
    var lc = row_major(rows * wide)
    var lr = row_major(7 * hid + 2 * D)
    comptime ci = ci_kernel[type_of(lf)]
    comptime act = act_kernel[type_of(lf)]
    comptime dp = dp_kernel[type_of(lf)]
    comptime add = add_kernel[type_of(lf)]
    comptime sumk = sum_kernel[type_of(lf)]
    m[].ctx.enqueue_function[ci](
        TileTensor(m[].hall, lf).as_imm(), TileTensor(aux, row_major(1)).as_imm(),
        TileTensor(m[].bstarts, row_major(m[].batch)).as_imm(), TileTensor(m[].ci, lc),
        Int32(k), b32, r32, h32,
        grid_dim=ceildiv(rows * wide, GBLOCK), block_dim=GBLOCK,
    )
    var mci = TileTensor(m[].ci, row_major(rows, wide))
    var mwp = TileTensor(wp, row_major(hid, wide))
    blas_matmul(m[].ctx, TileTensor(m[].c, row_major(rows, hid)), mci, mwp, c_row_major=True, transpose_b=True)
    m[].ctx.enqueue_function[act](
        TileTensor(m[].wr, lr).as_imm(), TileTensor(m[].c, lf),
        Int32(off), h32, Int32(rows * hid), Int32(1),
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    head(m, data, aux, m[].c, k, 0.5, 1, learn)
    if not learn:
        return
    m[].ctx.enqueue_function[dp](
        TileTensor(m[].dhh, lf).as_imm(), TileTensor(m[].c, lf).as_imm(), TileTensor(m[].hall, lf).as_imm(),
        TileTensor(m[].dp, lf), TileTensor(m[].dpt, lf),
        Int32(k), b32, r32, h32, latent,
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, TileTensor(gp, row_major(hid, wide)), TileTensor(m[].dpt, row_major(hid, rows)), mci, c_row_major=True)
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].dpt, lf).as_imm(), TileTensor(m[].gr, lr),
        Int32(off), h32, r32, Int32(0),
        grid_dim=ceildiv(hid, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, TileTensor(m[].dci, row_major(rows, wide)), TileTensor(m[].dp, row_major(rows, hid)), mwp, c_row_major=True)
    m[].ctx.enqueue_function[add](
        TileTensor(m[].dci, lc).as_imm(), TileTensor(m[].dh, lf), r32, h32, Int32(wide),
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )


def one_adam(m: MutPointer[Net, MutUntrackedOrigin], mut g: FB, mut w: FB, mut mm: FB, mut v: FB, n: Int, rate: Float32, c1: Float32, c2: Float32) raises:
    var l = row_major(n)
    comptime adam = adam_kernel[type_of(l)]
    m[].ctx.enqueue_function[adam](
        TileTensor(g, l).as_imm(), TileTensor(w, l), TileTensor(mm, l), TileTensor(v, l),
        Int32(n), rate, c1, c2,
        grid_dim=ceildiv(n, GBLOCK), block_dim=GBLOCK,
    )


# A batch from m[].starts: forward, the loss (into m[].loss, a number a row
# and ray), and where `learn`, the gradients of all weights; with a rate
# above nought, a step of Adam.
def batch_step(m: MutPointer[Net, MutUntrackedOrigin], data: UB, aux: FB, learn: Bool, rate: Float32, latent: Float32) raises:
    var hid = m[].hid
    var b = m[].batch
    var rows = m[].rows
    var h32 = Int32(hid)
    var r32 = Int32(rows)
    var b32 = Int32(b)
    var lf = row_major(rows * hid)
    var l2 = row_major(rows * 2 * hid)
    var lr = row_major(7 * hid + 2 * D)
    var ls = row_major(b * hid)
    var ls2 = row_major(b * 2 * hid)
    comptime feat = feat_kernel[type_of(lf)]
    comptime act = act_kernel[type_of(lf)]
    comptime cat = cat_kernel[type_of(lf)]
    comptime gate = gate_kernel[type_of(lf)]
    comptime hk = h_kernel[type_of(lf)]
    comptime add = add_kernel[type_of(lf)]
    comptime sumk = sum_kernel[type_of(lf)]
    comptime back1 = back1_kernel[type_of(lf)]
    comptime back2 = back2_kernel[type_of(lf)]
    comptime back3 = back3_kernel[type_of(lf)]
    comptime duk = du_kernel[type_of(lf)]
    m[].ctx.enqueue_copy(dst_buf=m[].bstarts, src_ptr=m[].starts.unsafe_ptr())
    m[].ctx.synchronize()
    m[].loss.enqueue_fill(0.0)
    m[].ctx.enqueue_function[feat](
        TileTensor(data, row_major(1)).as_imm(), TileTensor(aux, row_major(1)).as_imm(),
        TileTensor(m[].bstarts, row_major(b)).as_imm(),
        TileTensor(m[].x, row_major(rows * NIN)), b32, r32,
        grid_dim=ceildiv(rows * NIN, GBLOCK), block_dim=GBLOCK,
    )
    var mx = TileTensor(m[].x, row_major(rows, NIN))
    var mu = TileTensor(m[].u, row_major(rows, hid))
    var mw1 = TileTensor(m[].w1, row_major(hid, NIN))
    var mwg = TileTensor(m[].wg, row_major(2 * hid, 2 * hid))
    var mwx = TileTensor(m[].wx, row_major(hid, hid))
    var mwh = TileTensor(m[].wh, row_major(hid, hid))
    blas_matmul(m[].ctx, mu, mx, mw1, c_row_major=True, transpose_b=True)
    m[].ctx.enqueue_function[act](
        TileTensor(m[].wr, lr).as_imm(), TileTensor(m[].u, lf), Int32(0), h32, Int32(rows * hid), Int32(0),
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    blas_matmul(m[].ctx, TileTensor(m[].un, row_major(rows, hid)), mu, mwx, c_row_major=True, transpose_b=True)
    var mcat = TileTensor(m[].cat, row_major(b, 2 * hid))
    var mzrpre = TileTensor(m[].zrpre, row_major(b, 2 * hid))
    var mrh = TileTensor(m[].rh, row_major(b, hid))
    var mnh = TileTensor(m[].nh, row_major(b, hid))
    for t in range(T + A):
        var t32 = Int32(t)
        m[].ctx.enqueue_function[cat](
            TileTensor(m[].u, lf).as_imm(), TileTensor(m[].hall, lf).as_imm(),
            TileTensor(m[].cat, ls2), TileTensor(m[].catall, l2), t32, b32, h32,
            grid_dim=ceildiv(b * 2 * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(m[].ctx, mzrpre, mcat, mwg, c_row_major=True, transpose_b=True)
        m[].ctx.enqueue_function[gate](
            TileTensor(m[].zrpre, ls2).as_imm(), TileTensor(m[].wr, lr).as_imm(), TileTensor(m[].hall, lf).as_imm(),
            TileTensor(m[].zr, l2), TileTensor(m[].rh, ls), TileTensor(m[].rhall, lf), t32, b32, h32,
            grid_dim=ceildiv(b * 2 * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(m[].ctx, mnh, mrh, mwh, c_row_major=True, transpose_b=True)
        m[].ctx.enqueue_function[hk](
            TileTensor(m[].un, lf).as_imm(), TileTensor(m[].nh, ls).as_imm(), TileTensor(m[].wr, lr).as_imm(),
            TileTensor(m[].zr, l2).as_imm(), TileTensor(m[].hall, lf), TileTensor(m[].nall, lf), t32, b32, h32,
            grid_dim=ceildiv(b * hid, GBLOCK), block_dim=GBLOCK,
        )
    # The heads: now (its dhh is all of dh so far), then ahead.
    head(m, data, aux, m[].hall, 0, 1.0, 0, learn)
    if learn:
        m[].dh.enqueue_fill(0.0)
        m[].ctx.enqueue_function[add](
            TileTensor(m[].dhh, lf).as_imm(), TileTensor(m[].dh, lf), r32, h32, h32,
            grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
        )
    ahead(m, data, aux, m[].wp, m[].gp, 5 * hid + 2 * D, 5, latent, learn)
    ahead(m, data, aux, m[].wq, m[].gq, 6 * hid + 2 * D, 10, latent, learn)
    if not learn:
        return
    # Back through the steps.
    m[].carry.enqueue_fill(0.0)
    var mdn = TileTensor(m[].dn, row_major(b, hid))
    var mdrh = TileTensor(m[].drh, row_major(b, hid))
    var mdzr = TileTensor(m[].dzr, row_major(b, 2 * hid))
    var mdcat = TileTensor(m[].dcat, row_major(b, 2 * hid))
    for back in range(T):
        var t32 = Int32(T - 1 - back)
        m[].ctx.enqueue_function[back1](
            TileTensor(m[].dh, lf).as_imm(), TileTensor(m[].carry, ls).as_imm(), TileTensor(m[].zr, l2).as_imm(),
            TileTensor(m[].nall, lf).as_imm(), TileTensor(m[].dhb, ls), TileTensor(m[].dn, ls),
            TileTensor(m[].dnall, lf), TileTensor(m[].dnt, lf), t32, b32, r32, h32,
            grid_dim=ceildiv(b * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(m[].ctx, mdrh, mdn, mwh, c_row_major=True)
        m[].ctx.enqueue_function[back2](
            TileTensor(m[].dhb, ls).as_imm(), TileTensor(m[].drh, ls).as_imm(), TileTensor(m[].zr, l2).as_imm(),
            TileTensor(m[].nall, lf).as_imm(), TileTensor(m[].hall, lf).as_imm(), TileTensor(m[].dzr, ls2),
            TileTensor(m[].dzrall, l2), TileTensor(m[].dzrt, l2), t32, b32, r32, h32,
            grid_dim=ceildiv(b * 2 * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(m[].ctx, mdcat, mdzr, mwg, c_row_major=True)
        m[].ctx.enqueue_function[back3](
            TileTensor(m[].dhb, ls).as_imm(), TileTensor(m[].drh, ls).as_imm(), TileTensor(m[].dcat, ls2).as_imm(),
            TileTensor(m[].zr, l2).as_imm(), TileTensor(m[].carry, ls), TileTensor(m[].du, lf), t32, b32, h32,
            grid_dim=ceildiv(b * hid, GBLOCK), block_dim=GBLOCK,
        )
    blas_matmul(m[].ctx, TileTensor(m[].du2, row_major(rows, hid)), TileTensor(m[].dnall, row_major(rows, hid)), mwx, c_row_major=True)
    m[].ctx.enqueue_function[duk](
        TileTensor(m[].du2, lf).as_imm(), TileTensor(m[].u, lf).as_imm(), TileTensor(m[].du, lf), TileTensor(m[].dut, lf),
        r32, h32,
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    var mdnt = TileTensor(m[].dnt, row_major(hid, rows))
    blas_matmul(m[].ctx, TileTensor(m[].g1, row_major(hid, NIN)), TileTensor(m[].dut, row_major(hid, rows)), mx, c_row_major=True)
    blas_matmul(m[].ctx, TileTensor(m[].gx, row_major(hid, hid)), mdnt, mu, c_row_major=True)
    blas_matmul(m[].ctx, TileTensor(m[].gh, row_major(hid, hid)), mdnt, TileTensor(m[].rhall, row_major(rows, hid)), c_row_major=True)
    blas_matmul(
        m[].ctx, TileTensor(m[].gg, row_major(2 * hid, 2 * hid)), TileTensor(m[].dzrt, row_major(2 * hid, rows)),
        TileTensor(m[].catall, row_major(rows, 2 * hid)), c_row_major=True,
    )
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].dut, lf).as_imm(), TileTensor(m[].gr, lr), Int32(0), h32, r32, Int32(0),
        grid_dim=ceildiv(hid, GBLOCK), block_dim=GBLOCK,
    )
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].dzrt, l2).as_imm(), TileTensor(m[].gr, lr), h32, Int32(2 * hid), r32, Int32(0),
        grid_dim=ceildiv(2 * hid, GBLOCK), block_dim=GBLOCK,
    )
    m[].ctx.enqueue_function[sumk](
        TileTensor(m[].dnt, lf).as_imm(), TileTensor(m[].gr, lr), Int32(3 * hid), h32, r32, Int32(0),
        grid_dim=ceildiv(hid, GBLOCK), block_dim=GBLOCK,
    )
    if rate > 0.0:
        m[].steps += 1
        var c1 = Float32(1.0 - 0.9 ** m[].steps)
        var c2 = Float32(1.0 - 0.999 ** m[].steps)
        one_adam(m, m[].g1, m[].w1, m[].m1, m[].v1, hid * NIN, rate, c1, c2)
        one_adam(m, m[].gg, m[].wg, m[].mg, m[].vg, 4 * hid * hid, rate, c1, c2)
        one_adam(m, m[].gx, m[].wx, m[].mx, m[].vx, hid * hid, rate, c1, c2)
        one_adam(m, m[].gh, m[].wh, m[].mh, m[].vh, hid * hid, rate, c1, c2)
        one_adam(m, m[].ga, m[].wa, m[].ma, m[].va, hid * hid, rate, c1, c2)
        one_adam(m, m[].go, m[].wo, m[].mo, m[].vo, 2 * D * hid, rate, c1, c2)
        one_adam(m, m[].gp, m[].wp, m[].mp, m[].vp, hid * (hid + 3), rate, c1, c2)
        one_adam(m, m[].gq, m[].wq, m[].mq, m[].vq, hid * (hid + 3), rate, c1, c2)
        one_adam(m, m[].gr, m[].wr, m[].mr, m[].vr, 7 * hid + 2 * D, rate, c1, c2)


# The batch's loss, summed here.
def loss_of(m: MutPointer[Net, MutUntrackedOrigin]) raises -> Float64:
    m[].ctx.enqueue_copy(dst_ptr=m[].host.unsafe_ptr(), src_buf=m[].loss)
    m[].ctx.synchronize()
    var s = 0.0
    for i in range(m[].rows * D):
        s += Float64(m[].host[i])
    return s


def net_at(handle: Int64) -> MutPointer[Net, MutUntrackedOrigin]:
    return MutPointer[Net, MutUntrackedOrigin](unsafe_from_address=Int(handle))


def data_at(handle: Int64) -> MutPointer[Data, MutUntrackedOrigin]:
    return MutPointer[Data, MutUntrackedOrigin](unsafe_from_address=Int(handle))


@export("ent_belief_belief_open")
def belief_open(hidden: Int32, batch: Int32, seed: Int64) abi("C") -> Int64:
    comptime if not has_accelerator():
        return 0
    else:
        try:
            var memory = alloc(Layout[Net](count=1))
            var net = memory^.unsafe_leak()
            net.unsafe_write(Net(Int(hidden), Int(batch), UInt64(Int(seed))))
            return Int64(Int(net))
        except e:
            print("belief: none on the GPU:", String(e))
            return 0


def f32_at(p: ImmPointer[UInt8, _], at: Int) -> Float32:
    return p.unsafe_offset(at).unsafe_bitcast[Float32]()[unsafe_offset=0]


def u16_at(p: ImmPointer[UInt8, _], at: Int) -> Int:
    return Int(p[unsafe_offset=at]) + 256 * Int(p[unsafe_offset=at + 1])


def i32_at(p: ImmPointer[UInt8, _], at: Int) -> Int:
    return u16_at(p, at) + 65536 * u16_at(p, at + 2)


def wrapped(a: Float64) -> Float64:
    return atan2(sin(a), cos(a))


def mm(far: Float64) -> UInt16:
    var v = Int(far * 1000.0 + 0.5)
    if v > 65534:
        v = 65534
    return UInt16(v)


# A parking.bin (record.ent) made into the records the network is given
# and added to a set (`set` 0: a new one). The set; 0 where the bytes
# are no such file's, or the set is on the GPU already.
@export("ent_belief_belief_add")
def belief_add(handle: Int64, set: Int64, count: Int32, p: ImmPointer[UInt8, _]) abi("C") -> Int64:
    var net = net_at(handle)
    var size = Int(count)
    if size < 64 or Int(p[unsafe_offset=0]) != 80 or Int(p[unsafe_offset=3]) != 74:
        print("belief: not a parking.bin")
        return 0
    var rec = i32_at(p, 8)
    if i32_at(p, 12) != RAYS or i32_at(p, 16) != D:
        print("belief: the file's rays are not this network's")
        return 0
    var more = (size - 64) // rec
    var at_rays = 216
    var at_truth = at_rays + (3 * RAYS + 3) // 4 * 4
    var at_grid = at_truth + 5 * D
    try:
        var made = set
        if made == 0:
            var memory = alloc(Layout[Data](count=1))
            var fresh = memory^.unsafe_leak()
            fresh.unsafe_write(Data(net[].ctx))
            made = Int64(Int(fresh))
        var data = data_at(made)
        if data[].sent:
            print("belief: the set is on the GPU already")
            return 0
        var n0 = data[].n
        var n = n0 + more
        data[].host.resize(n * STRIDE, UInt16(NONE))
        data[].hostaux.resize(n * AUX, Float32(0.0))
        data[].episode.resize(n, Int32(0))
        var mid = List[Float64](length=more * 3, fill=0.0)
        var bel = List[Float64](length=more * 3, fill=0.0)
        var middle: List[Float64] = [
            (2.875 + 0.841 - 0.978) / 2.0, (2.875 + 0.868 - 0.977) / 2.0, (1.873 + 0.424 - 0.398) / 2.0,
        ]
        var long: List[Float64] = [4.694, 4.720, 2.695]
        var wide: List[Float64] = [1.849, 1.850, 1.663]
        var rear: List[Float64] = [0.978, 0.977, 0.398]
        # Where a camera is (along the body, across it), where it looks
        # and how wide, degrees.
        var cams: List[Float64] = [
            0.6, 0.0, 0.0, 120.0, 0.47, -0.92, -70.0, 90.0, 0.47, 0.92, 70.0, 90.0, 0.72, -1.0, -150.0, 75.0,
            0.72, 1.0, 150.0, 75.0, 0.0, 0.0, 180.0, 140.0, 1.0, 0.0, 0.0, 120.0,
        ]
        # The cosines and sines of the 360 rays.
        var ct = List[Float64](length=D, fill=0.0)
        var st = List[Float64](length=D, fill=0.0)
        for a in range(D):
            ct[a] = cos(Float64(a) * 0.017453292519943295)
            st[a] = sin(Float64(a) * 0.017453292519943295)
        # What is known at each record, metres (-1: nothing).
        var known = List[Float32](length=more * D, fill=-1.0)
        var near = List[Float32](length=D, fill=-1.0)
        for i in range(more):
            var b = 64 + i * rec
            var o = (n0 + i) * STRIDE
            var oa = (n0 + i) * AUX
            var start = (Int(p[unsafe_offset=b]) & 1) != 0
            if start or i == 0:
                data[].episodes += 1
            data[].episode[n0 + i] = Int32(data[].episodes)
            var kind = Int(p[unsafe_offset=b + 1])
            for k in range(RAYS):
                var sight = Int(p[unsafe_offset=b + at_rays + 2 * RAYS + k])
                var r = u16_at(p, b + at_rays + 2 * k)
                if r > 3000:
                    r = 3000
                if sight > 15:
                    sight = 15
                data[].host[o + O_R + k] = UInt16(r + sight * 4096)
            for k in range(D):
                data[].host[o + O_G + k] = UInt16(u16_at(p, b + at_grid + 2 * k))
                data[].host[o + O_T + k] = UInt16(u16_at(p, b + at_truth + 2 * k))
                near[k] = -1.0
            # The cameras' points of now along the 360 (sense.ent has where
            # each ray begins and looks; check/data.py the same).
            var col = 12
            for cam in range(7):
                var across = cams[4 * cam + 3]
                var count_rays = Int(across / 2.0) + 1
                for k in range(count_rays):
                    var ang = (cams[4 * cam + 2] - across / 2.0 + 2.0 * Float64(k)) * 0.017453292519943295
                    for half in range(2):
                        var c = col + 2 * k + half
                        if Int(p[unsafe_offset=b + at_rays + 2 * RAYS + c]) < 6:
                            continue
                        var r = Float64(Float32(u16_at(p, b + at_rays + 2 * c)) * 0.005)
                        var x = cams[4 * cam] * long[kind] - rear[kind] + r * cos(ang) - middle[kind]
                        var y = cams[4 * cam + 1] * wide[kind] / 2.0 + r * sin(ang)
                        var deg = atan2(y, x) * 57.29577951308232 + 0.5
                        deg = deg - 360.0 * floor(deg / 360.0)
                        var slot = Int(deg) % D
                        var far = Float32(sqrt(x * x + y * y))
                        if near[slot] < 0.0 or far < near[slot]:
                            near[slot] = far
                col += 2 * count_rays
            for k in range(D):
                var g: Float32 = -1.0
                var gw = Int(data[].host[o + O_G + k])
                if gw != NONE:
                    g = Float32(gw) * 0.005
                if near[k] >= 0.0:
                    var cw = mm(Float64(near[k]))
                    data[].host[o + O_C + k] = cw
                    var c = Float32(Int(cw)) * 0.001
                    if g < 0.0 or c < g:
                        g = c
                known[i * D + k] = g
            var bx = Float64(f32_at(p, b + 24))
            var by = Float64(f32_at(p, b + 28))
            var bh = Float64(f32_at(p, b + 32))
            bel[3 * i] = bx
            bel[3 * i + 1] = by
            bel[3 * i + 2] = bh
            mid[3 * i] = bx + middle[kind] * cos(bh)
            mid[3 * i + 1] = by + middle[kind] * sin(bh)
            mid[3 * i + 2] = bh
            if not start and i > 0:
                var hp = bel[3 * i - 1]
                var dx = bx - bel[3 * i - 3]
                var dy = by - bel[3 * i - 2]
                data[].hostaux[oa] = Float32((dx * cos(hp) + dy * sin(hp)) * 2.0)
                data[].hostaux[oa + 1] = Float32((dy * cos(hp) - dx * sin(hp)) * 2.0)
                data[].hostaux[oa + 2] = Float32(wrapped(bh - hp) * 5.0)
            data[].hostaux[oa + 3] = f32_at(p, b + 56)
            data[].hostaux[oa + 4] = f32_at(p, b + 60)
            data[].hostaux[oa + 5] = Float32(kind)
        var best = List[Float32](length=D, fill=-1.0)
        for i in range(more):
            for which in range(2):
                var k = 5 if which == 0 else 10
                var j = i + k
                if j >= more or data[].episode[n0 + j] != data[].episode[n0 + i]:
                    continue
                # How the car moves from i to j, in its frame at i.
                var ah = bel[3 * i + 2]
                var dx = bel[3 * j] - bel[3 * i]
                var dy = bel[3 * j + 1] - bel[3 * i + 1]
                var ov = (n0 + i) * AUX + (6 if which == 0 else 9)
                data[].hostaux[ov] = Float32((dx * cos(ah) + dy * sin(ah)) * 0.5)
                data[].hostaux[ov + 1] = Float32((dy * cos(ah) - dx * sin(ah)) * 0.5)
                data[].hostaux[ov + 2] = Float32(wrapped(bel[3 * j + 2] - ah) * 2.0)
                # What is known at i as seen from j, were nothing to move.
                for a in range(D):
                    best[a] = -1.0
                var ch = cos(mid[3 * i + 2])
                var sh = sin(mid[3 * i + 2])
                for a in range(D):
                    var r = Float64(known[i * D + a])
                    if r < 0.0:
                        continue
                    var qx = mid[3 * i] + r * (ch * ct[a] - sh * st[a]) - mid[3 * j]
                    var qy = mid[3 * i + 1] + r * (sh * ct[a] + ch * st[a]) - mid[3 * j + 1]
                    var deg = (atan2(qy, qx) - mid[3 * j + 2]) * 57.29577951308232 + 0.5
                    deg = deg - 360.0 * floor(deg / 360.0)
                    var slot = Int(deg) % D
                    var far = Float32(sqrt(qx * qx + qy * qy))
                    if best[slot] < 0.0 or far < best[slot]:
                        best[slot] = far
                var ob = (O_B5 if which == 0 else O_B10) + (n0 + j) * STRIDE
                for a in range(D):
                    if best[a] >= 0.0:
                        data[].host[ob + a] = mm(Float64(best[a]))
        for i in range(n0, n - T - A):
            if data[].episode[i] == data[].episode[i + T + A]:
                data[].windows.append(Int32(i))
        data[].n = n
        return made
    except e:
        print("belief: the records were not taken:", String(e))
        return 0


# The set to the device, where it is not there yet.
def send(net: MutPointer[Net, MutUntrackedOrigin], data: MutPointer[Data, MutUntrackedOrigin]) raises:
    if data[].sent or data[].n == 0:
        return
    data[].buf = net[].ctx.enqueue_create_buffer[.uint16](data[].n * STRIDE)
    data[].aux = net[].ctx.enqueue_create_buffer[.float32](data[].n * AUX)
    net[].ctx.enqueue_copy(dst_buf=data[].buf, src_ptr=data[].host.unsafe_ptr())
    net[].ctx.enqueue_copy(dst_buf=data[].aux, src_ptr=data[].hostaux.unsafe_ptr())
    net[].ctx.synchronize()
    data[].sent = True
    data[].host = List[UInt16]()
    data[].hostaux = List[Float32]()


# 0: how many records a set has; 1: how many windows; 2: how many episodes.
@export("ent_belief_belief_count")
def belief_count(handle: Int64, what: Int32) abi("C") -> Int32:
    var data = data_at(handle)
    if what == 0:
        return Int32(data[].n)
    if what == 2:
        return Int32(data[].episodes)
    return Int32(len(data[].windows))


# `steps` batches of windows drawn anywhere in the set, a step of Adam
# each. The mean loss of the last of every eight (without the pull in
# the latent); -1 where it failed.
@export("ent_belief_belief_train")
def belief_train(handle: Int64, set: Int64, steps: Int32, rate: Float32, latent: Float32) abi("C") -> Float64:
    var net = net_at(handle)
    var data = data_at(set)
    var count = len(data[].windows)
    if count < 1:
        return -1.0
    try:
        send(net, data)
        var total = 0.0
        var counted = 0
        for s in range(Int(steps)):
            for b in range(net[].batch):
                var r = mix(net[].seed ^ mix(UInt64(net[].drawn) * 0x100000 + UInt64(b)))
                net[].starts[b] = data[].windows[Int(r % UInt64(count))]
            net[].drawn += 1
            batch_step(net, data[].buf, data[].aux, True, rate, latent)
            if s % 8 == 7 or s == Int(steps) - 1:
                total += loss_of(net)
                counted += 1
        return total / Float64(counted)
    except e:
        print("belief: a batch failed:", String(e))
        return -1.0


def spread(net: MutPointer[Net, MutUntrackedOrigin], windows: List[Int32]):
    var count = len(windows)
    var stride = max(count // net[].batch, 1)
    for b in range(net[].batch):
        net[].starts[b] = windows[(b * stride) % count]


# The loss of the same batch each time: windows spread evenly over the
# set. Nothing is learned.
@export("ent_belief_belief_held")
def belief_held(handle: Int64, set: Int64) abi("C") -> Float64:
    var net = net_at(handle)
    var data = data_at(set)
    if len(data[].windows) < 1:
        return -1.0
    try:
        send(net, data)
        spread(net, data[].windows)
        batch_step(net, data[].buf, data[].aux, False, 0.0, 0.0)
        return loss_of(net)
    except e:
        print("belief: a batch failed:", String(e))
        return -1.0


# One weight's gradient against the loss's difference when it is moved.
def probe(net: MutPointer[Net, MutUntrackedOrigin], data: UB, aux: FB, mut w: FB, mut g: FB, n: Int, which: Int, before: Float64) raises -> Float64:
    var worst = before
    var host = List[Float32](length=n, fill=0.0)
    var grad = List[Float32](length=n, fill=0.0)
    for trial in range(3):
        batch_step(net, data, aux, True, 0.0, 0.0)
        net[].ctx.enqueue_copy(dst_ptr=grad.unsafe_ptr(), src_buf=g)
        net[].ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=w)
        net[].ctx.synchronize()
        # (A weight with a gradient to speak of: the largest of 64 drawn.)
        var i = 0
        var most: Float32 = -1.0
        for c in range(64):
            var at = Int(mix(UInt64(which * 1000 + trial * 100 + c) + 77) % UInt64(n))
            var mag = grad[at] if grad[at] >= 0.0 else -grad[at]
            if mag > most:
                most = mag
                i = at
        var old = host[i]
        # (The head's last weights and the biases move the ranges
        # themselves, over the loss's kinks at a centimetre: a small step.)
        var eps: Float32 = 0.002
        if which == 6 or which == 9:
            eps = 0.0001
        host[i] = old + eps
        net[].ctx.enqueue_copy(dst_buf=w, src_ptr=host.unsafe_ptr())
        net[].ctx.synchronize()
        batch_step(net, data, aux, False, 0.0, 0.0)
        var up = loss_of(net)
        host[i] = old - eps
        net[].ctx.enqueue_copy(dst_buf=w, src_ptr=host.unsafe_ptr())
        net[].ctx.synchronize()
        batch_step(net, data, aux, False, 0.0, 0.0)
        var down = loss_of(net)
        host[i] = old
        net[].ctx.enqueue_copy(dst_buf=w, src_ptr=host.unsafe_ptr())
        net[].ctx.synchronize()
        var num = (up - down) / Float64(2.0 * eps)
        var ana = Float64(grad[i])
        var off = abs(num - ana) / max(max(abs(num), abs(ana)), 1.0e-9)
        print("  weights", which, "at", i, ": by differences", num, ", by the kernels", ana)
        if off > worst:
            worst = off
    held(host)
    held(grad)
    return worst


# The gradients of a batch against differences of its loss, three weights
# of each kind (without the pull in the latent, whose target is held
# still): how far off at the worst, relative.
@export("ent_belief_belief_check")
def belief_check(handle: Int64, set: Int64) abi("C") -> Float64:
    var net = net_at(handle)
    var data = data_at(set)
    var hid = net[].hid
    if len(data[].windows) < 1:
        return -1.0
    try:
        send(net, data)
        spread(net, data[].windows)
        var worst = 0.0
        worst = probe(net, data[].buf, data[].aux, net[].w1, net[].g1, hid * NIN, 1, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wg, net[].gg, 4 * hid * hid, 2, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wx, net[].gx, hid * hid, 3, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wh, net[].gh, hid * hid, 4, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wa, net[].ga, hid * hid, 5, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wo, net[].go, 2 * D * hid, 6, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wp, net[].gp, hid * (hid + 3), 7, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wq, net[].gq, hid * (hid + 3), 8, worst)
        worst = probe(net, data[].buf, data[].aux, net[].wr, net[].gr, 7 * hid + 2 * D, 9, worst)
        return worst
    except e:
        print("belief: a batch failed:", String(e))
        return -1.0


def put_f32(kv: MutPointer[UInt8, _], at: Int, buf: FB, n: Int, ctx: DeviceContext) raises:
    var host = List[Float32](length=n, fill=0.0)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=buf)
    ctx.synchronize()
    var out = kv.unsafe_offset(at).unsafe_bitcast[Float32]()
    for i in range(n):
        out[unsafe_offset=i] = host[i]
    held(host)


# The weights as a file's bytes: "PRKB", the hidden units, the inputs,
# the rays (i32 each, then to 16 bytes), then the matrices in f32, a row
# an output unit, and the biases (see the top). How many bytes; 0 where
# `into` has not the room.
@export("ent_belief_belief_keep")
def belief_keep(handle: Int64, kn: MutPointer[Int32, _], kcap: Int32, kv: MutPointer[UInt8, _]) abi("C") -> Int32:
    var net = net_at(handle)
    var hid = net[].hid
    var sizes: List[Int] = [
        hid * NIN, 4 * hid * hid, hid * hid, hid * hid, hid * hid, 2 * D * hid,
        hid * (hid + 3), hid * (hid + 3), 7 * hid + 2 * D,
    ]
    var need = 16
    for s in sizes:
        need += 4 * s
    if Int(kcap) < need:
        return 0
    kv[unsafe_offset=0] = 80
    kv[unsafe_offset=1] = 82
    kv[unsafe_offset=2] = 75
    kv[unsafe_offset=3] = 66
    var hd = kv.unsafe_offset(4).unsafe_bitcast[Int32]()
    hd[unsafe_offset=0] = Int32(hid)
    hd[unsafe_offset=1] = Int32(NIN)
    hd[unsafe_offset=2] = Int32(D)
    try:
        var at = 16
        put_f32(kv, at, net[].w1, sizes[0], net[].ctx)
        at += 4 * sizes[0]
        put_f32(kv, at, net[].wg, sizes[1], net[].ctx)
        at += 4 * sizes[1]
        put_f32(kv, at, net[].wx, sizes[2], net[].ctx)
        at += 4 * sizes[2]
        put_f32(kv, at, net[].wh, sizes[3], net[].ctx)
        at += 4 * sizes[3]
        put_f32(kv, at, net[].wa, sizes[4], net[].ctx)
        at += 4 * sizes[4]
        put_f32(kv, at, net[].wo, sizes[5], net[].ctx)
        at += 4 * sizes[5]
        put_f32(kv, at, net[].wp, sizes[6], net[].ctx)
        at += 4 * sizes[6]
        put_f32(kv, at, net[].wq, sizes[7], net[].ctx)
        at += 4 * sizes[7]
        put_f32(kv, at, net[].wr, sizes[8], net[].ctx)
    except e:
        print("belief: the weights did not come back:", String(e))
        return 0
    kn[] = Int32(need)
    return Int32(need)
