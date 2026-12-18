# The device predictor (predictor.ent): the world model's gated residual
# predictor and its losses (prediction, SVReg, slowness), their gradients
# by hand, Adam for the predictor's own weights. Everything within in
# Float64, one thread, in a fixed order: the same model, draw and batch
# give the same numbers. Built by build.sh (predictor.build).
from std.math import ceildiv, sqrt, tanh, log, cos, exp
from std.bit import count_trailing_zeros
from std.memory import Layout
from std.sys import has_accelerator
from std.pathlib import Path

from layout import ImmTileTensor, MutTileTensor, TensorLayout, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from linalg.matmul.vendor.blas import matmul as blas_matmul

comptime GELU_K = 0.7978845608028654  # sqrt(2 / pi)
comptime GELU_A = 0.044715
comptime TAU = 6.283185307179586
comptime ACTIONS = 4


# splitmix64: the n-th number of a key, depending on nothing else.
def mix(x: UInt64) -> UInt64:
    var z = x + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def unit(key: UInt64, n: UInt64) -> Float64:
    # In (0, 1): never nought, for the logarithm.
    var bits = mix(key ^ mix(n)) >> 11
    return (Float64(bits) + 0.5) * (1.0 / 9007199254740992.0)


def normal(key: UInt64, n: UInt64) -> Float64:
    var a = unit(key, 2 * n)
    var b = unit(key, 2 * n + 1)
    return sqrt(-2.0 * log(a)) * cos(TAU * b)


def gelu(x: Float64) -> Float64:
    return 0.5 * x * (1.0 + tanh(GELU_K * (x + GELU_A * x * x * x)))


def gelu_slope(x: Float64) -> Float64:
    var t = tanh(GELU_K * (x + GELU_A * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_K * (
        1.0 + 3.0 * GELU_A * x * x
    )


# The distance head (predictor_distance): a perceptron of two hidden
# layers (ReLU) from a whitened latent to an embedding, the distance
# between two embeddings to be the steps between the two frames. Learned
# from windows of one continuous sequence, every pair of a window's
# frames within `reach` of each other, by a low expectile: of the many
# times the walk took between two places, towards the least.
struct Head(Movable):
    var d: Int
    var h: Int
    var e: Int
    var ready: Bool
    var reach: Int
    var tau: Float64
    var place: Int  # above 0: the head is of the latent's first so many dimensions alone
    var mean: List[Float64]
    # d x d: row k the k-th principal direction over its deviation.
    var white: List[Float64]
    # The weights: W1 (h x d), b1, W2 (h x h), b2, W3 (e x h), b3.
    var o_w1: Int
    var o_b1: Int
    var o_w2: Int
    var o_b2: Int
    var o_w3: Int
    var o_b3: Int
    var size: Int
    var w: List[Float64]
    var grad: List[Float64]
    var m: List[Float64]
    var v: List[Float64]
    var steps: Int
    # Scratch, a batch's: a row a frame.
    var rows: Int
    var x: List[Float64]
    var a1: List[Float64]
    var a2: List[Float64]
    var o: List[Float64]
    var go: List[Float64]
    var g2: List[Float64]
    var g1: List[Float64]

    def __init__(out self):
        self.d = 0
        self.h = 0
        self.e = 0
        self.ready = False
        self.reach = 24
        self.tau = 0.03
        self.place = 0
        self.mean = List[Float64]()
        self.white = List[Float64]()
        self.o_w1 = 0
        self.o_b1 = 0
        self.o_w2 = 0
        self.o_b2 = 0
        self.o_w3 = 0
        self.o_b3 = 0
        self.size = 0
        self.w = List[Float64]()
        self.grad = List[Float64]()
        self.m = List[Float64]()
        self.v = List[Float64]()
        self.steps = 0
        self.rows = 0
        self.x = List[Float64]()
        self.a1 = List[Float64]()
        self.a2 = List[Float64]()
        self.o = List[Float64]()
        self.go = List[Float64]()
        self.g2 = List[Float64]()
        self.g1 = List[Float64]()

    # New weights, and the whitening of the n latents in z: their
    # principal directions (Jacobi's rotations of the covariance), each
    # over its deviation, none taken for less than a hundredth of the
    # largest.
    def make(mut self, d: Int, h: Int, e: Int, seed: UInt64, z: List[Float64], n: Int):
        self.d = d
        self.h = h
        self.e = e
        self.o_w1 = 0
        self.o_b1 = self.o_w1 + h * d
        self.o_w2 = self.o_b1 + h
        self.o_b2 = self.o_w2 + h * h
        self.o_w3 = self.o_b2 + h
        self.o_b3 = self.o_w3 + e * h
        self.size = self.o_b3 + e
        self.w = List[Float64](length=self.size, fill=0.0)
        self.grad = List[Float64](length=self.size, fill=0.0)
        self.m = List[Float64](length=self.size, fill=0.0)
        self.v = List[Float64](length=self.size, fill=0.0)
        self.steps = 0
        self.rows = 0
        var key = mix(seed ^ 0xD157)
        var s1 = sqrt(2.0 / Float64(d))
        for i in range(h * d):
            self.w[self.o_w1 + i] = s1 * normal(key, UInt64(i))
        var s2 = sqrt(2.0 / Float64(h))
        for i in range(h * h):
            self.w[self.o_w2 + i] = s2 * normal(key, UInt64(1000000000 + i))
        for i in range(e * h):
            self.w[self.o_w3 + i] = s2 * normal(key, UInt64(2000000000 + i))

        self.mean = List[Float64](length=d, fill=0.0)
        for i in range(n):
            for j in range(d):
                self.mean[j] += z[i * d + j]
        for j in range(d):
            self.mean[j] /= Float64(n)
        var c = List[Float64](length=d * d, fill=0.0)
        var row = List[Float64](length=d, fill=0.0)
        for i in range(n):
            for j in range(d):
                row[j] = z[i * d + j] - self.mean[j]
            # (the other dimensions as if they never changed)
            for j in range(self.place if self.place > 0 else d, d):
                row[j] = 0.0
            for j in range(d):
                for k in range(j, d):
                    c[j * d + k] += row[j] * row[k]
        for j in range(d):
            for k in range(j, d):
                c[j * d + k] /= Float64(n)
                c[k * d + j] = c[j * d + k]
        var vec = List[Float64](length=d * d, fill=0.0)
        for j in range(d):
            vec[j * d + j] = 1.0
        for _ in range(100):
            var off = 0.0
            for p in range(d):
                for q in range(p + 1, d):
                    off += c[p * d + q] * c[p * d + q]
            if off < 1.0e-24:
                break
            for p in range(d - 1):
                for q in range(p + 1, d):
                    var apq = c[p * d + q]
                    if abs(apq) < 1.0e-300:
                        continue
                    var theta = (c[q * d + q] - c[p * d + p]) / (2.0 * apq)
                    var t = 1.0 / (abs(theta) + sqrt(theta * theta + 1.0))
                    if theta < 0.0:
                        t = -t
                    var cs = 1.0 / sqrt(t * t + 1.0)
                    var sn = t * cs
                    for k in range(d):
                        var kp = c[k * d + p]
                        var kq = c[k * d + q]
                        c[k * d + p] = cs * kp - sn * kq
                        c[k * d + q] = sn * kp + cs * kq
                    for k in range(d):
                        var pk = c[p * d + k]
                        var qk = c[q * d + k]
                        c[p * d + k] = cs * pk - sn * qk
                        c[q * d + k] = sn * pk + cs * qk
                    for k in range(d):
                        var kp = vec[k * d + p]
                        var kq = vec[k * d + q]
                        vec[k * d + p] = cs * kp - sn * kq
                        vec[k * d + q] = sn * kp + cs * kq
        var largest = 0.0
        for k in range(d):
            largest = max(largest, c[k * d + k])
        var floor = 0.01 * sqrt(max(largest, 0.0)) + 1.0e-12
        self.white = List[Float64](length=d * d, fill=0.0)
        for k in range(d):
            var sd = max(sqrt(max(c[k * d + k], 0.0)), floor)
            for j in range(d):
                self.white[k * d + j] = vec[j * d + k] / sd
        if self.place > 0:
            for k in range(d):
                for j in range(self.place, d):
                    self.white[k * d + j] = 0.0
        self.ready = True

    def room(mut self, rows: Int):
        if rows == self.rows:
            return
        self.rows = rows
        self.x = List[Float64](length=rows * self.d, fill=0.0)
        self.a1 = List[Float64](length=rows * self.h, fill=0.0)
        self.a2 = List[Float64](length=rows * self.h, fill=0.0)
        self.o = List[Float64](length=rows * self.e, fill=0.0)
        self.go = List[Float64](length=rows * self.e, fill=0.0)
        self.g2 = List[Float64](length=self.h, fill=0.0)
        self.g1 = List[Float64](length=self.h, fill=0.0)

    # The latent at z[at ..] whitened into out[to ..].
    def whiten(self, z: List[Float64], at: Int, mut out: List[Float64], to: Int):
        var d = self.d
        for k in range(d):
            var s = 0.0
            for j in range(d):
                s += self.white[k * d + j] * (z[at + j] - self.mean[j])
            out[to + k] = s

    # self.x's first `rows` rows through the layers, into self.o.
    def forward(mut self, rows: Int):
        var d = self.d
        var h = self.h
        for r in range(rows):
            for u in range(h):
                var s = self.w[self.o_b1 + u]
                var at = self.o_w1 + u * d
                for j in range(d):
                    s += self.w[at + j] * self.x[r * d + j]
                self.a1[r * h + u] = max(s, 0.0)
            for u in range(h):
                var s = self.w[self.o_b2 + u]
                var at = self.o_w2 + u * h
                for j in range(h):
                    s += self.w[at + j] * self.a1[r * h + j]
                self.a2[r * h + u] = max(s, 0.0)
            for k in range(self.e):
                var s = self.w[self.o_b3 + k]
                var at = self.o_w3 + k * h
                for j in range(h):
                    s += self.w[at + j] * self.a2[r * h + j]
                self.o[r * self.e + k] = s

    # From dL/d(embedding) in self.go, the weights' gradient (from nought).
    def backward(mut self, rows: Int):
        var d = self.d
        var h = self.h
        for i in range(self.size):
            self.grad[i] = 0.0
        for r in range(rows):
            for u in range(h):
                self.g2[u] = 0.0
                self.g1[u] = 0.0
            for k in range(self.e):
                var g = self.go[r * self.e + k]
                if g == 0.0:
                    continue
                self.grad[self.o_b3 + k] += g
                var at = self.o_w3 + k * h
                for u in range(h):
                    self.grad[at + u] += g * self.a2[r * h + u]
                    self.g2[u] += self.w[at + u] * g
            for u in range(h):
                if self.a2[r * h + u] <= 0.0:
                    continue
                var g = self.g2[u]
                self.grad[self.o_b2 + u] += g
                var at = self.o_w2 + u * h
                for j in range(h):
                    self.grad[at + j] += g * self.a1[r * h + j]
                    self.g1[j] += self.w[at + j] * g
            for u in range(h):
                if self.a1[r * h + u] <= 0.0:
                    continue
                var g = self.g1[u]
                self.grad[self.o_b1 + u] += g
                var at = self.o_w1 + u * d
                for j in range(d):
                    self.grad[at + j] += g * self.x[r * d + j]

    # The loss of a batch: windows of `length` frames of xs (whitened, a
    # row a frame) from `starts`; seg counts the episodes begun, so that
    # no pair spans two. With `want` the weights' gradient as well.
    def batch(
        mut self, xs: List[Float64], seg: List[Int], starts: List[Int],
        length: Int, want: Bool,
    ) -> Float64:
        var d = self.d
        var e = self.e
        var rows = len(starts) * length
        self.room(rows)
        for wd in range(len(starts)):
            for j in range(length * d):
                self.x[wd * length * d + j] = xs[starts[wd] * d + j]
        self.forward(rows)
        var pairs = 0
        for wd in range(len(starts)):
            for i in range(length):
                for j in range(i + 1, min(length, i + self.reach + 1)):
                    if seg[starts[wd] + i] == seg[starts[wd] + j]:
                        pairs += 1
        if pairs == 0:
            return 0.0
        if want:
            for i in range(rows * e):
                self.go[i] = 0.0
        var loss = 0.0
        for wd in range(len(starts)):
            var base = wd * length
            for i in range(length):
                for j in range(i + 1, min(length, i + self.reach + 1)):
                    if seg[starts[wd] + i] != seg[starts[wd] + j]:
                        continue
                    var s = 1.0e-8
                    for k in range(e):
                        var x = self.o[(base + i) * e + k] - self.o[(base + j) * e + k]
                        s += x * x
                    var far = sqrt(s)
                    var err = far - Float64(j - i)
                    var weight = 1.0 - self.tau if err > 0.0 else self.tau
                    loss += weight * err * err
                    if want:
                        var gd = 2.0 * weight * err / (Float64(pairs) * far)
                        for k in range(e):
                            var g = gd * (self.o[(base + i) * e + k] - self.o[(base + j) * e + k])
                            self.go[(base + i) * e + k] += g
                            self.go[(base + j) * e + k] -= g
        if want:
            self.backward(rows)
        return loss / Float64(pairs)

    def adam(mut self, rate: Float64):
        self.steps += 1
        var b1 = 0.9
        var b2 = 0.999
        var c1 = 1.0 - b1 ** self.steps
        var c2 = 1.0 - b2 ** self.steps
        for i in range(self.size):
            var gi = self.grad[i]
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi
            self.w[i] -= rate * (self.m[i] / c1) / (sqrt(self.v[i] / c2) + 1.0e-8)

    def whitened(self, z: List[Float64], n: Int) -> List[Float64]:
        var xs = List[Float64](length=n * self.d, fill=0.0)
        for i in range(n):
            self.whiten(z, i * self.d, xs, i * self.d)
        return xs^

    # `steps` batches of `windows` windows at random of one continuous
    # sequence (a latent an action; an action with 8 in it begins an
    # episode). The rate 0.001, halved after six tenths of the steps and
    # a fifth of it for the last 15 in a hundred. The mean loss of the
    # last tenth.
    def learn(
        mut self, z: List[Float64], a: List[Int], steps: Int, windows: Int, seed: UInt64
    ) -> Float64:
        var n = len(a)
        var length = min(48, n // 2)
        var xs = self.whitened(z, n)
        var seg = List[Int](length=n, fill=0)
        for i in range(1, n):
            seg[i] = seg[i - 1] + (1 if (a[i] & 8) != 0 else 0)
        var key = mix(seed ^ 0x57E9)
        var starts = List[Int](length=windows, fill=0)
        var tail = 0.0
        var tail_n = 0
        for st in range(steps):
            var rate = 1.0e-3
            if st * 10 > steps * 6:
                rate *= 0.5
            if st * 100 > steps * 85:
                rate *= 0.4
            for wd in range(windows):
                starts[wd] = Int(unit(key, UInt64(st * windows + wd)) * Float64(n - length))
            var loss = self.batch(xs, seg, starts, length, True)
            self.adam(rate)
            if st * 10 >= steps * 9:
                tail += loss
                tail_n += 1
        return tail / Float64(max(tail_n, 1))

    # The embedding of the latent at z[at ..], into out.
    def embed(mut self, z: List[Float64], at: Int, mut out: List[Float64]):
        self.room(1)
        var d = self.d
        for k in range(d):
            var s = 0.0
            for j in range(d):
                s += self.white[k * d + j] * (z[at + j] - self.mean[j])
            self.x[k] = s
        self.forward(1)
        for k in range(self.e):
            out[k] = self.o[k]

    # The weights' gradient against difference quotients on one batch (two
    # windows, the sequence's first and last), `probes` weights at random
    # of each layer in turn: the most any is apart, relative to the largest.
    def check(mut self, z: List[Float64], a: List[Int], probes: Int, seed: UInt64) -> Float64:
        var n = len(a)
        var length = min(48, n // 2)
        var xs = self.whitened(z, n)
        var seg = List[Int](length=n, fill=0)
        var starts: List[Int] = [0, n - length]
        _ = self.batch(xs, seg, starts, length, True)
        var analytic = self.grad.copy()
        var key = mix(seed ^ 0xC4EC)
        var step = 1.0e-6
        var largest = 0.0
        var apart = 0.0
        for p in range(probes):
            var k: Int
            var which = p % 4
            var r = mix(key ^ UInt64(p))
            if which == 0:
                k = self.o_w1 + Int(r % UInt64(self.h * self.d))
            elif which == 1:
                k = self.o_w2 + Int(r % UInt64(self.h * self.h))
            elif which == 2:
                k = self.o_w3 + Int(r % UInt64(self.e * self.h))
            else:
                k = self.o_b1 + Int(r % UInt64(self.h))
            var keep = self.w[k]
            self.w[k] = keep + step
            var up = self.batch(xs, seg, starts, length, False)
            self.w[k] = keep - step
            var down = self.batch(xs, seg, starts, length, False)
            self.w[k] = keep
            var numeric = (up - down) / (2.0 * step)
            largest = max(largest, abs(analytic[k]))
            apart = max(apart, abs(numeric - analytic[k]))
        if largest == 0.0:
            return 0.0
        return apart / largest


# What the steps ahead (lives_on) keep of a step of his: the ghosts'
# model's two sums for a place and a kind, once for where he then is, the
# way he went there, how many steps on and where the red one is taken to
# be (`slots`: for each of these where its sums begin in `sums`, and the
# red one's place; a sum not made yet 1.0e300), and lists not to make anew
# for every place.
struct Scratch(Movable):
    var slots: List[Int]
    var sums: List[Float64]
    var fs: List[Float64]
    var p: List[Float64]
    var tmp: List[Float64]

    def __init__(out self, slots: Int):
        self.slots = List[Int](length=2 * slots, fill=-1)
        self.sums = List[Float64]()
        self.fs = List[Float64](length=9, fill=0.0)
        self.p = List[Float64](length=4, fill=0.0)
        self.tmp = List[Float64](length=2, fill=0.0)


struct Model(Movable):
    var d: Int  # latent dimensions
    var hid: Int  # the perceptron's hidden units
    var hist: Int  # frames of history
    var slow: Int  # the last so many dimensions are slow
    var emb: Int  # the action's embedding
    var nin: Int  # the perceptron's inputs: hist * d + emb
    var seed: UInt64
    var lam: Float64
    var beta: Float64
    var rate: Float64
    var dirs: Int
    var ceiling: Float64  # SVReg's ceiling on the deviation, 0 none
    var wall: Float64  # the weight of a blocked move's guess (an action + 4)
    var residual: Bool  # zhat = z_t + c * f, else zhat = f
    var stop: Bool  # no gradient through the target z_{t+1}
    # A measure (predictor_mode's stop at 2 or 3, the batches on the GPU
    # alone): what of the prediction's error reaches the encoder. 1: not
    # what comes back through the predictor's weights, its hidden units
    # and its carried state: the latent a guess was made from learns of
    # the guess's error by the residual's straight way alone, and the
    # latent that was guessed by being the target. 2: not that straight
    # way either: a latent learns of the prediction as its target alone.
    var cut: Int
    var head: Head  # the distance head, and whether the planner costs by it
    var learnt: Bool
    var barred: Int  # the first actions the planner leaves out, a bit each
    var per: Bool  # an output layer (W2, b2) for each action, else the first for all
    var avoid: Float64  # what a guess near a place been at costs the planner, 0 nothing
    var seen: List[Float64]  # the latents of the places been at
    var step2: Float64  # the mean squared distance of a step in the latent
    var near2: Float64  # nearer than this (squared) is the same place
    var apart: Float64  # the weight of: frames he moved between at least `margin` apart
    var margin: Float64  # (squared, in the latent)
    var apart_loss: Float64  # that loss of the last batch, before its weight
    var eat: Float64  # the weight of: whether the action eats a pellet, read from the frame's latent
    var eat_loss: Float64  # that loss of the last batch, before its weight
    var eat_said: Float64  # what it said, on average, of the batch's steps that ate
    var eat_none: Float64  # and of those that did not
    var eat_off: Float64  # encoder_gpu_check: its weights' gradient from the one here
    var eat_diff: Float64  # the one here from differences of the term
    var eat_frames: Int  # the frames of that batch whose step ate
    var heads: Int  # the eat term's heads: 1 as it was; 5 with caught, pellets ahead, caught ahead and the nearest pellet (told_of)
    var nearw: Float64  # the weight of the nearest pellet's head in what lies ahead
    var ew: List[Float64]  # their rows at home (a head's four actions, d and a bias each)
    var told_loss: List[Float64]  # a head's loss of the last batch
    var told_hi: List[Float64]  # what it said on average of the frames told a half or more
    var told_lo: List[Float64]  # and of the others
    var lives: Int  # the planner's aim: 0 a goal; 1 what the heads read of the guesses; 2 of the frame alone
    var die: Float64  # what being caught costs it, in pellets
    var toward: Float64  # what the seventh head (nearer the nearest pellet) of the frame counts for a plan's first step
    var spots: List[Float64]  # the map's places, a latent each (predictor_map and his own steps)
    var ways: List[Int]  # where each of the four ways led from a place (-1: not known), four a place
    var met: List[Bool]  # the places been at in this life
    var shut: List[Bool]  # ways not known the blocked head has said are walls in this life, four a place
    var mapped: Bool  # the second layer is on
    var last_spot: Int  # the place he planned from last (-1: none)
    var last_way: Int  # and the way taken
    var routed: Int  # steps taken by the map
    var lost: Int  # steps it had no way for
    var vetoed: Int  # of them, with a way that was left out
    var haunted: Bool  # the ghosts are kept on the map (predictor_ghosts)
    var ghost_shift: Float64  # added to the see head's log odds of a ghost on a tile
    var belief: List[Float64]  # a ghost's weight on each place now
    var fores: List[List[Float64]]  # the last 9 steps' weights now and 1 to 8 steps on, nine a place row by row
    var truth: List[Int]  # the ghosts in his sight as they are, for the scores only (predictor_truth)
    var cal_n: List[Int]  # weights said, by steps ago (0, 1, 2, 4, 8) and by how much (under 0.01, 0.05, 0.2, 0.5, above)
    var cal_y: List[Int]  # of them with a ghost
    var cal_p: List[Float64]  # and the sum said
    var mv_toward: List[Float64]  # ghosts seen a step nearer him (with what was taken before any was seen), by kind
    var mv_away: List[Float64]
    var mv_stay: List[Float64]
    var was_seen: List[Int]  # the places a ghost was seen at a step ago
    var was_kind: List[Int]  # and its kind
    var goes: Bool  # where a ghost goes learned of the moves seen (go_w) in the counts' place
    var go_w: List[Float64]  # a kind's weights: 2 by 18 features twice and the four ways' own (76 a kind)
    var rp_f: List[Float64]  # the moves seen of ghosts whose way was known, kept (40000): the features; kind, ways open, way taken, the life's step
    var rp_i: List[Int]
    var rp_next: Int
    var go_k: List[Int]  # of them in the life's steps 56 to 196, a kind: with a choice, said
    var laid: List[Bool]  # the places the columns and rows are known of
    var crooked: Int
    var blind_n: Int
    var blind_y: Int
    var blind_z: Int
    var mended: Int  # ways made known from their other end
    var go_blind: Int  # moves with a choice of a ghost whose way was not known
    var go_s: List[Float64]  # how much of the second weights a step of the life has (1 its first 56 to begin with)
    var go_n: List[Int]  # a kind's moves seen with two ways and more open to it, and of them those said (the most likely)
    var go_y: List[Int]
    var sure: Bool  # with the ways weighed and every open one left out the best of the four is taken (a wall's is to stand); a latent no place is near is the place the way taken led to before
    var must: Int
    var fear: Int  # feared: the steps within which he is afraid (0: the weighing)
    var fear_least: Float64
    var fear_steps: Int
    var fear_true: Bool
    var fear_dots: Bool
    var fear_pred: Bool
    var fear_wx: List[Int]
    var fear_wy: List[Int]
    var fear_dir: List[Int]
    var fear_place: List[Int]
    var fear_lost: Int
    var fear_dx: List[Int]
    var fear_dy: List[Int]
    var fear_out: List[Int]
    var fear_afraid: Int
    var fear_must: Int
    var route_log: Int  # route_said: -1 not looked yet, 0 off, 1 written
    var talk: Int  # talk_said: the same
    # A spiking predictor in the perceptron's place (predictor_spike;
    # examples/jepa/spike_data.ent): its hidden neurons (0: none), its
    # steps a guess, and its weights, those out of a neuron a column.
    var spike: Int
    var mix: Int  # a measure, with a spiking predictor: 1 the place's dimensions of a guess are his own predictor's (a file mix_place.on), 2 the others are (mix_rest.on)
    var sp_tmp: List[Float64]
    var frames: Int  # predictor_frame: -1 not looked yet, 1 a file frames.on is beside the run, 0 none
    var rested: Bool  # a measure: a guess reads no carried state (a file rest.on beside the run)
    var sp_steps: Int
    var sp_outs: Int  # its readouts: 64, or 256 with 64 an action
    # Its carried state (spike.bin's "PACT"): the hidden neurons'
    # potentials and their last step's spikes, 2 h numbers. sp_live: after
    # the frames he has seen and the ways he took; sp_from: what a guess
    # starts from; sp_to: what it leaves. sp_fresh: a life begins.
    var sp_carry: Bool
    var sp_fresh: Bool
    var sp_live: List[Float64]
    var sp_from: List[Float64]
    var sp_to: List[Float64]
    var sp_mean: List[Float64]
    var sp_dev: List[Float64]
    var sp_scale: Float64
    var sp_in: List[Float64]
    var sp_rec: List[Float64]
    var sp_out: List[Float64]
    var sp_bias: List[Float64]
    var sp_drive: List[Float64]
    var sp_v: List[Float64]
    var sp_y: List[Float64]
    var sp_now: List[Int]
    var sp_next: List[Int]
    var sp_fired: Int  # spikes, of sp_could
    var sp_could: Int
    var talk_n: Int
    var talk_steps: Int
    var route_calls: Int
    var relocated: Int
    var spot1: List[Int]  # the places at his sight's tiles, the last step (a trace)
    var close1: Float64
    var go_c: List[Float64]  # of a kind's moves in the life's steps 56 to 196: with a choice, said; and all's log of the chance said, summed
    var go_p: List[Float64]  # and the chance said of the way taken, summed
    var stood: List[Float64]  # a kind's steps stood and gone, by the clock's step in 8
    var tick: Int  # the game's step (predictor_clock)
    var head_way: Int  # the way he took last
    var k_at: List[Int]  # a kind's ghost a step ago: the place seen at (-1 not seen), the way it had come, where he was told to be
    var k_dir: List[Int]
    var ax: List[Int]  # the places' columns and rows by the ways from the first place
    var ay: List[Int]
    var kinds: Int  # the ghosts' kinds told apart (4, with predictor_truth saying them: a measure) or not (1)
    var was_far: List[Int]  # and the places' steps from him then
    var risk1: List[Float64]  # the four ways' risk of the next step
    var open1: List[Bool]  # and whether the map knows them open
    var snaps: List[List[Float64]]  # the weights of the last 8 steps, each gone on with him since
    var timed: Bool  # the ghosts' ways counted by the step of the life and by near or far
    var live_q: List[Float64]  # the best way's chance said the last `reach` steps, to score
    var surv_n: List[Int]  # those said, by how much (under 0.2, 0.5, 0.8, 0.95, above)
    var surv_y: List[Int]  # of them lived the `reach` steps on
    var sighted: Bool  # the ghosts in his sight as they are in the see head's place (a measure)
    var mv_by: List[Float64]  # nearer and not, near him and far, for each 28 steps of a life (40 parts)
    var life: Int  # steps of this life the ghosts were kept
    var headed: Bool  # a ghost's weight does not go back the way it came
    var keep: Float64  # a way is left out that he lives on with less than this of the best's chance (0: none)
    var reach: Int  # over so many steps
    var ghost_bar: Int  # the ways left out so, a bit each
    var steered: Int  # steps the ways were weighed
    var steer_out: Int  # ways left out
    var live1: List[Float64]  # the ways' chances as weighed this step (-1: not weighed)
    var most1: Float64
    var end_kind: List[Int]  # caught: not weighed, by a way not known open, with the best under a half, by a way within a tenth of the best, another
    var end_live: Float64  # the chance said of the way that caught him, summed
    var end_most: Float64
    var safer_n: Int  # steps he was caught by with an open way of less than half the risk
    var risk_n: List[Int]  # steps taken by their risk (under 0.01, 0.05, 0.2, 0.5, above)
    var risk_y: List[Int]  # of them caught
    var opens: Int  # ways the map knew open, of the places he planned from
    var unwalled: Int  # of them, said a wall by the blocked head
    var vetoed_tried: Int  # of those, left out as tried and blocked (predictor_bar)
    var bore: Int  # the places been at cost a plan only after so many steps without a pellet (0: always)
    var idle: Int  # the steps since the last pellet, as told
    var shy: Float64  # a first step the caught head of the frame says is above this is not planned, the least of them but (0: off)
    var shied: Int  # first steps left out so
    var calm: Float64  # the caught-ahead head of the frame above which places been at cost a plan nothing (0: they always cost)
    var fled: Int  # plans made so
    var plans: Int  # of so many
    var ahead: Float64  # the weight of what the heads say lies ahead of a plan's last guess
    var gamma: Float64  # a step later counts so much less
    var see: Float64  # the weight of: what is on each tile in sight, read from the frame's latent
    var see_channel: Int  # which of a tile's three bits (1: a pellet)
    var see_chans: Int  # the bits a tile of his sight has (3; 7 with the ghosts' colours)
    var see_side: Int  # above 0: the see head says where a colour's ghost is, 2 side rows a colour (see_y)
    var see_kinds: Int  # the see head's rows a tile (1; 4: a row a colour, predictor_colours)
    var eyes: Bool  # the ghosts' tiles and kinds read from the see head's rows a colour (headed bit 64)
    var ext: Bool  # the steps ahead are the program's to weigh (predictor_ahead): ghosts_step stops where they would be, predictor_plan says -7, and goes on from there when called again
    var pending: Bool  # stopped so
    var ext_live: List[Float64]  # the four ways' chances the program said (predictor_lived)
    var s_asked: Int  # predictor_plan's own, kept over the stop
    var s_unshy: Int
    var s_tried: Int
    var s_avoid: Float64
    var steady: Bool  # a colour's ghost seen a step ago and now said nowhere it can be: not believed, for the one step (headed bit 128)
    var eye_n: List[Float64]  # a kind: in sight and said there, said elsewhere, not said; not in sight and said, not said
    var see_up: Float64  # a tile with the bit counts so many times one without
    # The see head's rows at home (a tile a row: d weights, an offset),
    # and what the planner makes of them: `flee` steps a guess costs for
    # each tile within `within` steps of his the head says has the bit.
    var sw: List[Float64]
    var fore: Float64  # the see term of the guesses, its weight
    # What a first step costs the planner more for each tile within
    # `within` steps of where it takes him that the head says has the
    # bit in the frame he sees now; and the four costs of this plan.
    var wary: Float64
    var lean: List[Float64]
    var fore_y: List[Float64]  # for evaluate: a frame's tiles, the bit on each
    var fore_loss: Float64
    var fore_late: Bool  # only in the batches the encoder does not learn in
    var flee: Float64
    var within: Int
    var feared: Float64
    var see_loss: Float64  # that loss of the last batch, before its weight
    var see_on: Float64  # what it said, on average, of the tiles with the bit
    var see_none: Float64  # and of those without
    var see_off: Float64  # encoder_gpu_check: its weights' gradient from the one here
    var see_diff: Float64  # the one here from differences of the term
    var see_share: Float64  # the share of that batch's tiles with the bit
    var place: Int  # above 0: the first so many dimensions are the place's (the apart term's), the rest what the see term reads
    var own: Int  # above 0, with place: the first so many hidden units guess the place's dimensions from them alone
    var still2: Float64  # a first step guessed nearer than this to where he is: not taken
    var stills: Int  # how many first steps were left out for that
    var hits: Int  # guesses costed for a place been at
    var gpu: Int  # the planner's search on the GPU (a GpuPlan's address), 0 none
    # The carried state (state_up): a GRU of `st` units over the frames'
    # latents, its state at a frame (that frame's latent in it) a further
    # input of the perceptron's hidden layer. Its weights apart from the
    # others, one after another: Ws (hid x st, the hidden layer's from the
    # state), then a gate each of reset, update and new (st rows of: d
    # from the latent, st from the state before, a bias), then the new
    # gate's bias within the reset (st).
    var st: Int  # its units, 0 none
    var carrying: Bool  # a batch's runs begin from where the last batch's ended
    var o_gru: Int
    var o_bhn: Int
    var rsize: Int
    var rw: List[Float64]
    var rgrad: List[Float64]
    var rm: List[Float64]
    var rv: List[Float64]
    var carry: List[Float64]  # the states a batch's runs begin from (a run's after another), none: rest
    var live: List[Float64]  # the planner's: the state at the frame he is at
    var hp: List[Float64]  # scratch: the state before a step
    var sg: List[Float64]  # the state a guess is from
    var rec_off: Float64  # encoder_gpu_check: these weights' gradient there from the one here
    # The weights, one after another: W1 (hid x nin), b1, W2 (an action
    # each: d x hid), b2 (an action each: d), E (ACTIONS x emb), c (d).
    var o_w1: Int
    var o_b1: Int
    var o_w2: Int
    var o_b2: Int
    var o_e: Int
    var o_c: Int
    var size: Int
    var w: List[Float64]
    var grad: List[Float64]
    var m: List[Float64]
    var v: List[Float64]
    var steps: Int
    var parts: List[Float64]
    # Scratch, a prediction's.
    var x: List[Float64]
    var h: List[Float64]
    var g: List[Float64]
    var f: List[Float64]
    var df: List[Float64]
    var dg: List[Float64]
    var dh: List[Float64]
    var dx: List[Float64]

    def __init__(
        out self, d: Int, hid: Int, hist: Int, slow: Int, emb: Int, seed: UInt64
    ):
        self.d = d
        self.hid = hid
        self.hist = hist
        self.slow = slow
        self.emb = emb
        self.nin = hist * d + emb
        self.seed = seed
        self.lam = 1.0
        self.beta = 1.0
        self.rate = 5.0e-4
        self.dirs = 64
        self.ceiling = 0.0
        self.wall = 1.0
        self.residual = True
        self.stop = False
        self.cut = 0
        self.head = Head()
        self.learnt = False
        self.barred = 0
        self.per = False
        self.avoid = 0.0
        self.seen = List[Float64]()
        self.step2 = 1.0
        self.near2 = 0.0
        self.still2 = 0.0
        self.apart = 0.0
        self.margin = 1.0
        self.apart_loss = 0.0
        self.eat = 0.0
        self.eat_loss = 0.0
        self.eat_said = 0.0
        self.eat_none = 0.0
        self.eat_off = 0.0
        self.eat_diff = 0.0
        self.eat_frames = 0
        self.heads = 1
        self.ew = List[Float64]()
        self.nearw = 0.0
        self.told_loss = List[Float64](length=7, fill=0.0)
        self.told_hi = List[Float64](length=7, fill=0.0)
        self.told_lo = List[Float64](length=7, fill=0.0)
        self.lives = 0
        self.die = 0.0
        self.calm = 0.0
        self.shy = 0.0
        self.spots = List[Float64]()
        self.ways = List[Int]()
        self.met = List[Bool]()
        self.shut = List[Bool]()
        self.mapped = False
        self.last_spot = -1
        self.last_way = -1
        self.routed = 0
        self.lost = 0
        self.vetoed = 0
        self.opens = 0
        self.unwalled = 0
        self.vetoed_tried = 0
        self.haunted = False
        self.ghost_shift = 0.0
        self.belief = List[Float64]()
        self.fores = List[List[Float64]]()
        self.truth = List[Int]()
        self.cal_n = List[Int](length=25, fill=0)
        self.cal_y = List[Int](length=25, fill=0)
        self.cal_p = List[Float64](length=25, fill=0.0)
        self.mv_toward = List[Float64](length=4, fill=6.0)
        self.mv_away = List[Float64](length=4, fill=3.0)
        self.mv_stay = List[Float64](length=4, fill=1.0)
        self.was_seen = List[Int]()
        self.was_kind = List[Int]()
        self.kinds = 1
        self.goes = False
        self.go_w = List[Float64](length=4 * 76, fill=0.0)
        self.go_s = List[Float64](length=1024, fill=0.0)
        self.go_blind = 0
        self.mended = 0
        self.laid = List[Bool]()
        self.crooked = 0
        self.blind_n = 0
        self.blind_y = 0
        self.blind_z = 0
        self.rp_f = List[Float64]()
        self.rp_i = List[Int]()
        self.rp_next = 0
        self.go_k = List[Int](length=8, fill=0)
        for q in range(56):
            self.go_s[q] = 1.0
        self.go_n = List[Int](length=4, fill=0)
        self.go_y = List[Int](length=4, fill=0)
        self.go_p = List[Float64](length=4, fill=0.0)
        self.go_c = List[Float64](length=12, fill=0.0)
        self.spot1 = List[Int]()
        self.sure = False
        self.fear = 0
        self.fear_least = 0.3
        self.fear_steps = 0
        self.fear_true = False
        self.fear_dots = False
        self.fear_pred = False
        self.fear_wx = List[Int](length=4, fill=-1)
        self.fear_wy = List[Int](length=4, fill=-1)
        self.fear_dir = List[Int](length=4, fill=-1)
        self.fear_place = List[Int](length=4, fill=-1)
        self.fear_lost = 0
        self.fear_dx = List[Int](length=4, fill=0)
        self.fear_dy = List[Int](length=4, fill=0)
        self.fear_out = List[Int](length=4, fill=0)
        self.fear_afraid = 0
        self.fear_must = 0
        self.route_log = -1
        self.talk = -1
        self.spike = 0
        self.mix = 0
        self.sp_tmp = List[Float64]()
        self.frames = -1
        self.rested = False
        self.sp_steps = 0
        self.sp_outs = 64
        self.sp_carry = False
        self.sp_fresh = True
        self.sp_live = List[Float64]()
        self.sp_from = List[Float64]()
        self.sp_to = List[Float64]()
        self.sp_mean = List[Float64]()
        self.sp_dev = List[Float64]()
        self.sp_scale = 1.0
        self.sp_in = List[Float64]()
        self.sp_rec = List[Float64]()
        self.sp_out = List[Float64]()
        self.sp_bias = List[Float64]()
        self.sp_drive = List[Float64]()
        self.sp_v = List[Float64]()
        self.sp_y = List[Float64]()
        self.sp_now = List[Int]()
        self.sp_next = List[Int]()
        self.sp_fired = 0
        self.sp_could = 0
        self.talk_n = -1
        self.talk_steps = 0
        self.route_calls = 0
        self.must = -1
        self.relocated = 0
        self.close1 = -1.0
        self.stood = List[Float64](length=64, fill=1.0)
        self.tick = 0
        self.head_way = -1
        self.k_at = List[Int](length=4, fill=-1)
        self.k_dir = List[Int](length=4, fill=-1)
        self.ax = List[Int]()
        self.ay = List[Int]()
        self.was_far = List[Int]()
        self.risk1 = List[Float64](length=4, fill=0.0)
        self.open1 = List[Bool](length=4, fill=False)
        self.snaps = List[List[Float64]]()
        self.safer_n = 0
        self.live1 = List[Float64](length=4, fill=-1.0)
        self.most1 = -1.0
        self.end_kind = List[Int](length=5, fill=0)
        self.end_live = 0.0
        self.end_most = 0.0
        self.headed = True
        self.timed = False
        self.sighted = False
        self.live_q = List[Float64]()
        self.surv_n = List[Int](length=5, fill=0)
        self.surv_y = List[Int](length=5, fill=0)
        self.mv_by = List[Float64](length=640, fill=0.0)
        self.life = 0
        self.keep = 0.0
        self.reach = 5
        self.ghost_bar = 0
        self.steered = 0
        self.steer_out = 0
        self.risk_n = List[Int](length=5, fill=0)
        self.risk_y = List[Int](length=5, fill=0)
        self.bore = 0
        self.idle = 0
        self.toward = 0.0
        self.shied = 0
        self.fled = 0
        self.plans = 0
        self.ahead = 1.0
        self.gamma = 0.9
        self.see = 0.0
        self.see_channel = 1
        self.see_up = 1.0
        self.see_chans = 3
        self.see_kinds = 1
        self.see_side = 0
        self.eyes = False
        self.ext = False
        self.pending = False
        self.ext_live = List[Float64](length=4, fill=-1.0)
        self.s_asked = 0
        self.s_unshy = 0
        self.s_tried = 0
        self.s_avoid = 0.0
        self.steady = False
        self.eye_n = List[Float64](length=32, fill=0.0)
        self.sw = List[Float64]()
        self.fore = 0.0
        self.wary = 0.0
        self.lean = List[Float64](length=4, fill=0.0)
        self.fore_y = List[Float64]()
        self.fore_loss = 0.0
        self.fore_late = False
        self.flee = 0.0
        self.within = 2
        self.feared = 0.0
        self.see_loss = 0.0
        self.see_on = 0.0
        self.see_none = 0.0
        self.see_off = 0.0
        self.see_diff = 0.0
        self.see_share = 0.0
        self.place = 0
        self.own = 0
        self.stills = 0
        self.hits = 0
        self.gpu = 0
        self.st = 0
        self.carrying = False
        self.o_gru = 0
        self.o_bhn = 0
        self.rsize = 0
        self.rw = List[Float64]()
        self.rgrad = List[Float64]()
        self.rm = List[Float64]()
        self.rv = List[Float64]()
        self.carry = List[Float64]()
        self.live = List[Float64]()
        self.hp = List[Float64]()
        self.sg = List[Float64]()
        self.rec_off = 0.0
        self.o_w1 = 0
        self.o_b1 = self.o_w1 + hid * self.nin
        self.o_w2 = self.o_b1 + hid
        self.o_b2 = self.o_w2 + ACTIONS * d * hid
        self.o_e = self.o_b2 + ACTIONS * d
        self.o_c = self.o_e + ACTIONS * emb
        self.size = self.o_c + d
        self.w = List[Float64](length=self.size, fill=0.0)
        self.grad = List[Float64](length=self.size, fill=0.0)
        self.m = List[Float64](length=self.size, fill=0.0)
        self.v = List[Float64](length=self.size, fill=0.0)
        self.steps = 0
        self.parts = List[Float64](length=4, fill=0.0)
        self.x = List[Float64](length=self.nin, fill=0.0)
        self.h = List[Float64](length=hid, fill=0.0)
        self.g = List[Float64](length=hid, fill=0.0)
        self.f = List[Float64](length=d, fill=0.0)
        self.df = List[Float64](length=d, fill=0.0)
        self.dg = List[Float64](length=hid, fill=0.0)
        self.dh = List[Float64](length=hid, fill=0.0)
        self.dx = List[Float64](length=self.nin, fill=0.0)
        var key = mix(seed ^ 0x5EED)
        var s1 = 1.0 / sqrt(Float64(self.nin))
        for i in range(hid * self.nin):
            self.w[self.o_w1 + i] = s1 * normal(key, UInt64(i))
        var s2 = 1.0 / sqrt(Float64(hid))
        for i in range(ACTIONS * d * hid):
            self.w[self.o_w2 + i] = s2 * normal(key, UInt64(1000000000 + i))
        for i in range(ACTIONS * emb):
            self.w[self.o_e + i] = normal(key, UInt64(2000000000 + i))
        for i in range(d):
            self.w[self.o_c + i] = 0.1

    # The carried state made, of `units` units (0: none again).
    def state_up(mut self, units: Int, carrying: Bool):
        var d = self.d
        var S = units
        self.st = S
        self.carrying = carrying
        self.o_gru = self.hid * S
        self.o_bhn = self.o_gru + 3 * S * (d + S + 1)
        self.rsize = self.o_bhn + S if S > 0 else 0
        self.rw = List[Float64](length=self.rsize, fill=0.0)
        self.rgrad = List[Float64](length=self.rsize, fill=0.0)
        self.rm = List[Float64](length=self.rsize, fill=0.0)
        self.rv = List[Float64](length=self.rsize, fill=0.0)
        self.carry = List[Float64]()
        self.live = List[Float64](length=S, fill=0.0)
        self.hp = List[Float64](length=S, fill=0.0)
        self.sg = List[Float64](length=S, fill=0.0)
        if S == 0:
            return
        var key = mix(self.seed ^ 0x57A7E)
        var s1 = 1.0 / sqrt(Float64(self.nin + S))
        for i in range(self.hid * S):
            self.rw[i] = s1 * normal(key, UInt64(i))
        var sx = 1.0 / sqrt(Float64(d))
        var sh = 1.0 / sqrt(Float64(S))
        var stride = d + S + 1
        for g in range(3):
            for u in range(S):
                var row = self.o_gru + (g * S + u) * stride
                for j in range(d):
                    self.rw[row + j] = sx * normal(key, UInt64(1000000000 + row + j))
                for j in range(S):
                    self.rw[row + d + j] = sh * normal(key, UInt64(1000000000 + row + d + j))

    # A step of the state: from the state before (in self.hp) and the
    # latent at z[zat ..], the state after into to[oat ..]; with gat >= 0
    # each unit's reset, update, new and what the reset gates, into
    # gates[gat ..], four a unit.
    def gru_step(
        mut self, z: List[Float64], zat: Int, mut to: List[Float64], oat: Int,
        mut gates: List[Float64], gat: Int,
    ):
        var d = self.d
        var S = self.st
        var stride = d + S + 1
        var G = S * stride
        for u in range(S):
            var rr = self.o_gru + u * stride
            var ru = rr + G
            var rn = ru + G
            var ar = self.rw[rr + d + S]
            var au = self.rw[ru + d + S]
            var cx = self.rw[rn + d + S]
            var ch = self.rw[self.o_bhn + u]
            for j in range(d):
                var x = z[zat + j]
                ar += self.rw[rr + j] * x
                au += self.rw[ru + j] * x
                cx += self.rw[rn + j] * x
            for j in range(S):
                var x = self.hp[j]
                ar += self.rw[rr + d + j] * x
                au += self.rw[ru + d + j] * x
                ch += self.rw[rn + d + j] * x
            var r = 1.0 / (1.0 + exp(-ar))
            var q = 1.0 / (1.0 + exp(-au))
            var nw = tanh(cx + r * ch)
            to[oat + u] = (1.0 - q) * nw + q * self.hp[u]
            if gat >= 0:
                gates[gat + 4 * u] = r
                gates[gat + 4 * u + 1] = q
                gates[gat + 4 * u + 2] = nw
                gates[gat + 4 * u + 3] = ch

    # The states along one continuous sequence, from rest at its first
    # frame and at every frame that begins an episode (the action's bit 8).
    def roll(mut self, z: List[Float64], a: List[Int]) -> List[Float64]:
        var S = self.st
        var n = len(a)
        var hs = List[Float64](length=n * S, fill=0.0)
        var none = List[Float64]()
        for i in range(n):
            for j in range(S):
                self.hp[j] = 0.0 if (i == 0 or (a[i] & 8) != 0) else hs[(i - 1) * S + j]
            self.gru_step(z, i * self.d, hs, i * S, none, -1)
        return hs^

    # The loss of a batch of `n` latents (runs of `length` frames), z
    # row-major. With `want`, dL/dz into gz and the weights' gradient into
    # self.grad (both from nought). With a carried state: each run's
    # states from self.carry's (rest where there is none, and at a frame
    # that begins an episode), their weights' gradient into self.rgrad,
    # back through the run's frames. A guess of a frame that begins an
    # episode counts nothing, nor does the slowness of the step into it.
    def evaluate(
        mut self,
        length: Int,
        draw: UInt64,
        z: List[Float64],
        a: List[Int],
        want: Bool,
        mut gz: List[Float64],
    ) -> Float64:
        var d = self.d
        var n = len(a)
        if want:
            for i in range(len(gz)):
                gz[i] = 0.0
            for i in range(self.size):
                self.grad[i] = 0.0
            for i in range(self.rsize):
                self.rgrad[i] = 0.0

        var runs = n // length
        # The states, a frame's after another, and what made them.
        var S = self.st
        var hs = List[Float64](length=n * S, fill=0.0)
        var gates = List[Float64](length=n * S * 4, fill=0.0)
        var ds = List[Float64](length=n * S, fill=0.0)
        var carried = len(self.carry) == runs * S
        for r in range(runs if S > 0 else 0):
            for t in range(length):
                var i = r * length + t
                for j in range(S):
                    if (a[i] & 8) != 0:
                        self.hp[j] = 0.0
                    elif t == 0:
                        self.hp[j] = self.carry[r * S + j] if carried else 0.0
                    else:
                        self.hp[j] = hs[(i - 1) * S + j]
                self.gru_step(z, i * d, hs, i * S, gates, i * S * 4)

        # Prediction.
        var count = runs * (length - self.hist)
        var lp = 0.0
        # (the see term of the guesses, where the frames' tiles are given)
        var tiles = len(self.sw) // (d + 1)
        var foreseeing = self.fore > 0.0 and tiles > 0 and len(self.fore_y) == n * tiles
        var extra = List[Float64](length=d, fill=0.0)
        self.fore_loss = 0.0
        for r in range(runs):
            for t in range(self.hist - 1, length - 1):
                var i = r * length + t
                # x: the history, oldest first, then the action's embedding.
                for k in range(self.hist):
                    var src = (i - self.hist + 1 + k) * d
                    for j in range(d):
                        self.x[k * d + j] = z[src + j]
                var act = a[i] & 3
                var weight = self.wall if (a[i] & 4) != 0 else 1.0
                if (a[i + 1] & 8) != 0:
                    weight = 0.0
                for j in range(self.emb):
                    self.x[self.hist * d + j] = self.w[self.o_e + act * self.emb + j]
                for u in range(self.hid):
                    var s = self.w[self.o_b1 + u]
                    var row = self.o_w1 + u * self.nin
                    for j in range(self.nin):
                        s += self.w[row + j] * self.x[j]
                    for j in range(S):
                        s += self.rw[u * S + j] * hs[i * S + j]
                    self.h[u] = s
                    self.g[u] = gelu(s)
                var layer = act * d if self.per else 0
                for k in range(d):
                    var s = self.w[self.o_b2 + layer + k]
                    var row = self.o_w2 + (layer + k) * self.hid
                    for u in range(self.hid):
                        s += self.w[row + u] * self.g[u]
                    self.f[k] = s
                for k in range(d):
                    extra[k] = 0.0
                if foreseeing and (a[i + 1] & 8) == 0:
                    var per = self.fore / Float64(count * tiles)
                    for tile in range(tiles):
                        var base = tile * (d + 1)
                        var logit = self.sw[base + d]
                        for q in range(self.place, d):
                            var guess = self.f[q]
                            if self.residual:
                                guess = z[i * d + q] + self.w[self.o_c + q] * self.f[q]
                            logit += self.sw[base + q] * guess
                        var there = self.fore_y[(i + 1) * tiles + tile]
                        var times = self.see_up if there > 0.5 else 1.0
                        self.fore_loss += times * (
                            log(1.0 + exp(-abs(logit))) + max(logit, 0.0) - there * logit
                        ) / Float64(count * tiles)
                        var res = times * (1.0 / (1.0 + exp(-logit)) - there)
                        for q in range(self.place, d):
                            extra[q] += per * res * self.sw[base + q]
                for k in range(d):
                    var guess = self.f[k]
                    if self.residual:
                        guess = z[i * d + k] + self.w[self.o_c + k] * self.f[k]
                    var diff = guess - z[(i + 1) * d + k]
                    lp += weight * diff * diff
                    if want:
                        var dz = 2.0 * weight * diff / Float64(count)
                        if not self.stop:
                            gz[(i + 1) * d + k] -= dz
                        dz += extra[k]
                        if self.residual:
                            gz[i * d + k] += dz
                            self.grad[self.o_c + k] += dz * self.f[k]
                            self.df[k] = dz * self.w[self.o_c + k]
                        else:
                            self.df[k] = dz
                if want:
                    for u in range(self.hid):
                        self.dg[u] = 0.0
                    for k in range(d):
                        var row = self.o_w2 + (layer + k) * self.hid
                        self.grad[self.o_b2 + layer + k] += self.df[k]
                        for u in range(self.hid):
                            self.grad[row + u] += self.df[k] * self.g[u]
                            self.dg[u] += self.w[row + u] * self.df[k]
                    for j in range(self.nin):
                        self.dx[j] = 0.0
                    for u in range(self.hid):
                        var dh = self.dg[u] * gelu_slope(self.h[u])
                        var row = self.o_w1 + u * self.nin
                        self.grad[self.o_b1 + u] += dh
                        for j in range(self.nin):
                            self.grad[row + j] += dh * self.x[j]
                            self.dx[j] += self.w[row + j] * dh
                        for j in range(S):
                            self.rgrad[u * S + j] += dh * hs[i * S + j]
                            ds[i * S + j] += self.rw[u * S + j] * dh
                    for k in range(self.hist):
                        var src = (i - self.hist + 1 + k) * d
                        for j in range(d):
                            gz[src + j] += self.dx[k * d + j]
                    for j in range(self.emb):
                        self.grad[self.o_e + act * self.emb + j] += self.dx[
                            self.hist * d + j
                        ]
        lp /= Float64(count)

        # Back through the states, a run's last frame first.
        if want and S > 0:
            var stride = d + S + 1
            var G = S * stride
            for r in range(runs):
                for back in range(length):
                    var t = length - 1 - back
                    var i = r * length + t
                    var rest = (a[i] & 8) != 0
                    var on = t > 0 and not rest
                    for j in range(S):
                        if rest:
                            self.hp[j] = 0.0
                        elif t == 0:
                            self.hp[j] = self.carry[r * S + j] if carried else 0.0
                        else:
                            self.hp[j] = hs[(i - 1) * S + j]
                    for u in range(S):
                        var dh = ds[i * S + u]
                        var gr = gates[(i * S + u) * 4]
                        var q = gates[(i * S + u) * 4 + 1]
                        var nw = gates[(i * S + u) * 4 + 2]
                        var ch = gates[(i * S + u) * 4 + 3]
                        var dan = dh * (1.0 - q) * (1.0 - nw * nw)
                        var dau = dh * (self.hp[u] - nw) * q * (1.0 - q)
                        var dch = dan * gr
                        var dar = dan * ch * gr * (1.0 - gr)
                        var rr = self.o_gru + u * stride
                        var ru = rr + G
                        var rn = ru + G
                        for j in range(d):
                            var x = z[i * d + j]
                            self.rgrad[rr + j] += dar * x
                            self.rgrad[ru + j] += dau * x
                            self.rgrad[rn + j] += dan * x
                            gz[i * d + j] += (
                                self.rw[rr + j] * dar + self.rw[ru + j] * dau
                                + self.rw[rn + j] * dan
                            )
                        for j in range(S):
                            var x = self.hp[j]
                            self.rgrad[rr + d + j] += dar * x
                            self.rgrad[ru + d + j] += dau * x
                            self.rgrad[rn + d + j] += dch * x
                            if on:
                                ds[(i - 1) * S + j] += (
                                    self.rw[rr + d + j] * dar + self.rw[ru + d + j] * dau
                                    + self.rw[rn + d + j] * dch
                                )
                        self.rgrad[rr + d + S] += dar
                        self.rgrad[ru + d + S] += dau
                        self.rgrad[rn + d + S] += dan
                        self.rgrad[self.o_bhn + u] += dch
                        if on:
                            ds[(i - 1) * S + u] += dh * q

        # SVReg: a floor of 1 on the deviation along random directions.
        var key = mix(self.seed ^ mix(draw ^ 0xD1EC7))
        var u = List[Float64](length=d, fill=0.0)
        var p = List[Float64](length=n, fill=0.0)
        var sv = 0.0
        for dir in range(self.dirs):
            var norm = 0.0
            for j in range(d):
                u[j] = normal(key, UInt64(dir * d + j))
                norm += u[j] * u[j]
            norm = sqrt(norm)
            for j in range(d):
                u[j] /= norm
            var mean = 0.0
            for i in range(n):
                var s = 0.0
                for j in range(d):
                    s += z[i * d + j] * u[j]
                p[i] = s
                mean += s
            mean /= Float64(n)
            var var_ = 0.0
            for i in range(n):
                var e = p[i] - mean
                var_ += e * e
            var_ /= Float64(n)
            var sd = sqrt(var_)
            # dR/dsd: below the floor, and above the ceiling where there is one.
            var slope = 0.0
            if sd < 1.0:
                sv += (1.0 - sd) * (1.0 - sd) / Float64(self.dirs)
                slope = -2.0 * (1.0 - sd)
            elif self.ceiling > 0.0 and sd > self.ceiling:
                sv += (sd - self.ceiling) * (sd - self.ceiling) / Float64(self.dirs)
                slope = 2.0 * (sd - self.ceiling)
            if want and slope != 0.0 and sd > 1.0e-12:
                var scale = slope / (Float64(self.dirs) * Float64(n) * sd)
                for i in range(n):
                    var dp = self.lam * scale * (p[i] - mean)
                    for j in range(d):
                        gz[i * d + j] += dp * u[j]

        # Slowness of the last `slow` dimensions.
        var first = d - self.slow
        var pairs = runs * (length - 1)
        var moved = 0.0
        for r in range(runs):
            for t in range(length - 1):
                var i = r * length + t
                if (a[i + 1] & 8) != 0:
                    continue
                for j in range(first, d):
                    var e = z[(i + 1) * d + j] - z[i * d + j]
                    moved += e * e
        moved /= Float64(pairs)
        var means = List[Float64](length=d, fill=0.0)
        for i in range(n):
            for j in range(first, d):
                means[j] += z[i * d + j]
        for j in range(first, d):
            means[j] /= Float64(n)
        var spread = 0.0
        for i in range(n):
            for j in range(first, d):
                var e = z[i * d + j] - means[j]
                spread += e * e
        spread = spread / Float64(n) + 1.0e-12
        var sl = moved / (2.0 * spread)
        if want and self.slow > 0:
            var da = self.beta / (2.0 * spread)
            var dv = -self.beta * moved / (2.0 * spread * spread)
            for r in range(runs):
                for t in range(length - 1):
                    var i = r * length + t
                    if (a[i + 1] & 8) != 0:
                        continue
                    for j in range(first, d):
                        var e = 2.0 * (z[(i + 1) * d + j] - z[i * d + j]) / Float64(pairs)
                        gz[(i + 1) * d + j] += da * e
                        gz[i * d + j] -= da * e
            for i in range(n):
                for j in range(first, d):
                    gz[i * d + j] += dv * 2.0 * (z[i * d + j] - means[j]) / Float64(n)

        self.parts[0] = lp
        self.parts[1] = sv
        self.parts[2] = sl
        var open_ = 0.0
        for k in range(d):
            open_ += self.w[self.o_c + k]
        self.parts[3] = open_ / Float64(d)
        return lp + self.lam * sv + self.beta * sl

    # One guess: the next latent from a window of the last `hist`
    # (oldest first, in window[0 .. hist * d]) and an action, into out;
    # with a carried state, from the state in self.sg too.
    # The guess of the spiking predictor: the latent at `at` less the
    # mean over the deviation and the action into the hidden neurons as
    # currents, the same every step; a neuron's potential 0.9 of what it
    # was and what comes in, a spike at 1 and 1 taken off; the readouts
    # 0.9 of what they were and the weights of the neurons that fired
    # and their bias. After the last step they are the change, over the
    # changes' deviation. From rest; nothing carried.
    def spike_guess(mut self, window: List[Float64], at: Int, act: Int, mut out: List[Float64]):
        var d = self.d
        var h = self.spike
        for u in range(h):
            var s = self.sp_in[u * 68 + 64 + act]
            var row = u * 68
            for k in range(d):
                s += self.sp_in[row + k] * (window[at + k] - self.sp_mean[k]) / self.sp_dev[k]
            self.sp_drive[u] = s
            self.sp_v[u] = 0.0
        for k in range(d):
            self.sp_y[k] = 0.0
        var outs = self.sp_outs
        var mine = act * d if outs > d else 0
        var n_now = 0
        if self.sp_carry:
            # (on from sp_from: the potentials, and the neurons that
            # fired in the last step before)
            for u in range(h):
                self.sp_v[u] = self.sp_from[u]
                if self.sp_from[h + u] > 0.5:
                    self.sp_now[n_now] = u
                    n_now += 1
        for step in range(self.sp_steps):
            for u in range(h):
                self.sp_v[u] = 0.9 * self.sp_v[u] + self.sp_drive[u]
            for i in range(n_now):
                var col = self.sp_now[i] * h
                for u in range(h):
                    self.sp_v[u] += self.sp_rec[col + u]
            var n_next = 0
            for u in range(h):
                if self.sp_v[u] >= 1.0:
                    self.sp_v[u] -= 1.0
                    self.sp_next[n_next] = u
                    n_next += 1
            for k in range(d):
                self.sp_y[k] = 0.9 * self.sp_y[k] + self.sp_bias[mine + k]
            for i in range(n_next):
                var col = self.sp_next[i] * outs + mine
                for k in range(d):
                    self.sp_y[k] += self.sp_out[col + k]
                self.sp_now[i] = self.sp_next[i]
            n_now = n_next
            self.sp_fired += n_next
            self.sp_could += h
        if self.sp_carry:
            for u in range(h):
                self.sp_to[u] = self.sp_v[u]
                self.sp_to[h + u] = 0.0
            for i in range(n_now):
                self.sp_to[h + self.sp_now[i]] = 1.0
        for k in range(d):
            out[k] = window[at + k] + self.sp_scale * self.sp_y[k]

    def guess(mut self, window: List[Float64], at: Int, act: Int, mut out: List[Float64]):
        var d = self.d
        if self.spike > 0:
            if self.mix == 0:
                self.spike_guess(window, at + (self.hist - 1) * d, act, out)
                return
            var tmp = List[Float64](length=d, fill=0.0)
            self.spike_guess(window, at + (self.hist - 1) * d, act, tmp)
            for k in range(d):
                self.sp_tmp[k] = tmp[k]
        for j in range(self.hist * d):
            self.x[j] = window[at + j]
        for j in range(self.emb):
            self.x[self.hist * d + j] = self.w[self.o_e + act * self.emb + j]
        for u in range(self.hid):
            var s = self.w[self.o_b1 + u]
            var row = self.o_w1 + u * self.nin
            for j in range(self.nin):
                s += self.w[row + j] * self.x[j]
            if not self.rested:
                for j in range(self.st):
                    s += self.rw[u * self.st + j] * self.sg[j]
            self.g[u] = gelu(s)
        var last = at + (self.hist - 1) * d
        var layer = act * d if self.per else 0
        for k in range(d):
            var s = self.w[self.o_b2 + layer + k]
            var row = self.o_w2 + (layer + k) * self.hid
            for u in range(self.hid):
                s += self.w[row + u] * self.g[u]
            if self.residual:
                out[k] = window[last + k] + self.w[self.o_c + k] * s
            else:
                out[k] = s
        if self.spike > 0 and self.mix != 0:
            # (mix 1: the place his own's, the rest the spiking one's; 2:
            # the other way about)
            for k in range(d):
                if (k < self.place) != (self.mix == 1):
                    out[k] = self.sp_tmp[k]

    # Every sequence of `horizon` actions from the window, as a tree (a
    # level's windows from the one before), each costed by the squared
    # distance of its guesses to the goal, summed over its steps; or,
    # with the distance head (self.learnt), by the head's distance of
    # each guess to the goal, summed likewise. The first action of the
    # cheapest; ties to the lower number.
    # The see head's tiles within `within` steps of his own (the middle
    # of his sight), none where the head is not at home.
    def near_tiles(self) -> List[Int]:
        var out = List[Int]()
        var tiles = len(self.sw) // (self.d + 1)
        var side = 1
        while side * side < tiles:
            side += 1
        if tiles == 0 or side * side != tiles:
            return out^
        var mid = side // 2
        for y in range(side):
            for x in range(side):
                if abs(x - mid) + abs(y - mid) <= self.within:
                    out.append(y * side + x)
        return out^

    # How many of those tiles the head says have the bit, in a latent.
    def dread(self, z: List[Float64], near: List[Int]) -> Float64:
        var d = self.d
        var total = 0.0
        for i in range(len(near)):
            var base = near[i] * (d + 1)
            # (less what the tiles with the bit counted for more in its
            # training: the odds as they are)
            var logit = self.sw[base + d] - log(self.see_up)
            for q in range(self.place, d):
                logit += self.sw[base + q] * z[q]
            total += 1.0 / (1.0 + exp(-logit))
        return total

    # The first steps' costs for what the head says of the frame he
    # sees (the window's last latent): right, down, left, up.
    def lean_to(mut self, window: List[Float64]):
        for k in range(4):
            self.lean[k] = 0.0
        var d = self.d
        var tiles = len(self.sw) // (d + 1)
        var side = 1
        while side * side < tiles:
            side += 1
        if self.wary <= 0.0 or tiles == 0 or side * side != tiles:
            return
        var mid = side // 2
        var from_ = len(window) - d
        var unit_ = 1.0 if (self.learnt and self.head.ready) else self.step2
        for k in range(4):
            var cx = mid + (1 if k == 0 else (-1 if k == 2 else 0))
            var cy = mid + (1 if k == 1 else (-1 if k == 3 else 0))
            var total = 0.0
            for y in range(side):
                for x in range(side):
                    if abs(x - cx) + abs(y - cy) > self.within:
                        continue
                    var base = (y * side + x) * (d + 1)
                    var logit = self.sw[base + d] - log(self.see_up)
                    for q in range(self.place, d):
                        logit += self.sw[base + q] * window[from_ + q]
                    total += 1.0 / (1.0 + exp(-logit))
            self.lean[k] = self.wary * unit_ * total

    # What head `k` says of action `act` from the latent at `at` of `z`.
    def said(self, z: List[Float64], at: Int, k: Int, act: Int) -> Float64:
        var d = self.d
        var base = (k * 4 + act) * (d + 1)
        if len(self.ew) < base + d + 1:
            return 0.0
        var logit = self.ew[base + d]
        for q in range(d):
            logit += self.ew[base + q] * z[at + q]
        return 1.0 / (1.0 + exp(-logit))

    # The step's gain as the heads read it: the pellet eaten less what
    # being caught costs.
    def gain(self, z: List[Float64], at: Int, act: Int) -> Float64:
        return self.said(z, at, 0, act) - self.die * self.said(z, at, 1, act)

    # What lies ahead of an action there, in pellets: those to come (a
    # step later counting gamma of one now) less the cost of being caught
    # by how near that is; as the walk he learned from went on.
    def worth(self, z: List[Float64], at: Int, act: Int) -> Float64:
        return (self.ahead * self.said(z, at, 2, act) / (1.0 - self.gamma)
                + self.nearw * self.said(z, at, 4, act)
                - self.die * self.said(z, at, 3, act))

    def worth_most(self, z: List[Float64], at: Int) -> Float64:
        var most = self.worth(z, at, 0)
        for act in range(1, ACTIONS):
            most = max(most, self.worth(z, at, act))
        return most

    # A ghost's weight on place `i` of weights `b` (four a place, by the
    # way it last went).
    def on(self, b: List[Float64], i: Int) -> Float64:
        var s = 0.0
        for q in range(4 * self.kinds):
            s += b[4 * self.kinds * i + q]
        return s

    # A step of a ghost's whereabouts, as he has seen ghosts move: of the
    # weight on a place so much stays, and of what goes so much to the
    # places next to it nearer him (`far` each place's steps from him)
    # and the rest to the others; with `headed` never back the way it
    # came where there is another (a weight is kept by the way last gone).
    # The places' columns and rows: by the ways from the first place, the
    # nearest first (the tunnel's way is the longer one round).
    def lay(mut self):
        var n = len(self.met)
        self.ax = List[Int](length=n, fill=0)
        self.ay = List[Int](length=n, fill=0)
        var got = List[Bool](length=n, fill=False)
        var queue = List[Int]()
        queue.append(0)
        got[0] = True
        self.laid = List[Bool](length=n, fill=False)
        var next = 0
        while next < len(queue):
            var i = queue[next]
            next += 1
            for act in range(4):
                var to = self.ways[4 * i + act]
                if to >= 0 and not got[to]:
                    got[to] = True
                    self.ax[to] = self.ax[i] + (1 if act == 0 else (-1 if act == 2 else 0))
                    self.ay[to] = self.ay[i] + (1 if act == 1 else (-1 if act == 3 else 0))
                    queue.append(to)
        # (the maze goes round by the tunnel, and the columns are counted
        # from it: the two next to each other with the fewest places,
        # of the 28 the columns come to round)
        var count = List[Int](length=28, fill=0)
        for i in range(n):
            if got[i]:
                count[((self.ax[i] % 28) + 28) % 28] += 1
        var seam = 0
        for r in range(28):
            if count[r] + count[(r + 1) % 28] < count[seam] + count[(seam + 1) % 28]:
                seam = r
        for i in range(n):
            self.ax[i] = (((self.ax[i] - seam - 1) % 28) + 28) % 28
            self.laid[i] = got[i]

    # A move seen learned of: the 18 features `f` of a ghost of `kind`,
    # the ways open to it `mask`, the one taken, the life's step `at`.
    def go_learn(mut self, kind: Int, f: List[Float64], mask: Int, took: Int, at: Int, rate: Float64):
        var base = kind * 76
        var sp = self.go_s[at]
        var ax_ = 0.0
        var ay_ = 0.0
        var bx = 0.0
        var by = 0.0
        for q in range(18):
            ax_ += self.go_w[base + q] * f[q]
            ay_ += self.go_w[base + 18 + q] * f[q]
            bx += self.go_w[base + 36 + q] * f[q]
            by += self.go_w[base + 54 + q] * f[q]
        var tx = ax_ + sp * bx
        var ty = ay_ + sp * by
        var sc = List[Float64](length=4, fill=0.0)
        var most = -1.0e30
        for act in range(4):
            if ((mask >> act) & 1) != 0:
                sc[act] = (tx if act == 0 else (ty if act == 1 else (-tx if act == 2 else -ty))) + self.go_w[base + 72 + act]
                most = max(most, sc[act])
        var sum = 0.0
        for act in range(4):
            if ((mask >> act) & 1) != 0:
                sc[act] = exp(max(sc[act] - most, -40.0))
                sum += sc[act]
        var gx = 0.0
        var gy = 0.0
        for act in range(4):
            if ((mask >> act) & 1) != 0:
                var e = sc[act] / sum - (1.0 if act == took else 0.0)
                gx += e * (1.0 if act == 0 else (-1.0 if act == 2 else 0.0))
                gy += e * (1.0 if act == 1 else (-1.0 if act == 3 else 0.0))
                self.go_w[base + 72 + act] -= rate * e
        self.go_s[at] = min(1.5, max(-0.5, sp - 0.5 * rate * (gx * bx + gy * by)))
        for q in range(18):
            self.go_w[base + q] -= rate * gx * f[q]
            self.go_w[base + 18 + q] -= rate * gy * f[q]
            self.go_w[base + 36 + q] -= rate * sp * gx * f[q]
            self.go_w[base + 54 + q] -= rate * sp * gy * f[q]

    # The moves kept gone over again, `times` each.
    def go_again(mut self, times: Int):
        var n = len(self.rp_i) // 4
        if n < 50:
            return
        for j in range(times * n):
            var slot = (j * 7919) % n
            var f = List[Float64](length=18, fill=0.0)
            for q in range(18):
                f[q] = self.rp_f[18 * slot + q]
            self.go_learn(self.rp_i[4 * slot], f, self.rp_i[4 * slot + 1], self.rp_i[4 * slot + 2], self.rp_i[4 * slot + 3], 0.05)

    # What a ghost of `kind` at place `g` makes for, he at place `him`
    # having gone `hway`, at the life's step `when`: the 14 features
    # (his place from it, the way he goes, its place, one; and the same
    # again while he is within 8 of it) and the two sums of them, which
    # a way's column and row are counted by.
    def go_for(self, kind: Int, g: Int, him: Int, hway: Int, when: Int, red: Int) -> List[Float64]:
        # (18 features: his place from it, the way he goes, its place,
        # one, the red one's place from it; and the same again while he
        # is within 8 of it. Two sets of weights a kind, the second
        # counted by so much as the life's step has, go_s, learned with
        # them and one for all kinds; and a way's own weight)
        var f = List[Float64](length=22, fill=0.0)
        var dx = Float64(self.ax[him] - self.ax[g]) * 0.1
        var dy = Float64(self.ay[him] - self.ay[g]) * 0.1
        f[0] = dx
        f[1] = dy
        f[2] = 1.0 if hway == 0 else (-1.0 if hway == 2 else 0.0)
        f[3] = 1.0 if hway == 1 else (-1.0 if hway == 3 else 0.0)
        f[4] = Float64(self.ax[g]) * 0.1
        f[5] = Float64(self.ay[g]) * 0.1
        f[6] = 1.0
        if red >= 0 and red < len(self.ax):
            f[7] = Float64(self.ax[red] - self.ax[g]) * 0.1
            f[8] = Float64(self.ay[red] - self.ay[g]) * 0.1
        if dx * dx + dy * dy <= 0.64:
            for q in range(9):
                f[9 + q] = f[q]
        var sp = self.go_s[min(max(when, 0), 1023)]
        var base = kind * 76
        for q in range(18):
            f[18] += self.go_w[base + q] * f[q]
            f[19] += self.go_w[base + 18 + q] * f[q]
            f[20] += self.go_w[base + 36 + q] * f[q]
            f[21] += self.go_w[base + 54 + q] * f[q]
        f[18] += sp * f[20]
        f[19] += sp * f[21]
        return f^

    # go_for's two sums alone, into out[at] and out[at + 1]: the same
    # terms in the same order, those of the second nine features left out
    # where they are nought (he farther than 8 from it), no list made.
    def go_sums(self, kind: Int, g: Int, him: Int, hway: Int, when: Int, red: Int, mut out: List[Float64], at: Int, mut fs: List[Float64]):
        var dx = Float64(self.ax[him] - self.ax[g]) * 0.1
        var dy = Float64(self.ay[him] - self.ay[g]) * 0.1
        fs[0] = dx
        fs[1] = dy
        fs[2] = 1.0 if hway == 0 else (-1.0 if hway == 2 else 0.0)
        fs[3] = 1.0 if hway == 1 else (-1.0 if hway == 3 else 0.0)
        fs[4] = Float64(self.ax[g]) * 0.1
        fs[5] = Float64(self.ay[g]) * 0.1
        fs[6] = 1.0
        fs[7] = 0.0
        fs[8] = 0.0
        if red >= 0 and red < len(self.ax):
            fs[7] = Float64(self.ax[red] - self.ax[g]) * 0.1
            fs[8] = Float64(self.ay[red] - self.ay[g]) * 0.1
        var sp = self.go_s[min(max(when, 0), 1023)]
        var base = kind * 76
        var s0 = 0.0
        var s1 = 0.0
        var s2 = 0.0
        var s3 = 0.0
        for q in range(9):
            s0 += self.go_w[base + q] * fs[q]
            s1 += self.go_w[base + 18 + q] * fs[q]
            s2 += self.go_w[base + 36 + q] * fs[q]
            s3 += self.go_w[base + 54 + q] * fs[q]
        if dx * dx + dy * dy <= 0.64:
            for q in range(9):
                s0 += self.go_w[base + 9 + q] * fs[q]
                s1 += self.go_w[base + 27 + q] * fs[q]
                s2 += self.go_w[base + 45 + q] * fs[q]
                s3 += self.go_w[base + 63 + q] * fs[q]
        out[at] = s0 + sp * s2
        out[at + 1] = s1 + sp * s3

    # go_ways into `p`, no list made.
    def go_ways_into(self, g: Int, dir: Int, tx: Float64, ty: Float64, kind: Int, mut p: List[Float64]):
        for act in range(4):
            p[act] = 0.0
        var back = (dir + 2) % 4 if dir >= 0 else -1
        var most = -1.0e30
        var any = False
        for act in range(4):
            if self.ways[4 * g + act] >= 0 and act != back:
                var sc = (tx if act == 0 else (ty if act == 1 else (-tx if act == 2 else -ty))) + self.go_w[kind * 76 + 72 + act]
                p[act] = sc
                most = max(most, sc)
                any = True
        if not any:
            if back >= 0 and self.ways[4 * g + back] >= 0:
                p[back] = 1.0
            return
        var sum = 0.0
        for act in range(4):
            if self.ways[4 * g + act] >= 0 and act != back:
                p[act] = exp(max(p[act] - most, -40.0))
                sum += p[act]
        var miss = (1.0 + Float64(self.go_n[kind] - self.go_y[kind])) / (2.0 + Float64(self.go_n[kind]))
        var open_ = 0
        for act in range(4):
            if p[act] > 0.0:
                open_ += 1
        for act in range(4):
            if p[act] > 0.0:
                p[act] = (1.0 - miss) * p[act] / sum + miss / Float64(open_)

    # flow_learnt for the steps ahead: the same numbers, a place's and a
    # kind's sums taken from `sc` where this step of his has made them.
    def flow_ahead(self, b: List[Float64], him: Int, hway: Int, when: Int, mut sc: Scratch) -> List[Float64]:
        var n = len(self.met)
        var kn = self.kinds
        var out = List[Float64](length=4 * kn * n, fill=0.0)
        var step = (self.tick + when - self.life + 800) % 8
        var red = -1
        if kn == 4:
            var most = 0.5
            for i in range(n):
                var m = b[16 * i] + b[16 * i + 4] + b[16 * i + 8] + b[16 * i + 12]
                if m > most:
                    most = m
                    red = i
        var base = -1
        var depth = when - self.life - 1
        var slot = (him * 5 + hway + 1) * (self.reach + 1) + depth
        if depth >= 0 and depth <= self.reach and hway >= -1 and hway < 4 and 2 * slot + 1 < len(sc.slots):
            if sc.slots[2 * slot] >= 0 and sc.slots[2 * slot + 1] == red:
                base = sc.slots[2 * slot]
            else:
                base = len(sc.sums)
                sc.sums.resize(base + 2 * kn * n, 1.0e300)
                sc.slots[2 * slot] = base
                sc.slots[2 * slot + 1] = red
        for kind in range(kn):
            var stay = self.stood[16 * kind + 2 * step] / (self.stood[16 * kind + 2 * step] + self.stood[16 * kind + 2 * step + 1])
            for i in range(n):
                var have = False
                var tx = 0.0
                var ty = 0.0
                for dir in range(4):
                    var w = b[4 * kn * i + kn * dir + kind]
                    if w < 1.0e-7:
                        continue
                    if not have:
                        have = True
                        if base >= 0:
                            var a = base + 2 * (kn * i + kind)
                            if sc.sums[a] == 1.0e300:
                                self.go_sums(kind, i, him, hway, when, red, sc.sums, a, sc.fs)
                            tx = sc.sums[a]
                            ty = sc.sums[a + 1]
                        else:
                            self.go_sums(kind, i, him, hway, when, red, sc.tmp, 0, sc.fs)
                            tx = sc.tmp[0]
                            ty = sc.tmp[1]
                    out[4 * kn * i + kn * dir + kind] += stay * w
                    self.go_ways_into(i, dir, tx, ty, kind, sc.p)
                    var gone = False
                    for act in range(4):
                        if sc.p[act] > 0.0:
                            out[4 * kn * self.ways[4 * i + act] + kn * act + kind] += (1.0 - stay) * w * sc.p[act]
                            gone = True
                    if not gone:
                        out[4 * kn * i + kn * dir + kind] += (1.0 - stay) * w
        return out^

    # The chances of the four ways from place `g` for a ghost come by
    # way `dir` (-1 not known), by what it makes for (go_for's two sums).
    def go_ways(self, g: Int, dir: Int, tx: Float64, ty: Float64, kind: Int) -> List[Float64]:
        var p = List[Float64](length=4, fill=0.0)
        var back = (dir + 2) % 4 if dir >= 0 else -1
        var most = -1.0e30
        var any = False
        for act in range(4):
            if self.ways[4 * g + act] >= 0 and act != back:
                var sc = (tx if act == 0 else (ty if act == 1 else (-tx if act == 2 else -ty))) + self.go_w[kind * 76 + 72 + act]
                p[act] = sc
                most = max(most, sc)
                any = True
        if not any:
            if back >= 0 and self.ways[4 * g + back] >= 0:
                p[back] = 1.0
            return p^
        var sum = 0.0
        for act in range(4):
            if self.ways[4 * g + act] >= 0 and act != back:
                p[act] = exp(max(p[act] - most, -40.0))
                sum += p[act]
        # (so much of the chance on any open way as the way said was not
        # the one taken: the sums grow, and a way said wrong is said
        # wrong at nearly one)
        var miss = (1.0 + Float64(self.go_n[kind] - self.go_y[kind])) / (2.0 + Float64(self.go_n[kind]))
        var open_ = 0
        for act in range(4):
            if p[act] > 0.0:
                open_ += 1
        for act in range(4):
            if p[act] > 0.0:
                p[act] = (1.0 - miss) * p[act] / sum + miss / Float64(open_)
        return p^

    def flow_learnt(self, b: List[Float64], him: Int, hway: Int, when: Int) -> List[Float64]:
        var n = len(self.met)
        var kn = self.kinds
        var out = List[Float64](length=4 * kn * n, fill=0.0)
        var step = (self.tick + when - self.life + 800) % 8
        # (where the red one is, if anywhere for the most part)
        var red = -1
        if kn == 4:
            var most = 0.5
            for i in range(n):
                var m = b[16 * i] + b[16 * i + 4] + b[16 * i + 8] + b[16 * i + 12]
                if m > most:
                    most = m
                    red = i
        for kind in range(kn):
            var stay = self.stood[16 * kind + 2 * step] / (self.stood[16 * kind + 2 * step] + self.stood[16 * kind + 2 * step + 1])
            for i in range(n):
                var f = List[Float64]()
                for dir in range(4):
                    var w = b[4 * kn * i + kn * dir + kind]
                    if w < 1.0e-7:
                        continue
                    if len(f) == 0:
                        f = self.go_for(kind, i, him, hway, when, red)
                    out[4 * kn * i + kn * dir + kind] += stay * w
                    var p = self.go_ways(i, dir, f[18], f[19], kind)
                    var gone = False
                    for act in range(4):
                        if p[act] > 0.0:
                            out[4 * kn * self.ways[4 * i + act] + kn * act + kind] += (1.0 - stay) * w * p[act]
                            gone = True
                    if not gone:
                        out[4 * kn * i + kn * dir + kind] += (1.0 - stay) * w
        return out^

    def flow(self, b: List[Float64], far: List[Int], when: Int = 0, him: Int = -1, hway: Int = -1) -> List[Float64]:
        if self.goes and him >= 0 and len(self.ax) == len(self.met):
            return self.flow_learnt(b, him, hway, when)
        var n = len(self.met)
        var kn = self.kinds
        var out = List[Float64](length=4 * kn * n, fill=0.0)
        # (with `timed`, how many of the ghosts seen came nearer by the
        # step of the life, 28 steps a part, and by near or far from him:
        # those counted there with 8 of all's; each kind its own counts)
        var part = min(max(when, 0) // 28, 39)
        for kind in range(kn):
            var all = self.mv_toward[kind] + self.mv_away[kind] + self.mv_stay[kind]
            var stay = self.mv_stay[kind] / all
            var mean = self.mv_toward[kind] / (self.mv_toward[kind] + self.mv_away[kind])
            var toward_near = mean
            var toward_far = mean
            if self.timed:
                var m = 160 * kind + 4 * part
                toward_near = (self.mv_by[m] + 8.0 * mean) / (self.mv_by[m] + self.mv_by[m + 1] + 8.0)
                toward_far = (self.mv_by[m + 2] + 8.0 * mean) / (self.mv_by[m + 2] + self.mv_by[m + 3] + 8.0)
            for i in range(n):
                var toward = toward_far if far[i] > 8 or far[i] < 0 else toward_near
                for dir in range(4):
                    var w = b[4 * kn * i + kn * dir + kind]
                    if w < 1.0e-7:
                        continue
                    var back = (dir + 2) % 4
                    var near = 0
                    var others = 0
                    for act in range(4):
                        var to = self.ways[4 * i + act]
                        if to >= 0 and not (self.headed and act == back):
                            if far[to] >= 0 and far[i] >= 0 and far[to] < far[i]:
                                near += 1
                            else:
                                others += 1
                    if near + others == 0:
                        var to = self.ways[4 * i + back]
                        if to >= 0:
                            out[4 * kn * i + kn * dir + kind] += stay * w
                            out[4 * kn * to + kn * back + kind] += (1.0 - stay) * w
                        else:
                            out[4 * kn * i + kn * dir + kind] += w
                        continue
                    out[4 * kn * i + kn * dir + kind] += stay * w
                    var go = (1.0 - stay) * w
                    var to_near = toward if others > 0 else 1.0
                    if near == 0:
                        to_near = 0.0
                    for act in range(4):
                        var to = self.ways[4 * i + act]
                        if to >= 0 and not (self.headed and act == back):
                            if far[to] >= 0 and far[i] >= 0 and far[to] < far[i]:
                                out[4 * kn * to + kn * act + kind] += go * to_near / Float64(near)
                            else:
                                out[4 * kn * to + kn * act + kind] += go * (1.0 - to_near) / Float64(others)
        return out^

    # Each place's steps from place `at` by the ways known (-1: none).
    # A measure: the ways left out as examples/analog/game.ent's second
    # layer leaves them out, in the weighing's place (predictor_fear). A
    # wave from the ghosts over the map's ways, either way: each place's
    # steps from the nearest place with `fear_least` of a ghost's weight
    # or more. A way into such a place or one next to it is left out
    # (held); and with the wave at his place within `fear` steps he is
    # afraid: every way to a place no further from it than his is left
    # out. With no way left, the open one furthest from it is taken.
    def wave_feared(mut self, b: List[Float64], here: Int):
        var n = len(self.met)
        var far = List[Int](length=n, fill=-1)
        var queue = List[Int]()
        if self.fear_true:
            # (a measure: the ghosts where they are, all of them, by
            # their columns and rows from him on the map as lay has it)
            if len(self.laid) == n and self.laid[here]:
                for g in range(4):
                    if self.fear_out[g] != 1:
                        self.fear_wx[g] = -1
                        self.fear_place[g] = -1
                        continue
                    var wx = (((self.ax[here] + self.fear_dx[g]) % 28) + 28) % 28
                    var wy = self.ay[here] + self.fear_dy[g]
                    var found = False
                    # (the way it last went: from where it was a step ago)
                    var ox = self.fear_wx[g]
                    var oy = self.fear_wy[g]
                    if ox >= 0 and (wx != ox or wy != oy):
                        var sx = (((wx - ox) % 28) + 28) % 28
                        if wy == oy and sx == 1:
                            self.fear_dir[g] = 0
                        elif wy == oy and sx == 27:
                            self.fear_dir[g] = 2
                        elif wx == ox and wy == oy + 1:
                            self.fear_dir[g] = 1
                        elif wx == ox and wy == oy - 1:
                            self.fear_dir[g] = 3
                        else:
                            self.fear_dir[g] = -1
                    self.fear_wx[g] = wx
                    self.fear_wy[g] = wy
                    self.fear_place[g] = -1
                    for j in range(n):
                        if self.laid[j] and self.ax[j] == wx and self.ay[j] == wy:
                            found = True
                            self.fear_place[g] = j
                            if j != here and far[j] < 0:
                                far[j] = 0
                                queue.append(j)
                            break
                    if not found:
                        self.fear_lost += 1
        else:
            for i in range(n):
                if i != here and self.on(b, i) >= self.fear_least:
                    far[i] = 0
                    queue.append(i)
        if len(queue) == 0 and not self.fear_dots:
            return
        var back = List[Int](length=4 * n, fill=-1)
        for i in range(n):
            for act in range(4):
                var to = self.ways[4 * i + act]
                if to >= 0 and to != i and self.ways[4 * to + (act + 2) % 4] != i:
                    back[4 * to + (act + 2) % 4] = i
        var next = 0
        while next < len(queue):
            var i = queue[next]
            next += 1
            for act in range(4):
                for both in range(2):
                    var to = self.ways[4 * i + act] if both == 0 else back[4 * i + act]
                    if to >= 0 and far[to] < 0:
                        far[to] = far[i] + 1
                        queue.append(to)
        self.most1 = 1.0
        self.fear_steps += 1
        if self.fear_dots:
            # (a measure, the circuit game's rule whole: the nearest
            # place he has not been at, or way not gone, over the ways
            # that keep two steps off every ghost; its first step is
            # his, every step. With none, the open way furthest off.)
            var first = List[Int](length=n, fill=-1)
            var q = List[Int]()
            q.append(here)
            first[here] = 4
            var at = 0
            var way = -1
            var edge = -1
            var kn = self.kinds
            var pred = self.fear_pred and self.goes and len(self.ax) == n
            # (the ghosts a step on and a step on, as their ways were
            # learnt: a place he comes to at step t is left out where a
            # ghost's weight there before or after its step t is
            # `fear_least` or more; `fear` steps ahead, no further)
            var ahead = List[List[Float64]]()
            var deep = List[Int](length=n, fill=0)
            if pred:
                var w = List[Float64](length=4 * kn * n, fill=0.0)
                for g in range(4):
                    var j = self.fear_place[g]
                    if j < 0:
                        continue
                    var kind = g if g < kn else 0
                    if self.fear_dir[g] >= 0:
                        w[4 * kn * j + kn * self.fear_dir[g] + kind] += 1.0
                    else:
                        for dir in range(4):
                            w[4 * kn * j + kn * dir + kind] += 0.25
                var sc = Scratch(5 * n * (self.reach + 1))
                ahead.append(w.copy())
                for t in range(self.fear):
                    var nw = self.flow_ahead(ahead[t], here, -1, self.life + t + 1, sc)
                    ahead.append(nw^)
            while at < len(q) and way < 0:
                var i = q[at]
                at += 1
                for act in range(4):
                    var to = self.ways[4 * i + act]
                    if to == -1 and edge < 0 and not self.shut[4 * i + act]:
                        edge = act if i == here else first[i]
                    if to < 0 or first[to] >= 0:
                        continue
                    if pred:
                        var t = deep[i] + 1
                        if t <= self.fear and self.on(ahead[t - 1], to) + self.on(ahead[t], to) >= self.fear_least:
                            continue
                        deep[to] = t
                    elif far[to] >= 0 and far[to] <= 1:
                        continue
                    first[to] = act if i == here else first[i]
                    if not self.met[to]:
                        way = first[to]
                        break
                    q.append(to)
            if way < 0:
                way = edge
            if way < 0:
                self.fear_must += 1
                for act in range(4):
                    var to = self.ways[4 * here + act]
                    if to < 0 or to == here:
                        continue
                    if way < 0:
                        way = act
                    elif pred:
                        var was = self.ways[4 * here + way]
                        if self.on(ahead[0], to) + self.on(ahead[1], to) < self.on(ahead[0], was) + self.on(ahead[1], was):
                            way = act
                    elif far[to] > far[self.ways[4 * here + way]]:
                        way = act
            if way >= 0:
                self.must = way
            return
        var afraid = far[here] >= 0 and far[here] <= self.fear
        if afraid:
            self.fear_afraid += 1
        var best = -1
        var open = 0
        for act in range(4):
            var to = self.ways[4 * here + act]
            if to < 0 or to == here:
                continue
            open += 1
            if best < 0 or far[to] > far[self.ways[4 * here + best]]:
                best = act
            if far[to] >= 0 and (far[to] <= 1 or (afraid and far[to] <= far[here])):
                self.ghost_bar |= 1 << act
                open -= 1
        if open == 0 and best >= 0:
            self.must = best
            self.fear_must += 1

    def steps_from(self, at: Int) -> List[Int]:
        var far = List[Int](length=len(self.met), fill=-1)
        var queue = List[Int]()
        queue.append(at)
        far[at] = 0
        var next = 0
        while next < len(queue):
            var i = queue[next]
            next += 1
            for act in range(4):
                var to = self.ways[4 * i + act]
                if to >= 0 and far[to] < 0:
                    far[to] = far[i] + 1
                    queue.append(to)
        return far^

    # The most he lives `left` steps on with, from place `at` and the
    # ghosts' weights `b`, over the ways the map knows: a step's chance
    # of meeting one is its weight where he comes to, before and after
    # the ghosts' step (they go as flow has them, he where he then is).
    def lives_on(self, at: Int, b: List[Float64], left: Int, mut sc: Scratch) -> Float64:
        if left == 0:
            return 1.0
        var best = -1.0
        for act in range(4):
            var to = self.ways[4 * at + act]
            if to < 0:
                continue
            var nb: List[Float64]
            if self.goes and len(self.ax) == len(self.met):
                nb = self.flow_ahead(b, to, act, self.life + self.reach - left + 1, sc)
            else:
                nb = self.flow(b, self.steps_from(to), self.life + self.reach - left + (1 if self.goes else 0), to, act)
            var meet = min(1.0, self.on(b, to) + self.on(nb, to))
            var v = 1.0 - meet
            if v > 0.02 and v > best:
                for q in range(4 * self.kinds):
                    nb[4 * self.kinds * to + q] = 0.0
                v *= self.lives_on(to, nb, left - 1, sc)
            if v > best:
                best = v
        return best if best >= 0.0 else 1.0

    def see_code(self) -> Int:
        if self.see_side > 0:
            return (1 << 30) + self.see_side // 2
        return self.see_channel + 256 * self.see_chans + 65536 * self.see_kinds

    # The see head's rows, and the tiles of his sight.
    def see_rows(self, inputs: Int) -> Int:
        if self.see_side > 0:
            return 8 * self.see_side
        return max(inputs // self.see_chans * self.see_kinds, 1)

    def see_tiles(self) -> Int:
        if self.see_side > 0:
            return self.see_side * self.see_side
        return len(self.sw) // (self.d + 1) // max(self.see_kinds, 1)

    # The ghosts on the map, a step: from place `here` the places at each
    # tile of his sight (by the ways taken from here), each place's steps
    # from him, what was said to come scored against what is seen, how
    # the ghosts seen moved, the weights a step on and those in sight as
    # the see head says, and what is to come for 8 steps.
    def ghosts_step(mut self, z: List[Float64], at: Int, here: Int):
        var d = self.d
        var n = len(self.met)
        var rows = max(self.see_kinds, 1)
        var tiles = self.see_tiles()
        var side = 1
        while side * side < tiles:
            side += 1
        if tiles == 0 or side * side != tiles:
            return
        var mid = side // 2
        while len(self.belief) < 4 * self.kinds * n:
            self.belief.append(0.0)
        # The places by where they lie from him, and their steps from him.
        var far = List[Int](length=n, fill=-1)
        var px = List[Int](length=n, fill=0)
        var py = List[Int](length=n, fill=0)
        var spot = List[Int](length=tiles, fill=-1)
        var queue = List[Int]()
        queue.append(here)
        far[here] = 0
        spot[mid * side + mid] = here
        var next = 0
        while next < len(queue):
            var i = queue[next]
            next += 1
            for act in range(4):
                var to = self.ways[4 * i + act]
                if to < 0 or far[to] >= 0:
                    continue
                far[to] = far[i] + 1
                px[to] = px[i] + (1 if act == 0 else (-1 if act == 2 else 0))
                py[to] = py[i] + (1 if act == 1 else (-1 if act == 3 else 0))
                queue.append(to)
                var x = px[to] + mid
                var y = py[to] + mid
                # (the tunnel takes him across: only places their steps
                # away at the least are where they are said to lie)
                if (x >= 0 and x < side and y >= 0 and y < side and spot[y * side + x] < 0
                        and abs(px[to]) + abs(py[to]) <= far[to]):
                    spot[y * side + x] = to
        # (a tile the ways taken from here gave no place: the place that
        # lies there by the columns and rows, if one does; counted, with
        # the ghosts in sight on tiles without a place before and after,
        # and the ways whose ends do not lie a step apart)
        if self.sure and self.goes:
            self.lay()
            var crooked = 0
            for i in range(n):
                for act in range(4):
                    var to = self.ways[4 * i + act]
                    if to >= 0 and self.laid[i] and self.laid[to]:
                        var ex = (((self.ax[to] - self.ax[i]) % 28) + 28) % 28
                        var wx = 1 if act == 0 else (27 if act == 2 else 0)
                        var wy = 1 if act == 1 else (-1 if act == 3 else 0)
                        if ex != wx or self.ay[to] - self.ay[i] != wy:
                            crooked += 1
            self.crooked = crooked
            for t in range(tiles):
                if len(self.truth) == tiles and self.truth[t] != 0:
                    self.blind_n += 1
                    if spot[t] < 0:
                        self.blind_y += 1
                if spot[t] < 0 and self.laid[here]:
                    var wx = (((self.ax[here] + t % side - mid) % 28) + 28) % 28
                    var wy = self.ay[here] + t // side - mid
                    for j in range(n):
                        if self.laid[j] and self.ax[j] == wx and self.ay[j] == wy:
                            spot[t] = j
                            if far[j] < 0:
                                far[j] = abs(t % side - mid) + abs(t // side - mid)
                            break
                if len(self.truth) == tiles and self.truth[t] != 0 and spot[t] < 0:
                    self.blind_z += 1
        # What the see head says of the tiles (the odds moved by `shift`).
        # (`sight`: the kinds on a tile, as they are, or with `eyes` as
        # the head's rows a colour say: a colour on the tile its row says
        # the likeliest, if a half or more; counted against what is)
        var seen = List[Float64](length=tiles, fill=0.0)
        var sight = List[Int](length=tiles, fill=0)
        var doubt = List[Bool](length=4, fill=False)
        if len(self.truth) == tiles:
            sight = self.truth.copy()
        if rows == 1:
            for t in range(tiles):
                var base = t * (d + 1)
                var logit = self.sw[base + d] - log(self.see_up) + self.ghost_shift
                for q in range(self.place, d):
                    logit += self.sw[base + q] * z[at + q]
                seen[t] = 1.0 / (1.0 + exp(-logit))
        else:
            var said = List[Int](length=tiles, fill=0)
            for kind in range(rows):
                var best = -1
                var most = 0.0
                if self.see_side > 0:
                    # (the column and the row said the likeliest)
                    var cell = [0, 0]
                    most = 1.0
                    for axis in range(2):
                        var top = -1.0e30
                        for j in range(side):
                            var base = ((kind * 2 + axis) * side + j) * (d + 1)
                            var logit = self.sw[base + d]
                            for q in range(self.place, d):
                                logit += self.sw[base + q] * z[at + q]
                            if logit > top:
                                top = logit
                                cell[axis] = j
                        most = min(most, 1.0 / (1.0 + exp(-top)))
                    best = cell[1] * side + cell[0]
                    seen[best] = max(seen[best], most)
                for t in range(tiles if self.see_side == 0 else 0):
                    var base = (t * rows + kind) * (d + 1)
                    # (as the head was trained, a tile with the bit
                    # counting `see_up` times: a half is then even)
                    var logit = self.sw[base + d]
                    for q in range(self.place, d):
                        logit += self.sw[base + q] * z[at + q]
                    var p = 1.0 / (1.0 + exp(-logit))
                    seen[t] = max(seen[t], p)
                    if p > most:
                        most = p
                        best = t
                if most >= 0.5 and best != mid * side + mid:
                    said[best] |= 1 << kind
                else:
                    best = -1
                if len(self.truth) == tiles and kind < 4:
                    var real = -1
                    for t in range(tiles):
                        if ((self.truth[t] >> kind) & 1) != 0:
                            real = t
                    var what = 4
                    if real >= 0:
                        what = 0 if best == real else (1 if best >= 0 else 2)
                        if best >= 0 and best != real and abs(best % side - real % side) + abs(best // side - real // side) == 1:
                            self.eye_n[20 + kind] += 1.0
                    elif best >= 0:
                        what = 3
                    self.eye_n[5 * kind + what] += 1.0
            if self.eyes:
                # (`steady`: a colour's ghost seen a step ago is now on
                # that place or one a way leads to from it, or was at the
                # edge of his sight and is gone; said elsewhere, or not
                # said with its place well in his sight, the head is not
                # believed of it this step, the weight left as it went;
                # the step after it is taken as said: counted 24 to 31)
                if self.steady and self.goes and rows == 4:
                    for kind in range(4):
                        var g = self.k_at[kind]
                        if g < 0 or 4 * g + 3 >= len(self.ways):
                            continue
                        var now = -1
                        var was = -1
                        for t in range(tiles):
                            if ((said[t] >> kind) & 1) != 0:
                                now = t
                            if spot[t] == g:
                                was = t
                        if now >= 0:
                            var s = spot[now]
                            var can = s == g
                            for act in range(4):
                                if self.ways[4 * g + act] == s:
                                    can = True
                            if was >= 0 and abs(now % side - was % side) + abs(now // side - was // side) <= 1:
                                can = True
                            if not can and s >= 0:
                                doubt[kind] = True
                                said[now] &= ~(1 << kind)
                                self.eye_n[24 + kind] += 1.0
                        elif was >= 0 and was % side >= 1 and was % side < side - 1 and was // side >= 1 and was // side < side - 1 and was != mid * side + mid:
                            doubt[kind] = True
                            self.eye_n[28 + kind] += 1.0
                sight = said.copy()
        if self.eyes and rows > 1:
            for t in range(tiles):
                seen[t] = 1.0 if sight[t] != 0 else 0.0
        elif self.sighted and len(self.truth) == tiles:
            for t in range(tiles):
                seen[t] = 1.0 if self.truth[t] != 0 else 0.0
        # What was said of now, 0, 1, 2, 4 and 8 steps ago, against the
        # ghosts in sight (told by predictor_truth).
        # (what was said before goes on a step with him where he is now:
        # said of the way he took, as a way's risk is to be)
        for k in range(len(self.snaps)):
            while len(self.snaps[k]) < 4 * self.kinds * n:
                self.snaps[k].append(0.0)
            self.snaps[k] = self.flow(self.snaps[k], far, self.life, here, self.head_way)
        if len(self.truth) == tiles:
            var steps = [0, 1, 2, 4, 8]
            for k in range(5):
                var ago = steps[k]
                if ago > 0 and len(self.snaps) < ago:
                    continue
                for t in range(tiles):
                    var i = spot[t]
                    if i < 0 or t == mid * side + mid:
                        continue
                    var said = seen[t]
                    if ago > 0:
                        said = self.on(self.snaps[len(self.snaps) - ago], i)
                    var bucket = 0 if said < 0.01 else (1 if said < 0.05 else (2 if said < 0.2 else (3 if said < 0.5 else 4)))
                    self.cal_n[5 * k + bucket] += 1
                    self.cal_p[5 * k + bucket] += said
                    if self.truth[t] != 0:
                        self.cal_y[5 * k + bucket] += 1
        # How the ghosts seen moved: one seen now (a half or more) next
        # to or on a place one was seen at a step ago.
        var now_seen = List[Int]()
        var now_kind = List[Int]()
        for t in range(tiles):
            if spot[t] >= 0 and seen[t] >= 0.5:
                for kind in range(self.kinds):
                    if self.kinds == 1 or ((sight[t] >> kind) & 1) != 0:
                        now_seen.append(spot[t])
                        now_kind.append(kind)
        for a in range(len(now_seen)):
            var s = now_seen[a]
            var kind = now_kind[a]
            for b in range(len(self.was_seen)):
                var g = self.was_seen[b]
                if g >= len(self.was_far) or s >= len(self.was_far) or self.was_kind[b] != kind:
                    continue
                if g == s:
                    self.mv_stay[kind] += 1.0
                    break
                var next_to = False
                for act in range(4):
                    if self.ways[4 * g + act] == s:
                        next_to = True
                if next_to:
                    var m = 160 * kind + 4 * min(self.life // 28, 39)
                    if self.was_far[s] >= 0 and self.was_far[g] >= 0 and self.was_far[s] < self.was_far[g]:
                        self.mv_toward[kind] += 1.0
                        self.mv_by[m + (2 if self.was_far[g] > 8 else 0)] += 1.0
                    else:
                        self.mv_away[kind] += 1.0
                        self.mv_by[m + (3 if self.was_far[g] > 8 else 1)] += 1.0
                    break
        self.was_seen = now_seen.copy()
        self.was_kind = now_kind.copy()
        # Where each kind's ghost went, learned: seen a step ago and now,
        # the way it took against the chances said of the ways (he where
        # he is now, as the ghosts go after him).
        var k_now = List[Int](length=4, fill=-1)
        if self.goes:
            self.lay()
            for a in range(len(now_seen)):
                k_now[now_kind[a]] = now_seen[a]
            for kind in range(self.kinds):
                var g = self.k_at[kind]
                var s = k_now[kind]
                if g < 0 or s < 0 or g >= len(self.ax):
                    self.k_dir[kind] = -1
                    continue
                var step = self.tick % 8
                if s == g:
                    self.stood[16 * kind + 2 * step] += 1.0
                    continue
                var took = -1
                for act in range(4):
                    if self.ways[4 * g + act] == s:
                        took = act
                # (two places of one tile: by where they lie)
                var ox = self.ax[s] - self.ax[g]
                var oy = self.ay[s] - self.ay[g]
                if took < 0 and abs(ox) + abs(oy) == 1:
                    took = 0 if ox == 1 else (2 if ox == -1 else (1 if oy == 1 else 3))
                    if self.ways[4 * g + took] < 0:
                        took = -1
                if took < 0:
                    self.k_dir[kind] = -1
                    continue
                self.stood[16 * kind + 2 * step + 1] += 1.0
                var f = self.go_for(kind, g, here, self.head_way, self.life + 1, self.k_at[0] if self.kinds == 4 else -1)
                var p = self.go_ways(g, self.k_dir[kind], f[18], f[19], kind)
                var open_ = 0
                var said = -1
                for act in range(4):
                    if p[act] > 0.0:
                        open_ += 1
                        if said < 0 or p[act] > p[said]:
                            said = act
                if open_ >= 2 and p[took] > 0.0 and self.k_dir[kind] < 0:
                    self.go_blind += 1
                if open_ >= 2 and p[took] > 0.0:
                    self.go_n[kind] += 1
                    self.go_p[kind] += p[took]
                    self.go_c[3 * kind + 2] += log(max(p[took], 1.0e-9))
                    if said == took:
                        self.go_y[kind] += 1
                    if self.life >= 56 and self.life < 196:
                        self.go_c[3 * kind] += 1.0
                        if said == took:
                            self.go_c[3 * kind + 1] += 1.0
                    var mask = 0
                    for act in range(4):
                        if p[act] > 0.0:
                            mask |= 1 << act
                    var at = min(max(self.life + 1, 0), 1023)
                    self.go_learn(kind, f, mask, took, at, 0.1)
                    # (kept, to be gone over again between lives)
                    if self.k_dir[kind] >= 0:
                        if len(self.rp_i) < 4 * 40000:
                            for q in range(18):
                                self.rp_f.append(f[q])
                            self.rp_i.append(kind)
                            self.rp_i.append(mask)
                            self.rp_i.append(took)
                            self.rp_i.append(at)
                        else:
                            var slot = self.rp_next % 40000
                            for q in range(18):
                                self.rp_f[18 * slot + q] = f[q]
                            self.rp_i[4 * slot] = kind
                            self.rp_i[4 * slot + 1] = mask
                            self.rp_i[4 * slot + 2] = took
                            self.rp_i[4 * slot + 3] = at
                        self.rp_next += 1
                        if self.life >= 56 and self.life < 196:
                            self.go_k[2 * kind] += 1
                            if said == took:
                                self.go_k[2 * kind + 1] += 1
                self.k_dir[kind] = took
            for kind in range(4):
                self.k_at[kind] = k_now[kind]
        self.life += 1
        self.was_far = far.copy()
        # A step on, and the places in sight as seen.
        var b = self.flow(self.belief, far, self.life, here, self.head_way)
        for t in range(tiles):
            if spot[t] >= 0:
                # (the weight seen, by the ways it was thought to have
                # come and a little by any)
                var i = spot[t]
                var kn = self.kinds
                for kind in range(kn):
                    if kind < 4 and doubt[kind]:
                        continue
                    var had = 0.04
                    for q in range(4):
                        had += b[4 * kn * i + kn * q + kind]
                    var sees = seen[t]
                    if kn > 1:
                        sees = 1.0 if ((sight[t] >> kind) & 1) != 0 else 0.0
                    for q in range(4):
                        b[4 * kn * i + kn * q + kind] = sees * (b[4 * kn * i + kn * q + kind] + 0.01) / had
        # (a kind's ghost seen to come by a way has that way)
        if self.goes and self.kinds > 1:
            for kind in range(self.kinds):
                var i = k_now[kind]
                if i >= 0 and self.k_dir[kind] >= 0:
                    for q in range(4):
                        b[4 * self.kinds * i + self.kinds * q + kind] = 1.0 if q == self.k_dir[kind] else 0.0
        for q in range(4 * self.kinds):
            b[4 * self.kinds * here + q] = 0.0
        self.belief = b.copy()
        # What is to come, 8 steps (he taken to stay where he is).
        var fore = List[Float64]()
        for i in range(n):
            fore.append(self.on(b, i))
        var cur = b.copy()
        for _ in range(8):
            cur = self.flow(cur, far, self.life, here, self.head_way)
            for i in range(n):
                fore.append(self.on(cur, i))
        self.snaps.append(b.copy())
        if len(self.snaps) > 8:
            _ = self.snaps.pop(0)
        # The four ways' risk of the next step: a ghost where the way
        # leads now or a step on.
        # The ways to leave out: those he lives `ahead` steps on with
        # less than `keep` of the best way's chance, a ghost's weight
        # being within reach.
        self.ghost_bar = 0
        self.most1 = -1.0
        self.spot1 = spot.copy()
        self.close1 = -1.0
        self.must = -1
        for act in range(4):
            self.live1[act] = -1.0
        for act in range(4):
            var to = self.ways[4 * here + act]
            self.open1[act] = to >= 0
            if to < 0:
                to = here
            self.risk1[act] = fore[to] + fore[n + to]
        if self.fear > 0:
            self.wave_feared(b, here)
            return
        var live = List[Float64](length=4, fill=-1.0)
        var weighed = False
        if self.keep > 0.0:
            var close = 0.0
            for i in range(n):
                if far[i] >= 0 and far[i] <= self.reach + 2:
                    close += self.on(b, i)
            self.close1 = close
            if close > 0.02:
                # (the program's to weigh, on its threads: stopped here,
                # ghosts_tail goes on with what it says)
                if self.ext and self.goes and len(self.ax) == len(self.met) and n <= 384 and self.reach <= 12:
                    self.pending = True
                    return
                var sc = Scratch(5 * n * (self.reach + 1))
                for act in range(4):
                    var to = self.ways[4 * here + act]
                    # (a way not known open is weighed as staying here:
                    # a wall leaves him standing)
                    if to < 0:
                        to = here
                    var nb: List[Float64]
                    if self.goes and len(self.ax) == len(self.met):
                        nb = self.flow_ahead(b, to, act, self.life + 1, sc)
                    else:
                        nb = self.flow(b, self.steps_from(to), self.life + (1 if self.goes else 0), to, act)
                    var meet = min(1.0, self.on(b, to) + self.on(nb, to))
                    for q in range(4 * self.kinds):
                        nb[4 * self.kinds * to + q] = 0.0
                    live[act] = (1.0 - meet) * self.lives_on(to, nb, self.reach - 1, sc)
                weighed = True
        self.ghosts_tail(here, live, weighed)

    # What ghosts_step does with the four ways' chances to live the steps
    # ahead (`weighed`: they were weighed): the ways to leave out, the one
    # to take where all are left out, and what was said `reach` steps ago.
    def ghosts_tail(mut self, here: Int, live: List[Float64], weighed: Bool):
        if weighed:
            var most = 0.0
            for act in range(4):
                most = max(most, live[act])
            self.steered += 1
            self.most1 = most
            for act in range(4):
                self.live1[act] = live[act]
            for act in range(4):
                if live[act] >= 0.0 and live[act] < self.keep * most:
                    self.ghost_bar |= 1 << act
                    self.steer_out += 1
            if self.sure:
                var any = False
                var top = 0
                for act in range(4):
                    if self.ways[4 * here + act] >= 0 and ((self.ghost_bar >> act) & 1) == 0:
                        any = True
                    if live[act] > live[top]:
                        top = act
                if not any:
                    self.must = top
        # (what was said `reach` steps ago he has lived through)
        if len(self.live_q) >= self.reach:
            var was = self.live_q.pop(0)
            if was >= 0.0:
                var k = 0 if was < 0.2 else (1 if was < 0.5 else (2 if was < 0.8 else (3 if was < 0.95 else 4)))
                self.surv_n[k] += 1
                self.surv_y[k] += 1
        self.live_q.append(self.most1)

    # The map's place the latent at `at` of `z` is (the nearest within a
    # two hundredth of near2: a tile's latents are the same to the last
    # digit in the place's dimensions, two tiles' are 0.02 of near2 apart
    # at the least), made if there is none and `make`.
    def spot_of(mut self, z: List[Float64], at: Int, make: Bool) -> Int:
        var d = self.d
        var pd = self.place if self.place > 0 else d
        var best = -1
        var least = 0.005 * self.near2
        for i in range(len(self.met)):
            var s = 0.0
            for k in range(pd):
                var x = self.spots[i * d + k] - z[at + k]
                s += x * x
                if s >= least:
                    break
            if s < least:
                least = s
                best = i
        if best < 0 and make:
            best = len(self.met)
            for k in range(d):
                self.spots.append(z[at + k])
            for _ in range(4):
                self.ways.append(-1)
                self.shut.append(False)
            self.met.append(False)
        return best

    # The first way of the shortest the map knows from place `here` to a
    # place not been at in this life; if there is none, to the nearest
    # place with a way not known, or that way itself (-1: none).
    # With a file `routes.on` where the program runs, every 25th asking
    # of route is written to routes.txt (400 at most), a line each: the
    # place he is at, the way said, how many places, each place's four
    # ways (-3: not known and shut for this life) and whether he has
    # been at it. For the ways a circuit's wave says, set beside these.
    # For a talk's pages: with a file `talk.on` where the program runs,
    # each step he plans goes to talk.txt: `S` the life's step, his place
    # on the map, the places, whether he has been at each in this life,
    # and his latent in thousandths; before it, when the places are more
    # or every 100th step, `L` the map: each place's column and row as
    # lay has them (or -99) and its four ways.
    def talk_said(mut self, w: List[Float64], at: Int):
        if self.talk < 0:
            self.talk = 1 if Path("talk.on").exists() else 0
        if self.talk == 0:
            return
        var n = len(self.met)
        var here = self.spot_of(w, at, False)
        var line = String("")
        self.talk_steps += 1
        if n != self.talk_n or self.talk_steps % 100 == 0:
            self.talk_n = n
            var laid = len(self.ax) == n and len(self.laid) == n
            line += "L " + String(n) + " " + String(self.place)
            for i in range(n):
                if laid and self.laid[i]:
                    line += " " + String(self.ax[i]) + " " + String(self.ay[i])
                else:
                    line += " -99 -99"
                for act in range(4):
                    line += " " + String(self.ways[4 * i + act])
            line += "\n"
        line += "S " + String(self.life) + " " + String(here) + " " + String(n) + " "
        for i in range(n):
            line += "1" if self.met[i] else "0"
        for k in range(self.d):
            line += " " + String(Int(w[at + k] * 1000.0))
        line += "\n"
        try:
            with open("talk.txt", "a") as f:
                f.write(line)
        except e:
            self.talk = 0

    def route_said(mut self, here: Int, first: Int):
        if self.route_log < 0:
            self.route_log = 1 if Path("routes.on").exists() else 0
        if self.route_log == 0:
            return
        self.route_calls += 1
        if self.route_calls % 25 != 0 or self.route_calls > 10000:
            return
        var n = len(self.met)
        var line = String(here) + " " + String(first) + " " + String(n)
        for i in range(4 * n):
            var to = self.ways[i]
            if to == -1 and self.shut[i]:
                to = -3
            line += " " + String(to)
        for i in range(n):
            line += " 1" if self.met[i] else " 0"
        line += "\n"
        try:
            with open("routes.txt", "a") as f:
                f.write(line)
        except e:
            self.route_log = 0

    def route(self, here: Int) -> Int:
        var n = len(self.met)
        var first = List[Int](length=n, fill=-1)
        var queue = List[Int]()
        queue.append(here)
        first[here] = 4
        var next = 0
        var edge = -1
        while next < len(queue):
            var at = queue[next]
            next += 1
            for act in range(4):
                var to = self.ways[4 * at + act]
                if to == -1 and edge < 0 and not self.shut[4 * at + act]:
                    edge = act if at == here else first[at]
                if to < 0 or first[to] >= 0:
                    continue
                first[to] = act if at == here else first[at]
                if not self.met[to]:
                    return first[to]
                queue.append(to)
        return edge

    def plan(mut self, window: List[Float64], goal: List[Float64], horizon: Int) -> Int:
        var near = self.near_tiles()
        var fleeing = self.flee > 0.0 and len(near) > 0
        var d = self.d
        var span = self.hist * d
        var by_head = self.learnt and self.head.ready
        var avoiding = self.avoid > 0.0 and self.near2 > 0.0 and len(self.seen) > 0
        var goal_at = List[Float64](length=self.head.e, fill=0.0)
        var next_at = List[Float64](length=self.head.e, fill=0.0)
        if by_head:
            self.head.embed(goal, 0, goal_at)
        var windows = window.copy()
        var costs: List[Float64] = [0.0]
        var firsts: List[Int] = [0]
        var nodes = 1
        var next = List[Float64](length=d, fill=0.0)
        # (with a carried state a node has its own: its parent's, a step
        # on by the latent guessed for it)
        var S = self.st
        var states = self.live.copy()
        var none = List[Float64]()
        # (a spiking predictor's carried state a node, as his own's)
        var P = 2 * self.spike if (self.spike > 0 and self.sp_carry) else 0
        var sp_states = List[Float64](length=P, fill=0.0)
        for j in range(P):
            sp_states[j] = self.sp_live[j]
        for level in range(horizon):
            var wider_states = List[Float64](length=nodes * 4 * S, fill=0.0)
            var wider_sp = List[Float64](length=nodes * 4 * P, fill=0.0)
            var wider = List[Float64](length=nodes * 4 * span, fill=0.0)
            var wider_costs = List[Float64](length=nodes * 4, fill=0.0)
            var wider_firsts = List[Int](length=nodes * 4, fill=0)
            for node in range(nodes):
                for act in range(ACTIONS):
                    var child = node * 4 + act
                    for j in range(S):
                        self.sg[j] = states[node * S + j]
                    for j in range(P):
                        self.sp_from[j] = sp_states[node * P + j]
                    self.guess(windows, node * span, act, next)
                    for j in range(P):
                        wider_sp[child * P + j] = self.sp_to[j]
                    if S > 0 and level < horizon - 1 and not self.rested and (self.spike == 0 or self.mix != 0):
                        for j in range(S):
                            self.hp[j] = states[node * S + j]
                        self.gru_step(next, 0, wider_states, child * S, none, -1)
                    var to = child * span
                    for j in range(span - d):
                        wider[to + j] = windows[node * span + d + j]
                    var far = 0.0
                    for k in range(d):
                        wider[to + span - d + k] = next[k]
                        var e = next[k] - goal[k]
                        far += e * e
                    if by_head:
                        self.head.embed(next, 0, next_at)
                        far = 1.0e-8
                        for k in range(self.head.e):
                            var e = next_at[k] - goal_at[k]
                            far += e * e
                        far = sqrt(far)
                    if self.lives > 0:
                        # No goal: the step's gain read from the latent
                        # it is taken from, and after the last what
                        # lies ahead of the guess.
                        far = -(self.gamma ** Float64(level)) * self.gain(
                            windows, node * span + span - d, act)
                        if level == 0 and self.toward > 0.0:
                            far -= self.toward * self.said(windows, node * span + span - d, 6, act)
                        if level == horizon - 1:
                            far -= (self.gamma ** Float64(horizon)) * self.worth_most(next, 0)
                    if avoiding:
                        # Each time he was at a place the guess is near
                        # costs `avoid` steps (of the head's, or of the
                        # latent's squared).
                        var times = 0
                        for p in range(len(self.seen) // d):
                            var s = 0.0
                            for k in range(self.place if self.place > 0 else d):
                                var e = next[k] - self.seen[p * d + k]
                                s += e * e
                            if s < self.near2:
                                times += 1
                        self.hits += times
                        var unit_ = 1.0 if (by_head or self.lives > 0) else self.step2
                        far += self.avoid * unit_ * Float64(times)
                    if fleeing:
                        var fear = self.dread(next, near)
                        self.feared += fear
                        far += self.flee * (1.0 if by_head else self.step2) * fear
                    wider_costs[child] = costs[node] + far
                    wider_firsts[child] = act if level == 0 else firsts[node]
            windows = wider^
            states = wider_states^
            sp_states = wider_sp^
            costs = wider_costs^
            firsts = wider_firsts^
            nodes *= 4
        var best = -1
        for node in range(nodes):
            if ((self.barred >> firsts[node]) & 1) != 0:
                continue
            if best < 0 or costs[node] + self.lean[firsts[node]] < costs[best] + self.lean[firsts[best]]:
                best = node
        if best < 0:
            best = 0
        self.parts[0] = costs[best]
        return firsts[best]

    # One continuous sequence's frames guessed `horizon` steps on with the
    # actions taken: the mean squared distance of the guess to the frame
    # there (returned), and of the frame now to it (parts 0, the guess of
    # no change); and how often the action taken first, the rest as taken,
    # guesses nearest to it of the four, for an action across (parts 1)
    # and up or down (parts 2). Ties (actions with the same guess) count as
    # a share.
    def drift(mut self, z: List[Float64], a: List[Int], horizon: Int) -> Float64:
        var d = self.d
        var span = self.hist * d
        var n = len(a)
        var err = 0.0
        var still = 0.0
        var count = 0
        var right_across = 0.0
        var right_up = 0.0
        var n_across = 0
        var n_up = 0
        var window = List[Float64](length=span, fill=0.0)
        var next = List[Float64](length=d, fill=0.0)
        var far = List[Float64](length=ACTIONS, fill=0.0)
        # (with a carried state: the frames' own up to t, then a step on
        # by each guess)
        var S = self.st
        var hs = self.roll(z, a) if S > 0 else List[Float64]()
        var after = List[Float64](length=S, fill=0.0)
        var none = List[Float64]()
        for t in range(self.hist - 1, n - horizon):
            var target = (t + horizon) * d
            for first in range(ACTIONS):
                for j in range(span):
                    window[j] = z[(t - self.hist + 1) * d + j]
                for j in range(S):
                    self.sg[j] = hs[t * S + j]
                for k in range(horizon):
                    var act = first if k == 0 else a[t + k] & 3
                    self.guess(window, 0, act, next)
                    if S > 0 and k < horizon - 1:
                        for j in range(S):
                            self.hp[j] = self.sg[j]
                        self.gru_step(next, 0, after, 0, none, -1)
                        for j in range(S):
                            self.sg[j] = after[j]
                    for j in range(span - d):
                        window[j] = window[j + d]
                    for j in range(d):
                        window[span - d + j] = next[j]
                var e = 0.0
                for j in range(d):
                    var x = next[j] - z[target + j]
                    e += x * x
                far[first] = e
            var taken = a[t] & 3
            err += far[taken]
            for j in range(d):
                var x = z[t * d + j] - z[target + j]
                still += x * x
            count += 1
            var best = far[0]
            for f in range(1, ACTIONS):
                if far[f] < best:
                    best = far[f]
            var share = 0.0
            if far[taken] <= best:
                var ties = 0
                for f in range(ACTIONS):
                    if far[f] <= best:
                        ties += 1
                share = 1.0 / Float64(ties)
            if taken == 0 or taken == 2:
                right_across += share
                n_across += 1
            else:
                right_up += share
                n_up += 1
        self.parts[0] = still / Float64(max(count, 1))
        self.parts[1] = right_across / Float64(max(n_across, 1))
        self.parts[2] = right_up / Float64(max(n_up, 1))
        return err / Float64(max(count, 1))

    # The planner's reckoning of the four first ways from a window, as
    # plan() has it in lives (the steps' gains read by the heads from the
    # latents they are taken from, after the last what lies ahead of the
    # guess), with nothing else of plan()'s: no places been at, no
    # ghosts, no ways barred. best[a]: the least cost of the sequences
    # that begin with a. `root`: the carried state at the window.
    def way_costs(mut self, window: List[Float64], root: List[Float64], horizon: Int, mut best: List[Float64]):
        var d = self.d
        var span = self.hist * d
        var windows = window.copy()
        var costs: List[Float64] = [0.0]
        var firsts: List[Int] = [0]
        var nodes = 1
        var next = List[Float64](length=d, fill=0.0)
        var S = self.st
        var states = root.copy()
        var none = List[Float64]()
        for level in range(horizon):
            var wider_states = List[Float64](length=nodes * 4 * S, fill=0.0)
            var wider = List[Float64](length=nodes * 4 * span, fill=0.0)
            var wider_costs = List[Float64](length=nodes * 4, fill=0.0)
            var wider_firsts = List[Int](length=nodes * 4, fill=0)
            for node in range(nodes):
                for act in range(ACTIONS):
                    var child = node * 4 + act
                    for j in range(S):
                        self.sg[j] = states[node * S + j]
                    self.guess(windows, node * span, act, next)
                    if S > 0 and level < horizon - 1 and not self.rested and (self.spike == 0 or self.mix != 0):
                        for j in range(S):
                            self.hp[j] = states[node * S + j]
                        self.gru_step(next, 0, wider_states, child * S, none, -1)
                    var to = child * span
                    for j in range(span - d):
                        wider[to + j] = windows[node * span + d + j]
                    for k in range(d):
                        wider[to + span - d + k] = next[k]
                    var far = -(self.gamma ** Float64(level)) * self.gain(
                        windows, node * span + span - d, act)
                    if level == horizon - 1:
                        far -= (self.gamma ** Float64(horizon)) * self.worth_most(next, 0)
                    wider_costs[child] = costs[node] + far
                    wider_firsts[child] = act if level == 0 else firsts[node]
            windows = wider^
            states = wider_states^
            costs = wider_costs^
            firsts = wider_firsts^
            nodes *= 4
        for act in range(ACTIONS):
            best[act] = 1.0e30
        for node in range(nodes):
            if costs[node] < best[firsts[node]]:
                best[firsts[node]] = costs[node]

    # A measure (heads.on): on every `every`th held-out frame the four
    # first ways as the planner reckons them (way_costs) with his own
    # predictor, with it reading no carried state, and with the spiking
    # one where there is one; with the pellets to come counting (the
    # first hundred lives' setting) and with the nearest pellet (the
    # second's). Of the last two against his own: how often the way
    # reckoned best is the same, how often it is his own's worst, and
    # what his own reckons the way chosen costs over its best, beside the
    # spread of his own's four.
    def ways_drift(mut self, z: List[Float64], a: List[Int], every: Int):
        var d = self.d
        var span = self.hist * d
        var n = len(a)
        var S = self.st
        var hs = self.roll(z, a) if S > 0 else List[Float64]()
        var root = List[Float64](length=S, fill=0.0)
        var window = List[Float64](length=span, fill=0.0)
        var own = List[Float64](length=4, fill=0.0)
        var other = List[Float64](length=4, fill=0.0)
        var spike = self.spike
        var rested = self.rested
        var k_ahead = self.ahead
        var k_near = self.nearw
        var k_die = self.die
        for setting in range(2):
            self.ahead = 1.0 if setting == 0 else 0.0
            self.nearw = 0.0 if setting == 0 else 3.0
            self.die = 0.0
            var same = List[Float64](length=2, fill=0.0)
            var worst = List[Float64](length=2, fill=0.0)
            var over = List[Float64](length=2, fill=0.0)
            var spread = 0.0
            var count = 0
            for t in range(self.hist - 1, n - 5, every):
                for j in range(span):
                    window[j] = z[(t - self.hist + 1) * d + j]
                for j in range(S):
                    root[j] = hs[t * S + j]
                self.spike = 0
                self.rested = False
                self.way_costs(window, root, 4, own)
                var b = 0
                var w = 0
                for act in range(1, 4):
                    if own[act] < own[b]:
                        b = act
                    if own[act] > own[w]:
                        w = act
                spread += own[w] - own[b]
                count += 1
                for mode in range(2):
                    if mode == 1 and spike == 0:
                        continue
                    self.spike = spike if mode == 1 else 0
                    self.rested = mode == 0
                    self.way_costs(window, root, 4, other)
                    var c = 0
                    for act in range(1, 4):
                        if other[act] < other[c]:
                            c = act
                    if c == b:
                        same[mode] += 1.0
                    if c == w:
                        worst[mode] += 1.0
                    over[mode] += own[c] - own[b]
            var m = Float64(max(count, 1))
            print("ways, setting", setting, "(pellets to come", self.ahead, ", nearest pellet", self.nearw, "):", count,
                  "frames; his own's four ways spread", spread / m)
            print("  no carried state: the same best way", same[0] / m, "his own's worst", worst[0] / m, "over his own's best", over[0] / m)
            if spike > 0:
                print("  the spiking predictor: the same best way", same[1] / m, "his own's worst", worst[1] / m, "over his own's best", over[1] / m)
        self.ahead = k_ahead
        self.nearw = k_near
        self.die = k_die
        self.spike = spike
        self.rested = rested
        # (and drift's own measure: of the four ways' guesses, whether the
        # one taken is nearest the frame that came)
        for mode in range(3):
            if mode == 2 and spike == 0:
                continue
            self.spike = spike if mode == 2 else 0
            self.rested = mode == 1
            for k in range(1, 5):
                var err = self.drift(z, a, k)
                print("  ways' guesses, mode", mode, "(0 his own, 1 no state, 2 spiking),", k, "steps on:", err,
                      "from the frame; the way taken nearest, across", self.parts[1], "up or down", self.parts[2])
        self.spike = spike
        self.rested = rested

    # A measure (heads.on): the place of guesses chained four steps along
    # ways drawn at random, not the ways taken, against where the maze
    # has him then. The held-out frames' places (their first `place`
    # dimensions, the same on every visit of a tile) are told apart, and
    # where each way led from each is read from the frames themselves; a
    # chain ends where that is not known. A line a predictor and a step:
    # the guess's squared distance in the place's dimensions from the
    # place he would be at, how often the place nearest the guess is that
    # one, and how often the guess is within the same-place distance
    # (near2) of it.
    def chain_place(mut self, z: List[Float64], a: List[Int], every: Int):
        var d = self.d
        var pd = self.place
        var n = len(a)
        if pd <= 0:
            return
        var span = self.hist * d
        var spots = List[Float64]()
        var at = List[Int](length=n, fill=-1)
        for t in range(n):
            var found = -1
            for p in range(len(spots) // pd):
                var far = 0.0
                for k in range(pd):
                    var e = z[t * d + k] - spots[p * pd + k]
                    far += e * e
                if far < 1.0e-3:
                    found = p
                    break
            if found < 0:
                found = len(spots) // pd
                for k in range(pd):
                    spots.append(z[t * d + k])
            at[t] = found
        var count = len(spots) // pd
        var to = List[Int](length=count * 4, fill=-1)
        for t in range(n - 1):
            # (a frame after an episode's beginning is far off: left out)
            var far = 0.0
            for k in range(pd):
                var e = z[(t + 1) * d + k] - z[t * d + k]
                far += e * e
            if far < 4.0 * self.step2 or at[t + 1] == at[t]:
                to[at[t] * 4 + (a[t] & 3)] = at[t + 1]
        var S = self.st
        var hs = self.roll(z, a) if S > 0 else List[Float64]()
        var after = List[Float64](length=S, fill=0.0)
        var none = List[Float64]()
        var window = List[Float64](length=span, fill=0.0)
        var next = List[Float64](length=d, fill=0.0)
        var spike = self.spike
        var rested = self.rested
        print("chains: ", count, "places among the held-out frames")
        for mode in range(3):
            if mode == 2 and spike == 0:
                continue
            self.spike = spike if mode == 2 else 0
            self.rested = mode == 1
            var err = List[Float64](length=4, fill=0.0)
            var right = List[Float64](length=4, fill=0.0)
            var within = List[Float64](length=4, fill=0.0)
            var tried = List[Float64](length=4, fill=0.0)
            var draw = UInt64(12345)
            for t in range(self.hist - 1, n - 1, every):
                for j in range(span):
                    window[j] = z[(t - self.hist + 1) * d + j]
                for j in range(S):
                    self.sg[j] = hs[t * S + j]
                var here = at[t]
                for k in range(4):
                    draw = draw * 6364136223846793005 + 1442695040888963407
                    var act = Int((draw >> 33) & 3)
                    var dest = to[here * 4 + act]
                    if dest < 0:
                        break
                    self.guess(window, 0, act, next)
                    if S > 0 and k < 3 and not self.rested and self.spike == 0:
                        for j in range(S):
                            self.hp[j] = self.sg[j]
                        self.gru_step(next, 0, after, 0, none, -1)
                        for j in range(S):
                            self.sg[j] = after[j]
                    for j in range(span - d):
                        window[j] = window[j + d]
                    for j in range(d):
                        window[span - d + j] = next[j]
                    here = dest
                    var best = -1
                    var least = 1.0e30
                    var mine = 0.0
                    for p in range(count):
                        var far = 0.0
                        for q in range(pd):
                            var e = next[q] - spots[p * pd + q]
                            far += e * e
                        if far < least:
                            least = far
                            best = p
                        if p == here:
                            mine = far
                    err[k] += mine
                    tried[k] += 1.0
                    if best == here:
                        right[k] += 1.0
                    if mine < self.near2:
                        within[k] += 1.0
            for k in range(4):
                var m = max(tried[k], 1.0)
                print("  chains, mode", mode, "(0 his own, 1 no state, 2 spiking), step", k + 1, ":", Int(tried[k]),
                      "guesses; from the place", err[k] / m, "the nearest place that one", right[k] / m, "within the same-place distance", within[k] / m)
        self.spike = spike
        self.rested = rested

    # A measure (a file heads.on beside the run): what the heads say of
    # a guess `horizon` steps on, the actions as taken, against what they
    # say of the frame that came. A line a head: the mean of what it says
    # of the frames, of the guesses, the mean difference's size, and how
    # often the two are on the same side of a half; over the four
    # actions a head is asked of. Before them the guess's squared
    # distance from the frame, and no change's.
    def heads_drift(mut self, z: List[Float64], a: List[Int], horizon: Int):
        var d = self.d
        var span = self.hist * d
        var n = len(a)
        var window = List[Float64](length=span, fill=0.0)
        var next = List[Float64](length=d, fill=0.0)
        var S = self.st
        var hs = self.roll(z, a) if S > 0 else List[Float64]()
        var after = List[Float64](length=S, fill=0.0)
        var none = List[Float64]()
        var heads = min(self.heads, 7)
        var of_frame = List[Float64](length=7, fill=0.0)
        var of_guess = List[Float64](length=7, fill=0.0)
        var apart = List[Float64](length=7, fill=0.0)
        var same = List[Float64](length=7, fill=0.0)
        var err = 0.0
        var still = 0.0
        var count = 0
        for t in range(self.hist - 1, n - horizon):
            var target = (t + horizon) * d
            for j in range(span):
                window[j] = z[(t - self.hist + 1) * d + j]
            for j in range(S):
                self.sg[j] = hs[t * S + j]
            for k in range(horizon):
                self.guess(window, 0, a[t + k] & 3, next)
                if S > 0 and k < horizon - 1 and not self.rested and (self.spike == 0 or self.mix != 0):
                    for j in range(S):
                        self.hp[j] = self.sg[j]
                    self.gru_step(next, 0, after, 0, none, -1)
                    for j in range(S):
                        self.sg[j] = after[j]
                for j in range(span - d):
                    window[j] = window[j + d]
                for j in range(d):
                    window[span - d + j] = next[j]
            for j in range(d):
                var x = next[j] - z[target + j]
                err += x * x
                var y = z[t * d + j] - z[target + j]
                still += y * y
            for k in range(heads):
                for act in range(ACTIONS):
                    var f = self.said(z, target, k, act)
                    var g = self.said(next, 0, k, act)
                    of_frame[k] += f
                    of_guess[k] += g
                    apart[k] += abs(f - g)
                    if (f > 0.5) == (g > 0.5):
                        same[k] += 1.0
            count += 1
        var m = Float64(max(count, 1))
        print("heads", horizon, "steps on:", count, "frames; the guess", err / m, "from the frame, no change", still / m)
        for k in range(heads):
            print("  head", k, ": of the frames", of_frame[k] / (4.0 * m), "of the guesses", of_guess[k] / (4.0 * m),
                  "apart", apart[k] / (4.0 * m), "same side of a half", same[k] / (4.0 * m))

    def adam(mut self):
        self.steps += 1
        var b1 = 0.9
        var b2 = 0.999
        var c1 = 1.0 - b1 ** self.steps
        var c2 = 1.0 - b2 ** self.steps
        for i in range(self.size):
            var gi = self.grad[i]
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi
            self.w[i] -= self.rate * (self.m[i] / c1) / (sqrt(self.v[i] / c2) + 1.0e-8)
        for i in range(self.rsize):
            var gi = self.rgrad[i]
            self.rm[i] = b1 * self.rm[i] + (1.0 - b1) * gi
            self.rv[i] = b2 * self.rv[i] + (1.0 - b2) * gi * gi
            self.rw[i] -= self.rate * (self.rm[i] / c1) / (sqrt(self.rv[i] / c2) + 1.0e-8)

    # The predictor alone taught on, the latents as they are: `steps`
    # batches of `batch` runs of `length` frames from anywhere in one
    # continuous sequence, the prediction loss only. Its mean over the
    # last tenth of the steps.
    def tune(
        mut self, z: List[Float64], a: List[Int], length: Int, batch: Int, steps: Int
    ) -> Float64:
        var d = self.d
        var n = len(a)
        var dirs = self.dirs
        self.dirs = 0
        var zb = List[Float64](length=batch * length * d, fill=0.0)
        var ab = List[Int](length=batch * length, fill=0)
        var gz = List[Float64](length=batch * length * d, fill=0.0)
        var key = mix(self.seed ^ 0x7E4E)
        var tail = 0.0
        var tail_n = 0
        for st in range(steps):
            for r in range(batch):
                var start = Int(unit(key, UInt64(st * batch + r)) * Float64(n - length))
                for j in range(length * d):
                    zb[r * length * d + j] = z[start * d + j]
                for j in range(length):
                    ab[r * length + j] = a[start + j]
            _ = self.evaluate(length, 0, zb, ab, True, gz)
            self.adam()
            if st * 10 >= steps * 9:
                tail += self.parts[0]
                tail_n += 1
        self.dirs = dirs
        return tail / Float64(max(tail_n, 1))


# The predictor taught alone on the GPU (predictor_tune_gpu): the same
# model and loss as Model.evaluate's prediction part, in Float32, a batch
# of frames drawn anywhere in the sequence at each step, a thread a
# number. The weights lie as in Model.w; the kernels find their parts
# from the dimensions.
comptime GBLOCK = 256


def gelu32(x: Float32) -> Float32:
    return 0.5 * x * (1.0 + tanh(Float32(GELU_K) * (x + Float32(GELU_A) * x * x * x)))


def sigmoid32(x: Float32) -> Float32:
    return 1.0 / (1.0 + exp(-x))


def gelu_slope32(x: Float32) -> Float32:
    var t = tanh(Float32(GELU_K) * (x + Float32(GELU_A) * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * Float32(GELU_K) * (
        1.0 + 3.0 * Float32(GELU_A) * x * x
    )


# The frame a row of the batch guesses from, and its action.
def draw_kernel[
    LT: TensorLayout
](
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    at: MutTileTensor[.int32, LT, MutUntrackedOrigin],
    act: MutTileTensor[.int32, LT, MutUntrackedOrigin],
    seed: UInt64, step: Int32, n: Int32, hist: Int32, batch: Int32,
):
    comptime assert a.flat_rank == 1, "rows"
    var b = global_idx.x
    if b >= Int(batch):
        return
    var r = mix(seed ^ mix(UInt64(Int(step)) * 0x1000000 + UInt64(b)))
    var t = Int(hist) - 1 + Int(r % UInt64(Int(n) - Int(hist)))
    at[b] = Int32(t)
    act[b] = a[t]


# The hidden layer: before and after GELU.
def hidden_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    before: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    after: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    st: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32, s32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var emb = Int(emb32)
    var hid = Int(hid32)
    var S = Int(s32)
    var tid = global_idx.x
    if tid >= Int(batch) * hid:
        return
    var b = tid // hid
    var u = tid % hid
    var t = Int(at[b])
    var action = Int(act[b]) & 3
    var nin = hist * d + emb
    var o_e = hid * nin + hid + ACTIONS * d * hid + ACTIONS * d
    var row = u * nin
    var base = (t - hist + 1) * d
    var s = w[hid * nin + u]
    for j in range(hist * d):
        s += w[row + j] * z[base + j]
    for j in range(emb):
        s += w[row + hist * d + j] * w[o_e + action * emb + j]
    # (the carried state at the frame, where there is one)
    for j in range(S):
        s += rw[u * S + j] * st[t * S + j]
    before[tid] = s
    after[tid] = gelu32(s)


# The output layer, the guess and what it is off by: f, dL/dguess, the
# loss's share.
def out_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    after: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    f: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    loss: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
    per: Int32, residual: Int32, wall: Float32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hid = Int(hid32)
    var nin = Int(hist32) * d + Int(emb32)
    var tid = global_idx.x
    if tid >= Int(batch) * d:
        return
    var b = tid // d
    var k = tid % d
    var t = Int(at[b])
    var raw = Int(act[b])
    var layer = (raw & 3) * d if per != 0 else 0
    var o_w2 = hid * nin + hid
    var o_b2 = o_w2 + ACTIONS * d * hid
    var o_c = o_b2 + ACTIONS * d + ACTIONS * Int(emb32)
    var s = w[o_b2 + layer + k]
    var row = o_w2 + (layer + k) * hid
    for u in range(hid):
        s += w[row + u] * after[b * hid + u]
    var guess = s
    if residual != 0:
        guess = z[t * d + k] + w[o_c + k] * s
    var diff = guess - z[(t + 1) * d + k]
    var weight: Float32 = 1.0
    if (raw & 4) != 0:
        weight = wall
    if (raw & 8) != 0:
        weight = 0.0
    f[tid] = s
    dz[tid] = 2.0 * weight * diff / Float32(Int(batch))
    loss[tid] = weight * diff * diff


# Back to the hidden layer: dL/d(before GELU).
def back_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    before: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
    per: Int32, residual: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var d = Int(d32)
    var hid = Int(hid32)
    var nin = Int(hist32) * d + Int(emb32)
    var tid = global_idx.x
    if tid >= Int(batch) * hid:
        return
    var b = tid // hid
    var u = tid % hid
    var layer = (Int(act[b]) & 3) * d if per != 0 else 0
    var o_w2 = hid * nin + hid
    var o_c = o_w2 + ACTIONS * d * hid + ACTIONS * d + ACTIONS * Int(emb32)
    var s: Float32 = 0.0
    for k in range(d):
        var g = dz[b * d + k]
        if residual != 0:
            g *= w[o_c + k]
        s += w[o_w2 + (layer + k) * hid + u] * g
    dh[tid] = s * gelu_slope32(before[tid])


# dL/d(the action's embedding as the hidden layer saw it), a row of the
# batch.
def embed_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dx: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var emb = Int(emb32)
    var hid = Int(hid32)
    var nin = Int(hist32) * Int(d32) + emb
    var tid = global_idx.x
    if tid >= Int(batch) * emb:
        return
    var b = tid // emb
    var j = tid % emb
    var s: Float32 = 0.0
    for u in range(hid):
        s += w[u * nin + Int(hist32) * Int(d32) + j] * dh[b * hid + u]
    dx[tid] = s


# A weight's gradient, summed over the batch.
def grad_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    after: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    f: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dx: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch32: Int32,
    per: Int32, residual: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var emb = Int(emb32)
    var hid = Int(hid32)
    var batch = Int(batch32)
    var nin = hist * d + emb
    var o_b1 = hid * nin
    var o_w2 = o_b1 + hid
    var o_b2 = o_w2 + ACTIONS * d * hid
    var o_e = o_b2 + ACTIONS * d
    var o_c = o_e + ACTIONS * emb
    var i = global_idx.x
    if i >= o_c + d:
        return
    var g: Float32 = 0.0
    if i < o_b1:
        var u = i // nin
        var j = i % nin
        if j < hist * d:
            for b in range(batch):
                var t = Int(at[b])
                g += dh[b * hid + u] * z[(t - hist + 1) * d + j]
        else:
            for b in range(batch):
                var action = Int(act[b]) & 3
                g += dh[b * hid + u] * w[o_e + action * emb + j - hist * d]
    elif i < o_w2:
        var u = i - o_b1
        for b in range(batch):
            g += dh[b * hid + u]
    elif i < o_b2:
        var r = i - o_w2
        var row = r // hid
        var u = r % hid
        var layer = row // d
        var k = row % d
        for b in range(batch):
            var mine = (Int(act[b]) & 3) if per != 0 else 0
            if mine == layer:
                var e = dz[b * d + k]
                if residual != 0:
                    e *= w[o_c + k]
                g += e * after[b * hid + u]
    elif i < o_e:
        var r = i - o_b2
        var layer = r // d
        var k = r % d
        for b in range(batch):
            var mine = (Int(act[b]) & 3) if per != 0 else 0
            if mine == layer:
                var e = dz[b * d + k]
                if residual != 0:
                    e *= w[o_c + k]
                g += e
    elif i < o_c:
        var r = i - o_e
        var action = r // emb
        var j = r % emb
        for b in range(batch):
            if (Int(act[b]) & 3) == action:
                g += dx[b * emb + j]
    else:
        var k = i - o_c
        if residual != 0:
            for b in range(batch):
                g += dz[b * d + k] * f[b * d + k]
    grad[i] = g


# A step of Adam, a weight a thread.
# A predictor in two parts (Model.own with Model.place): the first `own`
# hidden units read the place's dimensions of the window and the action
# and nothing else, and the place's dimensions are guessed from them
# alone; the other units read all, and the other dimensions are guessed
# from them alone. Every weight not allowed is put to nought (after
# each step: what is nought stays out of the guess whatever Adam has).
def own_mask_kernel[
    LT: TensorLayout
](
    w: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, place32: Int32, own32: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var d = Int(d32)
    var hid = Int(hid32)
    var nin = Int(hist32) * d + Int(emb32)
    var o_w2 = hid * nin + hid
    var o_b2 = o_w2 + ACTIONS * d * hid
    var i = global_idx.x
    if i >= o_b2:
        return
    if i < hid * nin:
        var u = i // nin
        var j = i % nin
        if u < Int(own32) and j < Int(hist32) * d and j % d >= Int(place32):
            w[i] = Float32(0.0)
    elif i >= o_w2:
        var k = ((i - o_w2) // hid) % d
        var u = (i - o_w2) % hid
        if (k < Int(place32)) != (u < Int(own32)):
            w[i] = Float32(0.0)


# And the carried state's weights into the hidden layer: none into the
# place's units.
def own_state_kernel[
    LT: TensorLayout
](
    rw: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hid32: Int32, s32: Int32, own32: Int32,
):
    comptime assert rw.flat_rank == 1, "rows"
    var i = global_idx.x
    if i >= Int(own32) * Int(s32):
        return
    rw[i] = Float32(0.0)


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
    var mi = 0.9 * m[i] + 0.1 * g
    var vi = 0.999 * v[i] + 0.001 * g * g
    m[i] = mi
    v[i] = vi
    w[i] = w[i] - rate * (mi / c1) / (sqrt(vi / c2) + 1.0e-8)


# The tuning's kernels: the layers as products of matrices (MAX's
# linalg over cuBLAS, in whole f32: its own _matmul_gpu multiplies in
# TF32 here, a thousandth off), what is between them a thread a number. The
# weights there in three: W1 (hid x nin), W2 (4 d x hid), and the rest one
# after another (b1, b2, E, c).
def t_gather_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    x: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var emb = Int(emb32)
    var nin = hist * d + emb
    var tid = global_idx.x
    if tid >= Int(batch) * nin:
        return
    var b = tid // nin
    var j = tid % nin
    var v: Float32
    if j < hist * d:
        v = z[(Int(at[b]) - hist + 1) * d + j]
    else:
        var action = Int(act[b]) & 3
        v = rest[Int(hid32) + ACTIONS * d + action * emb + j - hist * d]
    x[tid] = v


# before: X W1' in, with b1 out; after: GELU of it.
def t_act_kernel[
    LT: TensorLayout
](
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    before: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    after: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hid32: Int32, batch: Int32,
):
    comptime assert rest.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var tid = global_idx.x
    if tid >= Int(batch) * hid:
        return
    var s = before[tid] + rest[tid % hid]
    before[tid] = s
    after[tid] = gelu32(s)


# From every action's output (fall = after W2') the row's own: f, the
# guess and what it is off by, the loss's share; and dL/d(output) among
# all four layers' (dall, and turned as dallt), nought but in its own.
def t_out_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    fall: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rest: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    f: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    loss: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dall: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dallt: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, emb32: Int32, hid32: Int32, batch32: Int32,
    per: Int32, residual: Int32, wall: Float32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hid = Int(hid32)
    var batch = Int(batch32)
    var wide = ACTIONS * d
    var tid = global_idx.x
    if tid >= batch * wide:
        return
    var b = tid // wide
    var row = tid % wide
    var raw = Int(act[b])
    var layer = (raw & 3) if per != 0 else 0
    var e: Float32 = 0.0
    if row // d == layer:
        var k = row % d
        var t = Int(at[b])
        var o_c = hid + wide + ACTIONS * Int(emb32)
        var s = fall[tid] + rest[hid + row]
        var guess = s
        if residual != 0:
            guess = z[t * d + k] + rest[o_c + k] * s
        var diff = guess - z[(t + 1) * d + k]
        var weight: Float32 = 1.0
        if (raw & 4) != 0:
            weight = wall
        e = 2.0 * weight * diff / Float32(batch)
        f[b * d + k] = s
        dz[b * d + k] = e
        loss[b * d + k] = weight * diff * diff
        if residual != 0:
            e *= rest[o_c + k]
    dall[tid] = e
    dallt[row * batch + b] = e


# dL/d(before GELU) from dg = dall W2, and turned.
def t_slope_kernel[
    LT: TensorLayout
](
    before: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dht: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hid32: Int32, batch32: Int32,
):
    comptime assert before.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var batch = Int(batch32)
    var tid = global_idx.x
    if tid >= batch * hid:
        return
    var s = dh[tid] * gelu_slope32(before[tid])
    dh[tid] = s
    dht[(tid % hid) * batch + tid // hid] = s


# dL/d(before GELU) summed over the rows of each action (a hidden unit
# a thread, so that none goes through the batch more than once).
def t_sums_kernel[
    LT: TensorLayout
](
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    dht: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sums: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hid32: Int32, batch32: Int32,
):
    comptime assert act.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var batch = Int(batch32)
    var tid = global_idx.x
    if tid >= ACTIONS * hid:
        return
    var action = tid // hid
    var u = tid % hid
    var s: Float32 = 0.0
    for b in range(batch):
        if (Int(act[b]) & 3) == action:
            s += dht[u * batch + b]
    sums[tid] = s


# The gradient of the rest: b1, b2, E, c.
def t_rest_kernel[
    LT: TensorLayout
](
    w1: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sums: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    f: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dallt: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch32: Int32,
    residual: Int32,
):
    comptime assert w1.flat_rank == 1, "rows"
    var d = Int(d32)
    var emb = Int(emb32)
    var hid = Int(hid32)
    var batch = Int(batch32)
    var nin = Int(hist32) * d + emb
    var o_b2 = hid
    var o_e = o_b2 + ACTIONS * d
    var o_c = o_e + ACTIONS * emb
    var i = global_idx.x
    if i >= o_c + d:
        return
    var g: Float32 = 0.0
    if i < o_b2:
        for action in range(ACTIONS):
            g += sums[action * hid + i]
    elif i < o_e:
        for b in range(batch):
            g += dallt[(i - o_b2) * batch + b]
    elif i < o_c:
        var action = (i - o_e) // emb
        var j = (i - o_e) % emb
        for u in range(hid):
            g += w1[u * nin + Int(hist32) * d + j] * sums[action * hid + u]
    elif residual != 0:
        var k = i - o_c
        for b in range(batch):
            g += dz[b * d + k] * f[b * d + k]
    grad[i] = g


# Model.tune on the GPU: `steps` batches of `batch` frames. The weights
# go there and come back; Adam's moments begin anew there. The mean
# prediction loss of the last 20 batches.
def tune_gpu(
    mut model: Model, z: List[Float64], a: List[Int], batch: Int, steps: Int,
    mut keep: List[Float32],
) raises -> Float64:
    var d = model.d
    var n = len(a)
    var hid = model.hid
    var emb = model.emb
    var nin = model.nin
    var wide = ACTIONS * d
    var n1 = hid * nin
    var n2 = wide * hid
    var nr = hid + wide + ACTIONS * emb + d
    var zf = List[Float32](length=n * d, fill=0.0)
    for i in range(n * d):
        zf[i] = Float32(z[i])
    var af = List[Int32](length=n, fill=0)
    for i in range(n):
        af[i] = Int32(a[i] & 7)
    # (Model.w: W1, b1, W2, b2, E, c)
    var w1f = List[Float32](length=n1, fill=0.0)
    var w2f = List[Float32](length=n2, fill=0.0)
    var rf = List[Float32](length=nr, fill=0.0)
    for i in range(n1):
        w1f[i] = Float32(model.w[model.o_w1 + i])
    for i in range(n2):
        w2f[i] = Float32(model.w[model.o_w2 + i])
    for i in range(hid):
        rf[i] = Float32(model.w[model.o_b1 + i])
    for i in range(nr - hid):
        rf[hid + i] = Float32(model.w[model.o_b2 + i])
    var lf = List[Float32](length=batch * d, fill=0.0)

    var ctx = DeviceContext()
    var lz = row_major(n * d)
    var la = row_major(n)
    var l1 = row_major(n1)
    var l2 = row_major(n2)
    var lr = row_major(nr)
    var lb = row_major(batch)
    var lx = row_major(batch * nin)
    var lh = row_major(batch * hid)
    var lo = row_major(batch * d)
    var lw = row_major(batch * wide)
    var bz = ctx.enqueue_create_buffer[.float32](n * d)
    var ba = ctx.enqueue_create_buffer[.int32](n)
    var bw1 = ctx.enqueue_create_buffer[.float32](n1)
    var bg1 = ctx.enqueue_create_buffer[.float32](n1)
    var bm1 = ctx.enqueue_create_buffer[.float32](n1)
    var bv1 = ctx.enqueue_create_buffer[.float32](n1)
    var bw2 = ctx.enqueue_create_buffer[.float32](n2)
    var bg2 = ctx.enqueue_create_buffer[.float32](n2)
    var bm2 = ctx.enqueue_create_buffer[.float32](n2)
    var bv2 = ctx.enqueue_create_buffer[.float32](n2)
    var bwr = ctx.enqueue_create_buffer[.float32](nr)
    var bgr = ctx.enqueue_create_buffer[.float32](nr)
    var bmr = ctx.enqueue_create_buffer[.float32](nr)
    var bvr = ctx.enqueue_create_buffer[.float32](nr)
    var bat = ctx.enqueue_create_buffer[.int32](batch)
    var bact = ctx.enqueue_create_buffer[.int32](batch)
    var bx = ctx.enqueue_create_buffer[.float32](batch * nin)
    var bbefore = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bafter = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bdh = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bdht = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bfall = ctx.enqueue_create_buffer[.float32](batch * wide)
    var bdall = ctx.enqueue_create_buffer[.float32](batch * wide)
    var bdallt = ctx.enqueue_create_buffer[.float32](batch * wide)
    var bf = ctx.enqueue_create_buffer[.float32](batch * d)
    var bdz = ctx.enqueue_create_buffer[.float32](batch * d)
    var bloss = ctx.enqueue_create_buffer[.float32](batch * d)
    var bsums = ctx.enqueue_create_buffer[.float32](ACTIONS * hid)
    var ls = row_major(ACTIONS * hid)
    ctx.enqueue_copy(dst_buf=bz, src_ptr=zf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ba, src_ptr=af.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bw1, src_ptr=w1f.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bw2, src_ptr=w2f.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bwr, src_ptr=rf.unsafe_ptr())
    ctx.synchronize()
    held(zf)
    held_whole(af)
    bm1.enqueue_fill(0.0)
    bv1.enqueue_fill(0.0)
    bm2.enqueue_fill(0.0)
    bv2.enqueue_fill(0.0)
    bmr.enqueue_fill(0.0)
    bvr.enqueue_fill(0.0)
    bf.enqueue_fill(0.0)
    bdz.enqueue_fill(0.0)

    comptime draw = draw_kernel[type_of(la)]
    comptime gather = t_gather_kernel[type_of(lz)]
    comptime act = t_act_kernel[type_of(lr)]
    comptime out = t_out_kernel[type_of(lz)]
    comptime slope = t_slope_kernel[type_of(lh)]
    comptime rest = t_rest_kernel[type_of(l1)]
    comptime sums = t_sums_kernel[type_of(lb)]
    comptime adam = adam_kernel[type_of(l1)]
    # The same buffers as matrices.
    var mx = TileTensor(bx, row_major(batch, nin))
    var mw1 = TileTensor(bw1, row_major(hid, nin))
    var mg1 = TileTensor(bg1, row_major(hid, nin))
    var mw2 = TileTensor(bw2, row_major(wide, hid))
    var mg2 = TileTensor(bg2, row_major(wide, hid))
    var mbefore = TileTensor(bbefore, row_major(batch, hid))
    var mafter = TileTensor(bafter, row_major(batch, hid))
    var mdh = TileTensor(bdh, row_major(batch, hid))
    var mdht = TileTensor(bdht, row_major(hid, batch))
    var mfall = TileTensor(bfall, row_major(batch, wide))
    var mdall = TileTensor(bdall, row_major(batch, wide))
    var mdallt = TileTensor(bdallt, row_major(wide, batch))
    var d32 = Int32(d)
    var h32 = Int32(model.hist)
    var e32 = Int32(emb)
    var hid32 = Int32(hid)
    var b32 = Int32(batch)
    var per: Int32 = 1 if model.per else 0
    var residual: Int32 = 1 if model.residual else 0
    var total = 0.0
    var counted = 0
    for st in range(steps):
        ctx.enqueue_function[draw](
            TileTensor(ba, la).as_imm(), TileTensor(bat, lb), TileTensor(bact, lb),
            model.seed, Int32(st), Int32(n), h32, b32,
            grid_dim=ceildiv(batch, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[gather](
            TileTensor(bz, lz).as_imm(), TileTensor(bwr, lr).as_imm(),
            TileTensor(bat, lb).as_imm(), TileTensor(bact, lb).as_imm(),
            TileTensor(bx, lx), d32, h32, e32, hid32, b32,
            grid_dim=ceildiv(batch * nin, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(ctx, mbefore, mx, mw1, c_row_major=True, transpose_b=True)
        ctx.enqueue_function[act](
            TileTensor(bwr, lr).as_imm(), TileTensor(bbefore, lh), TileTensor(bafter, lh),
            hid32, b32,
            grid_dim=ceildiv(batch * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(ctx, mfall, mafter, mw2, c_row_major=True, transpose_b=True)
        ctx.enqueue_function[out](
            TileTensor(bz, lz).as_imm(), TileTensor(bfall, lw).as_imm(),
            TileTensor(bwr, lr).as_imm(),
            TileTensor(bat, lb).as_imm(), TileTensor(bact, lb).as_imm(),
            TileTensor(bf, lo), TileTensor(bdz, lo), TileTensor(bloss, lo),
            TileTensor(bdall, lw), TileTensor(bdallt, lw),
            d32, e32, hid32, b32, per, residual, Float32(model.wall),
            grid_dim=ceildiv(batch * wide, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(ctx, mdh, mdall, mw2, c_row_major=True)
        ctx.enqueue_function[slope](
            TileTensor(bbefore, lh).as_imm(), TileTensor(bdh, lh), TileTensor(bdht, lh),
            hid32, b32,
            grid_dim=ceildiv(batch * hid, GBLOCK), block_dim=GBLOCK,
        )
        blas_matmul(ctx, mg1, mdht, mx, c_row_major=True)
        blas_matmul(ctx, mg2, mdallt, mafter, c_row_major=True)
        ctx.enqueue_function[sums](
            TileTensor(bact, lb).as_imm(), TileTensor(bdht, lh).as_imm(),
            TileTensor(bsums, ls), hid32, b32,
            grid_dim=ceildiv(ACTIONS * hid, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[rest](
            TileTensor(bw1, l1).as_imm(), TileTensor(bsums, ls).as_imm(),
            TileTensor(bf, lo).as_imm(), TileTensor(bdz, lo).as_imm(),
            TileTensor(bdallt, lw).as_imm(),
            TileTensor(bgr, lr),
            d32, h32, e32, hid32, b32, residual,
            grid_dim=ceildiv(nr, GBLOCK), block_dim=GBLOCK,
        )
        var c1 = Float32(1.0 - 0.9 ** (st + 1))
        var c2 = Float32(1.0 - 0.999 ** (st + 1))
        ctx.enqueue_function[adam](
            TileTensor(bg1, l1).as_imm(), TileTensor(bw1, l1),
            TileTensor(bm1, l1), TileTensor(bv1, l1),
            Int32(n1), Float32(model.rate), c1, c2,
            grid_dim=ceildiv(n1, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[adam](
            TileTensor(bg2, l2).as_imm(), TileTensor(bw2, l2),
            TileTensor(bm2, l2), TileTensor(bv2, l2),
            Int32(n2), Float32(model.rate), c1, c2,
            grid_dim=ceildiv(n2, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[adam](
            TileTensor(bgr, lr).as_imm(), TileTensor(bwr, lr),
            TileTensor(bmr, lr), TileTensor(bvr, lr),
            Int32(nr), Float32(model.rate), c1, c2,
            grid_dim=ceildiv(nr, GBLOCK), block_dim=GBLOCK,
        )
        if st >= steps - 20:
            ctx.enqueue_copy(dst_ptr=lf.unsafe_ptr(), src_buf=bloss)
            ctx.synchronize()
            var sum = 0.0
            for i in range(batch * d):
                sum += Float64(lf[i])
            total += sum / Float64(batch)
            counted += 1
        elif st % 64 == 63:
            ctx.synchronize()
    ctx.enqueue_copy(dst_ptr=w1f.unsafe_ptr(), src_buf=bw1)
    ctx.enqueue_copy(dst_ptr=w2f.unsafe_ptr(), src_buf=bw2)
    ctx.enqueue_copy(dst_ptr=rf.unsafe_ptr(), src_buf=bwr)
    ctx.synchronize()
    for i in range(n1):
        model.w[model.o_w1 + i] = Float64(w1f[i])
    for i in range(n2):
        model.w[model.o_w2 + i] = Float64(w2f[i])
    for i in range(hid):
        model.w[model.o_b1 + i] = Float64(rf[i])
    for i in range(nr - hid):
        model.w[model.o_b2 + i] = Float64(rf[hid + i])
    # (for the check: the last batch's gradient, as Model.grad lies)
    if len(keep) == model.size:
        ctx.enqueue_copy(dst_ptr=w1f.unsafe_ptr(), src_buf=bg1)
        ctx.enqueue_copy(dst_ptr=w2f.unsafe_ptr(), src_buf=bg2)
        ctx.enqueue_copy(dst_ptr=rf.unsafe_ptr(), src_buf=bgr)
        ctx.synchronize()
        for i in range(n1):
            keep[model.o_w1 + i] = w1f[i]
        for i in range(n2):
            keep[model.o_w2 + i] = w2f[i]
        for i in range(hid):
            keep[model.o_b1 + i] = rf[i]
        for i in range(nr - hid):
            keep[model.o_b2 + i] = rf[hid + i]
    return total / Float64(max(counted, 1))


# The distance head on the GPU (predictor_distance_gpu): Head.batch's
# loss and gradient in Float32, a thread a number, the windows drawn at
# each step by head_start. The weights lie as in Head.w.
def head_start(key: UInt64, step: Int, window: Int, span: Int) -> Int:
    return Int(mix(key ^ mix(UInt64(step) * 0x1000000 + UInt64(window))) % UInt64(span))


def head_draw_kernel[
    LT: TensorLayout
](
    start: MutTileTensor[.int32, LT, MutUntrackedOrigin],
    key: UInt64, step: Int32, span: Int32, windows: Int32,
):
    comptime assert start.flat_rank == 1, "rows"
    var wd = global_idx.x
    if wd >= Int(windows):
        return
    start[wd] = Int32(head_start(key, Int(step), wd, Int(span)))


# The first hidden layer, a frame of a window a row.
def head_first_kernel[
    LT: TensorLayout
](
    x: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    start: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    a1: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, length32: Int32, rows: Int32,
):
    comptime assert x.flat_rank == 1, "rows"
    var d = Int(d32)
    var h = Int(h32)
    var tid = global_idx.x
    if tid >= Int(rows) * h:
        return
    var r = tid // h
    var u = tid % h
    var frame = Int(start[r // Int(length32)]) + r % Int(length32)
    var s = w[h * d + u]
    for j in range(d):
        s += w[u * d + j] * x[frame * d + j]
    a1[tid] = max(s, 0.0)


def head_second_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a1: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a2: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, rows: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var h = Int(h32)
    var tid = global_idx.x
    if tid >= Int(rows) * h:
        return
    var r = tid // h
    var u = tid % h
    var o_w2 = h * Int(d32) + h
    var s = w[o_w2 + h * h + u]
    for j in range(h):
        s += w[o_w2 + u * h + j] * a1[r * h + j]
    a2[tid] = max(s, 0.0)


def head_out_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    o: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, e32: Int32, rows: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var h = Int(h32)
    var e = Int(e32)
    var tid = global_idx.x
    if tid >= Int(rows) * e:
        return
    var r = tid // e
    var k = tid % e
    var o_w3 = h * Int(d32) + h + h * h + h
    var s = w[o_w3 + e * h + k]
    for j in range(h):
        s += w[o_w3 + k * h + j] * a2[r * h + j]
    o[tid] = s


# dL/d(embedding) of a row, from its pairs both ways, and the loss of
# those with the later frame.
def head_pair_kernel[
    LT: TensorLayout
](
    o: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    seg: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    start: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    go: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    loss: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    e32: Int32, length32: Int32, reach32: Int32, rows: Int32,
    tau: Float32, pairs: Float32,
):
    comptime assert o.flat_rank == 1, "rows"
    var e = Int(e32)
    var length = Int(length32)
    var reach = Int(reach32)
    var tid = global_idx.x
    if tid >= Int(rows) * e:
        return
    var r = tid // e
    var k = tid % e
    var wd = r // length
    var i = r % length
    var base = wd * length
    var s0 = Int(start[wd])
    var mine = seg[s0 + i]
    var g: Float32 = 0.0
    var l: Float32 = 0.0
    for j in range(max(0, i - reach), min(length, i + reach + 1)):
        if j == i or seg[s0 + j] != mine:
            continue
        var s: Float32 = 1.0e-8
        for q in range(e):
            var x = o[(base + i) * e + q] - o[(base + j) * e + q]
            s += x * x
        var far = sqrt(s)
        var err = far - Float32(abs(j - i))
        var weight = 1.0 - tau if err > 0.0 else tau
        g += 2.0 * weight * err / (pairs * far) * (
            o[(base + i) * e + k] - o[(base + j) * e + k]
        )
        if j > i:
            l += weight * err * err
    go[tid] = g
    if k == 0:
        loss[r] = l


def head_back2_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    go: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d2: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, e32: Int32, rows: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var h = Int(h32)
    var e = Int(e32)
    var tid = global_idx.x
    if tid >= Int(rows) * h:
        return
    var r = tid // h
    var u = tid % h
    var o_w3 = h * Int(d32) + h + h * h + h
    var s: Float32 = 0.0
    if a2[tid] > 0.0:
        for k in range(e):
            s += w[o_w3 + k * h + u] * go[r * e + k]
    d2[tid] = s


def head_back1_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a1: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d1: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, rows: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var h = Int(h32)
    var tid = global_idx.x
    if tid >= Int(rows) * h:
        return
    var r = tid // h
    var j = tid % h
    var o_w2 = h * Int(d32) + h
    var s: Float32 = 0.0
    if a1[tid] > 0.0:
        for u in range(h):
            s += w[o_w2 + u * h + j] * d2[r * h + u]
    d1[tid] = s


# A weight's gradient, summed over the rows.
def head_grad_kernel[
    LT: TensorLayout
](
    x: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    start: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    a1: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    go: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d1: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d2: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, e32: Int32, length32: Int32, rows32: Int32,
):
    comptime assert x.flat_rank == 1, "rows"
    var d = Int(d32)
    var h = Int(h32)
    var e = Int(e32)
    var length = Int(length32)
    var rows = Int(rows32)
    var o_b1 = h * d
    var o_w2 = o_b1 + h
    var o_b2 = o_w2 + h * h
    var o_w3 = o_b2 + h
    var o_b3 = o_w3 + e * h
    var i = global_idx.x
    if i >= o_b3 + e:
        return
    var g: Float32 = 0.0
    if i < o_b1:
        var u = i // d
        var j = i % d
        for r in range(rows):
            var frame = Int(start[r // length]) + r % length
            g += d1[r * h + u] * x[frame * d + j]
    elif i < o_w2:
        var u = i - o_b1
        for r in range(rows):
            g += d1[r * h + u]
    elif i < o_b2:
        var u = (i - o_w2) // h
        var j = (i - o_w2) % h
        for r in range(rows):
            g += d2[r * h + u] * a1[r * h + j]
    elif i < o_w3:
        var u = i - o_b2
        for r in range(rows):
            g += d2[r * h + u]
    elif i < o_b3:
        var k = (i - o_w3) // h
        var u = (i - o_w3) % h
        for r in range(rows):
            g += go[r * e + k] * a2[r * h + u]
    else:
        var k = i - o_b3
        for r in range(rows):
            g += go[r * e + k]
    grad[i] = g


# Head.learn on the GPU: `steps` batches of `windows` windows. The rate
# as there (`rate` times it: 0 for the check); Adam's moments begin anew.
# The mean loss of the last 20 batches.
def head_gpu(
    mut head: Head, z: List[Float64], a: List[Int], steps: Int, windows: Int,
    seed: UInt64, rate: Float64, mut keep: List[Float32],
) raises -> Float64:
    var d = head.d
    var h = head.h
    var e = head.e
    var size = head.size
    var n = len(a)
    var length = min(48, n // 2)
    var rows = windows * length
    var span = n - length
    var xs = head.whitened(z, n)
    var xf = List[Float32](length=n * d, fill=0.0)
    for i in range(n * d):
        xf[i] = Float32(xs[i])
    var seg = List[Int32](length=n, fill=0)
    for i in range(1, n):
        seg[i] = seg[i - 1] + Int32(1 if (a[i] & 8) != 0 else 0)
    var wf = List[Float32](length=size, fill=0.0)
    for i in range(size):
        wf[i] = Float32(head.w[i])
    var lf = List[Float32](length=rows, fill=0.0)
    var key = mix(seed ^ 0x57E9)

    var ctx = DeviceContext()
    var lx = row_major(n * d)
    var ls = row_major(n)
    var lw = row_major(size)
    var lwd = row_major(windows)
    var lr = row_major(rows)
    var lh = row_major(rows * h)
    var lo = row_major(rows * e)
    var bx = ctx.enqueue_create_buffer[.float32](n * d)
    var bseg = ctx.enqueue_create_buffer[.int32](n)
    var bw = ctx.enqueue_create_buffer[.float32](size)
    var bg = ctx.enqueue_create_buffer[.float32](size)
    var bm = ctx.enqueue_create_buffer[.float32](size)
    var bv = ctx.enqueue_create_buffer[.float32](size)
    var bstart = ctx.enqueue_create_buffer[.int32](windows)
    var ba1 = ctx.enqueue_create_buffer[.float32](rows * h)
    var ba2 = ctx.enqueue_create_buffer[.float32](rows * h)
    var bd1 = ctx.enqueue_create_buffer[.float32](rows * h)
    var bd2 = ctx.enqueue_create_buffer[.float32](rows * h)
    var bo = ctx.enqueue_create_buffer[.float32](rows * e)
    var bgo = ctx.enqueue_create_buffer[.float32](rows * e)
    var bloss = ctx.enqueue_create_buffer[.float32](rows)
    ctx.enqueue_copy(dst_buf=bx, src_ptr=xf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bseg, src_ptr=seg.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bw, src_ptr=wf.unsafe_ptr())
    ctx.synchronize()
    held(xf)
    bm.enqueue_fill(0.0)
    bv.enqueue_fill(0.0)

    comptime draw = head_draw_kernel[type_of(lwd)]
    comptime first = head_first_kernel[type_of(lx)]
    comptime second = head_second_kernel[type_of(lw)]
    comptime out = head_out_kernel[type_of(lw)]
    comptime pair = head_pair_kernel[type_of(lo)]
    comptime back2 = head_back2_kernel[type_of(lw)]
    comptime back1 = head_back1_kernel[type_of(lw)]
    comptime grads = head_grad_kernel[type_of(lx)]
    comptime adam = adam_kernel[type_of(lw)]
    var d32 = Int32(d)
    var h32 = Int32(h)
    var e32 = Int32(e)
    var l32 = Int32(length)
    var r32 = Int32(rows)
    var total = 0.0
    var counted = 0
    for st in range(steps):
        # (the pairs this batch has, for the mean: none spans two episodes)
        var pairs = 0
        for wd in range(windows):
            var s0 = head_start(key, st, wd, span)
            for i in range(length):
                for j in range(i + 1, min(length, i + head.reach + 1)):
                    if seg[s0 + i] == seg[s0 + j]:
                        pairs += 1
        if pairs == 0:
            continue
        ctx.enqueue_function[draw](
            TileTensor(bstart, lwd), key, Int32(st), Int32(span), Int32(windows),
            grid_dim=ceildiv(windows, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[first](
            TileTensor(bx, lx).as_imm(), TileTensor(bw, lw).as_imm(),
            TileTensor(bstart, lwd).as_imm(), TileTensor(ba1, lh),
            d32, h32, l32, r32,
            grid_dim=ceildiv(rows * h, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[second](
            TileTensor(bw, lw).as_imm(), TileTensor(ba1, lh).as_imm(),
            TileTensor(ba2, lh), d32, h32, r32,
            grid_dim=ceildiv(rows * h, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[out](
            TileTensor(bw, lw).as_imm(), TileTensor(ba2, lh).as_imm(),
            TileTensor(bo, lo), d32, h32, e32, r32,
            grid_dim=ceildiv(rows * e, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[pair](
            TileTensor(bo, lo).as_imm(), TileTensor(bseg, ls).as_imm(),
            TileTensor(bstart, lwd).as_imm(), TileTensor(bgo, lo),
            TileTensor(bloss, lr),
            e32, l32, Int32(head.reach), r32, Float32(head.tau), Float32(pairs),
            grid_dim=ceildiv(rows * e, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[back2](
            TileTensor(bw, lw).as_imm(), TileTensor(ba2, lh).as_imm(),
            TileTensor(bgo, lo).as_imm(), TileTensor(bd2, lh),
            d32, h32, e32, r32,
            grid_dim=ceildiv(rows * h, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[back1](
            TileTensor(bw, lw).as_imm(), TileTensor(ba1, lh).as_imm(),
            TileTensor(bd2, lh).as_imm(), TileTensor(bd1, lh),
            d32, h32, r32,
            grid_dim=ceildiv(rows * h, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[grads](
            TileTensor(bx, lx).as_imm(), TileTensor(bstart, lwd).as_imm(),
            TileTensor(ba1, lh).as_imm(), TileTensor(ba2, lh).as_imm(),
            TileTensor(bgo, lo).as_imm(), TileTensor(bd1, lh).as_imm(),
            TileTensor(bd2, lh).as_imm(), TileTensor(bg, lw),
            d32, h32, e32, l32, r32,
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
        )
        var step_rate = 1.0e-3 * rate
        if st * 10 > steps * 6:
            step_rate *= 0.5
        if st * 100 > steps * 85:
            step_rate *= 0.4
        var c1 = Float32(1.0 - 0.9 ** (st + 1))
        var c2 = Float32(1.0 - 0.999 ** (st + 1))
        ctx.enqueue_function[adam](
            TileTensor(bg, lw).as_imm(), TileTensor(bw, lw),
            TileTensor(bm, lw), TileTensor(bv, lw),
            Int32(size), Float32(step_rate), c1, c2,
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
        )
        if st >= steps - 20:
            ctx.enqueue_copy(dst_ptr=lf.unsafe_ptr(), src_buf=bloss)
            ctx.synchronize()
            var sum = 0.0
            for i in range(rows):
                sum += Float64(lf[i])
            total += sum / Float64(pairs)
            counted += 1
        elif st % 64 == 63:
            ctx.synchronize()
    ctx.enqueue_copy(dst_ptr=wf.unsafe_ptr(), src_buf=bw)
    if len(keep) == size:
        ctx.enqueue_copy(dst_ptr=keep.unsafe_ptr(), src_buf=bg)
    ctx.synchronize()
    for i in range(size):
        head.w[i] = Float64(wf[i])
    return total / Float64(max(counted, 1))


# A list handed to the GPU by its pointer lives until this: a list is
# given back after its last use, and taking its pointer for a copy that
# has not been made yet is not one the copy waits for. (head_gpu's
# frames were so given back before their copy: what the head then
# learned from hung on what else had been allocated.)
def held(x: List[Float32]):
    pass


def held_whole(x: List[Int32]):
    pass


# The planner's search on the GPU (predictor_plan_gpu): Model.plan's tree
# in Float32, a level's guesses at a time, then every guess costed at
# once; the costs summed along the sequences and the cheapest chosen
# here, as there. A node of level l (1 the first actions) is c, its
# parent c // 4 of the level before, its action c % 4; the levels lie one
# after another.
comptime PLACES = 256


def level_at(level: Int) -> Int:
    return ((1 << (2 * level)) - 4) // 3


def plan_hidden_kernel[
    LT: TensorLayout
](
    root: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    lat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    after: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rstate: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    states: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, level32: Int32, s32: Int32,
):
    comptime assert root.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var emb = Int(emb32)
    var hid = Int(hid32)
    var level = Int(level32)
    var S = Int(s32)
    var tid = global_idx.x
    if tid >= (1 << (2 * level)) * hid:
        return
    var c = tid // hid
    var u = tid % hid
    var nin = hist * d + emb
    var o_e = hid * nin + hid + ACTIONS * d * hid + ACTIONS * d
    var row = u * nin
    var s = w[hid * nin + u]
    for q in range(hist):
        var m = level - hist + q
        if m >= 1:
            var base = (level_at(m) + (c >> (2 * (level - m)))) * d
            for k in range(d):
                s += w[row + q * d + k] * lat[base + k]
        else:
            var base = (hist - 1 + m) * d
            for k in range(d):
                s += w[row + q * d + k] * root[base + k]
    for j in range(emb):
        s += w[row + hist * d + j] * w[o_e + (c & 3) * emb + j]
    # (the carried state of the node guessed from: the root's, or its
    # parent's a step on)
    if S > 0:
        if level >= 2:
            var base = (level_at(level - 1) + (c >> 2)) * S
            for j in range(S):
                s += rw[u * S + j] * states[base + j]
        else:
            for j in range(S):
                s += rw[u * S + j] * rstate[j]
    after[tid] = gelu32(s)


# The carried state of a level's nodes: their parent's, a step on by the
# latent guessed for them.
def plan_state_kernel[
    LT: TensorLayout
](
    lat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rstate: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    states: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hid32: Int32, level32: Int32, s32: Int32,
):
    comptime assert lat.flat_rank == 1, "rows"
    var d = Int(d32)
    var S = Int(s32)
    var level = Int(level32)
    var tid = global_idx.x
    if tid >= (1 << (2 * level)) * S:
        return
    var c = tid // S
    var u = tid % S
    var zat = (level_at(level) + c) * d
    var stride = d + S + 1
    var G = S * stride
    var rr = Int(hid32) * S + u * stride
    var ru = rr + G
    var rn = ru + G
    var ar = rw[rr + d + S]
    var au = rw[ru + d + S]
    var cx = rw[rn + d + S]
    var ch = rw[Int(hid32) * S + 3 * G + u]
    for j in range(d):
        var x = lat[zat + j]
        ar += rw[rr + j] * x
        au += rw[ru + j] * x
        cx += rw[rn + j] * x
    var mine: Float32
    if level >= 2:
        var base = (level_at(level - 1) + (c >> 2)) * S
        for j in range(S):
            var x = states[base + j]
            ar += rw[rr + d + j] * x
            au += rw[ru + d + j] * x
            ch += rw[rn + d + j] * x
        mine = states[base + u]
    else:
        for j in range(S):
            var x = rstate[j]
            ar += rw[rr + d + j] * x
            au += rw[ru + d + j] * x
            ch += rw[rn + d + j] * x
        mine = rstate[u]
    var q = sigmoid32(au)
    var nw = tanh(cx + sigmoid32(ar) * ch)
    states[(level_at(level) + c) * S + u] = (1.0 - q) * nw + q * mine


def plan_out_kernel[
    LT: TensorLayout
](
    root: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    after: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    lat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, level32: Int32,
    per: Int32, residual: Int32,
):
    comptime assert root.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var hid = Int(hid32)
    var level = Int(level32)
    var tid = global_idx.x
    if tid >= (1 << (2 * level)) * d:
        return
    var c = tid // d
    var k = tid % d
    var nin = hist * d + Int(emb32)
    var layer = (c & 3) * d if per != 0 else 0
    var o_w2 = hid * nin + hid
    var o_b2 = o_w2 + ACTIONS * d * hid
    var o_c = o_b2 + ACTIONS * d + ACTIONS * Int(emb32)
    var s = w[o_b2 + layer + k]
    var row = o_w2 + (layer + k) * hid
    for u in range(hid):
        s += w[row + u] * after[c * hid + u]
    if residual != 0:
        var was: Float32
        if level >= 2:
            was = lat[(level_at(level - 1) + (c >> 2)) * d + k]
        else:
            was = root[(hist - 1) * d + k]
        s = was + w[o_c + k] * s
    lat[(level_at(level) + c) * d + k] = s


# The head's first layer of every guess, whitened on the way.
def plan_first_kernel[
    LT: TensorLayout
](
    lat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    white: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a1: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, h32: Int32, rows: Int32,
):
    comptime assert lat.flat_rank == 1, "rows"
    var d = Int(d32)
    var h = Int(h32)
    var tid = global_idx.x
    if tid >= Int(rows) * h:
        return
    var r = tid // h
    var u = tid % h
    # (white: W1 with the whitening in it, h x d, then its offsets, h)
    var s = w[h * d + u] + white[h * d + u]
    for j in range(d):
        s += white[u * d + j] * lat[r * d + j]
    a1[tid] = max(s, 0.0)


# What a guess costs by itself: its distance to the goal (the head's, or
# the latent's squared) and the places been at it is near.
def plan_cost_kernel[
    LT: TensorLayout
](
    lat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    o: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    goal: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    seen: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    local: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, e32: Int32, rows: Int32, by_head: Int32, places: Int32,
    near2: Float32, charge: Float32, place32: Int32,
    fear: ImmTileTensor[.float32, LT, ImmUntrackedOrigin], feared: Int32, flee: Float32,
    aim: Int32,
):
    comptime assert lat.flat_rank == 1, "rows"
    var d = Int(d32)
    var e = Int(e32)
    var n = global_idx.x
    if n >= Int(rows):
        return
    # (fear: the see head's rows of the tiles near his own)
    var dread: Float32 = 0.0
    for t in range(Int(feared)):
        var base = t * (d + 1)
        var logit = fear[base + d]
        for q in range(Int(place32), d):
            logit += fear[base + q] * lat[n * d + q]
        dread += Float32(1.0) / (1.0 + exp(-logit))
    var far: Float32 = 0.0
    if aim == 0:
        # (no goal: predictor_lives, the heads' gain added by the host)
        far = 0.0
    elif by_head != 0:
        far = 1.0e-8
        for k in range(e):
            var x = o[n * e + k] - goal[d + k]
            far += x * x
        far = sqrt(far)
    else:
        for k in range(d):
            var x = lat[n * d + k] - goal[k]
            far += x * x
    var times: Float32 = 0.0
    for p in range(Int(places)):
        var s: Float32 = 0.0
        for k in range(Int(place32) if place32 > 0 else d):
            var x = lat[n * d + k] - seen[p * d + k]
            s += x * x
        if s < near2:
            times += 1.0
    local[n] = far + charge * times + flee * dread
    local[Int(rows) + n] = times
    local[2 * Int(rows) + n] = dread


# What the eat term's heads say of a guess, for the planner with no goal
# (predictor_lives): for each action from it, that it eats and that it
# gets him caught (8 numbers), then the most that lies ahead of an
# action there (pellets to come, `inv` times the third head, less `die`
# times the fourth).
def plan_live_kernel[
    LT: TensorLayout
](
    lat: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    hw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    told: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, rows: Int32, die: Float32, inv: Float32, nearw: Float32,
):
    comptime assert lat.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = global_idx.x
    if n >= Int(rows):
        return
    var most: Float32 = 0.0
    for act in range(4):
        var s0: Float32 = 0.0
        var s1: Float32 = 0.0
        var s2: Float32 = 0.0
        var s3: Float32 = 0.0
        var s4: Float32 = 0.0
        for k in range(5):
            var base = (k * 4 + act) * (d + 1)
            var logit = hw[base + d]
            for q in range(d):
                logit += hw[base + q] * lat[n * d + q]
            var p_: Float32 = Float32(1.0) / (1.0 + exp(-logit))
            if k == 0:
                s0 = p_
            elif k == 1:
                s1 = p_
            elif k == 2:
                s2 = p_
            elif k == 3:
                s3 = p_
            else:
                s4 = p_
        told[9 * n + 2 * act] = s0
        told[9 * n + 2 * act + 1] = s1
        var q_: Float32 = s2 * inv + nearw * s4 - die * s3
        if act == 0 or q_ > most:
            most = q_
    told[9 * n + 8] = most


struct GpuPlan(Movable):
    var ctx: DeviceContext
    var horizon: Int
    var nodes: Int
    var broot: DeviceBuffer[DType.float32]
    var blat: DeviceBuffer[DType.float32]
    var bw: DeviceBuffer[DType.float32]
    var bafter: DeviceBuffer[DType.float32]
    var bhw: DeviceBuffer[DType.float32]
    var bwhite: DeviceBuffer[DType.float32]
    var ba1: DeviceBuffer[DType.float32]
    var ba2: DeviceBuffer[DType.float32]
    var bo: DeviceBuffer[DType.float32]
    var bgoal: DeviceBuffer[DType.float32]
    var bseen: DeviceBuffer[DType.float32]
    var blocal: DeviceBuffer[DType.float32]
    var root: List[Float32]
    var goal: List[Float32]
    var seen: List[Float32]
    var local: List[Float32]
    var h: Int
    var e: Int
    # The carried state's weights, the root's state and the nodes' (one
    # number each where there is none).
    var brw: DeviceBuffer[DType.float32]
    var brstate: DeviceBuffer[DType.float32]
    var bstates: DeviceBuffer[DType.float32]
    var rstate: List[Float32]
    var bfear: DeviceBuffer[DType.float32]
    var feared: Int
    # The eat term's heads' rows and what they say of the nodes.
    var bheads: DeviceBuffer[DType.float32]
    var blived: DeviceBuffer[DType.float32]
    var lived: List[Float32]
    var headed: Int

    # The buffers for `horizon`, the model's weights as they are now and
    # its head's (the whitening folded into the first layer) put there.
    def __init__(out self, model: Model, horizon: Int) raises:
        var d = model.d
        var hid = model.hid
        self.horizon = horizon
        self.nodes = level_at(horizon + 1)
        var ready = model.head.ready
        self.h = model.head.h if ready else 1
        self.e = model.head.e if ready else 1
        var h = self.h
        var e = self.e
        var nodes = self.nodes
        self.ctx = DeviceContext()
        self.broot = self.ctx.enqueue_create_buffer[.float32](model.hist * d)
        self.blat = self.ctx.enqueue_create_buffer[.float32](nodes * d)
        self.bw = self.ctx.enqueue_create_buffer[.float32](model.size)
        self.bafter = self.ctx.enqueue_create_buffer[.float32]((1 << (2 * horizon)) * hid)
        var hsize = model.head.size if ready else 1
        self.bhw = self.ctx.enqueue_create_buffer[.float32](hsize)
        self.bwhite = self.ctx.enqueue_create_buffer[.float32](h * d + h)
        self.ba1 = self.ctx.enqueue_create_buffer[.float32](nodes * h)
        self.ba2 = self.ctx.enqueue_create_buffer[.float32](nodes * h)
        self.bo = self.ctx.enqueue_create_buffer[.float32](nodes * e)
        self.bgoal = self.ctx.enqueue_create_buffer[.float32](d + e)
        self.bseen = self.ctx.enqueue_create_buffer[.float32](PLACES * d)
        self.blocal = self.ctx.enqueue_create_buffer[.float32](3 * nodes)
        var near = model.near_tiles()
        self.feared = len(near)
        var ff = List[Float32](length=max(len(near), 1) * (d + 1), fill=0.0)
        for i in range(len(near)):
            for q in range(d + 1):
                ff[i * (d + 1) + q] = Float32(model.sw[near[i] * (d + 1) + q])
            ff[i * (d + 1) + d] -= Float32(log(model.see_up))
        self.bfear = self.ctx.enqueue_create_buffer[.float32](len(ff))
        self.ctx.enqueue_copy(dst_buf=self.bfear, src_ptr=ff.unsafe_ptr())
        self.ctx.synchronize()
        held(ff)
        self.headed = 20 * (d + 1) if len(model.ew) >= 20 * (d + 1) else 0
        var hh = List[Float32](length=20 * (d + 1), fill=0.0)
        for i in range(self.headed):
            hh[i] = Float32(model.ew[i])
        self.bheads = self.ctx.enqueue_create_buffer[.float32](len(hh))
        self.ctx.enqueue_copy(dst_buf=self.bheads, src_ptr=hh.unsafe_ptr())
        self.ctx.synchronize()
        held(hh)
        self.blived = self.ctx.enqueue_create_buffer[.float32](9 * nodes)
        self.lived = List[Float32](length=9 * nodes, fill=0.0)
        self.root = List[Float32](length=model.hist * d, fill=0.0)
        self.goal = List[Float32](length=d + e, fill=0.0)
        self.seen = List[Float32](length=PLACES * d, fill=0.0)
        self.local = List[Float32](length=3 * nodes, fill=0.0)
        var wf = List[Float32](length=model.size, fill=0.0)
        for i in range(model.size):
            wf[i] = Float32(model.w[i])
        var hf = List[Float32](length=hsize, fill=0.0)
        var white = List[Float32](length=h * d + h, fill=0.0)
        if ready:
            for i in range(hsize):
                hf[i] = Float32(model.head.w[i])
            # W1 (white (z - mean)) = (W1 white) z - W1 white mean
            for u in range(h):
                var off = 0.0
                for j in range(d):
                    var s = 0.0
                    for k in range(d):
                        s += model.head.w[u * d + k] * model.head.white[k * d + j]
                    white[u * d + j] = Float32(s)
                    off -= s * model.head.mean[j]
                white[h * d + u] = Float32(off)
        var S = model.st
        self.brw = self.ctx.enqueue_create_buffer[.float32](max(model.rsize, 1))
        self.brstate = self.ctx.enqueue_create_buffer[.float32](max(S, 1))
        self.bstates = self.ctx.enqueue_create_buffer[.float32](max(nodes * S, 1))
        self.rstate = List[Float32](length=max(S, 1), fill=0.0)
        var rf = List[Float32](length=max(model.rsize, 1), fill=0.0)
        for i in range(model.rsize):
            rf[i] = Float32(model.rw[i])
        self.ctx.enqueue_copy(dst_buf=self.brw, src_ptr=rf.unsafe_ptr())
        self.ctx.synchronize()
        held(rf)
        self.ctx.enqueue_copy(dst_buf=self.bw, src_ptr=wf.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.bhw, src_ptr=hf.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.bwhite, src_ptr=white.unsafe_ptr())
        self.ctx.synchronize()
        held(wf)
        held(hf)
        held(white)
        self.ctx.synchronize()

    def plan(
        mut self, mut model: Model, window: List[Float64], goal: List[Float64],
    ) raises -> Int:
        var d = model.d
        var hid = model.hid
        var hist = model.hist
        var h = self.h
        var e = self.e
        var nodes = self.nodes
        var horizon = self.horizon
        var by_head = model.learnt and model.head.ready
        var places = len(model.seen) // d
        var avoiding = model.avoid > 0.0 and model.near2 > 0.0 and places > 0
        if not avoiding:
            places = 0
        for i in range(hist * d):
            self.root[i] = Float32(window[i])
        for k in range(d):
            self.goal[k] = Float32(goal[k])
        if by_head:
            var goal_at = List[Float64](length=e, fill=0.0)
            model.head.embed(goal, 0, goal_at)
            for k in range(e):
                self.goal[d + k] = Float32(goal_at[k])
        for i in range(places * d):
            self.seen[i] = Float32(model.seen[i])
        var lroot = row_major(hist * d)
        var llat = row_major(nodes * d)
        var lw = row_major(model.size)
        var lafter = row_major((1 << (2 * horizon)) * hid)
        var lhw = row_major(len(self.bhw))
        var lwhite = row_major(h * d + h)
        var lh = row_major(nodes * h)
        var lo = row_major(nodes * e)
        var lgoal = row_major(d + e)
        var lseen = row_major(PLACES * d)
        var llocal = row_major(3 * nodes)
        var lfear = row_major(max(self.feared, 1) * (d + 1))
        var S = model.st
        var lrw = row_major(max(model.rsize, 1))
        var lrs = row_major(max(S, 1))
        var lstates = row_major(max(nodes * S, 1))
        comptime statek = plan_state_kernel[type_of(llat)]
        for j in range(S):
            self.rstate[j] = Float32(model.live[j])
        self.ctx.enqueue_copy(dst_buf=self.brstate, src_ptr=self.rstate.unsafe_ptr())
        comptime hidden = plan_hidden_kernel[type_of(lroot)]
        comptime out = plan_out_kernel[type_of(lroot)]
        comptime first = plan_first_kernel[type_of(llat)]
        comptime second = head_second_kernel[type_of(lhw)]
        comptime third = head_out_kernel[type_of(lhw)]
        comptime cost = plan_cost_kernel[type_of(llat)]
        self.ctx.enqueue_copy(dst_buf=self.broot, src_ptr=self.root.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.bgoal, src_ptr=self.goal.unsafe_ptr())
        if places > 0:
            self.ctx.enqueue_copy(dst_buf=self.bseen, src_ptr=self.seen.unsafe_ptr())
        var d32 = Int32(d)
        var per: Int32 = 1 if model.per else 0
        var residual: Int32 = 1 if model.residual else 0
        for level in range(1, horizon + 1):
            var count = 1 << (2 * level)
            self.ctx.enqueue_function[hidden](
                TileTensor(self.broot, lroot).as_imm(), TileTensor(self.blat, llat).as_imm(),
                TileTensor(self.bw, lw).as_imm(), TileTensor(self.bafter, lafter),
                TileTensor(self.brw, lrw).as_imm(), TileTensor(self.brstate, lrs).as_imm(),
                TileTensor(self.bstates, lstates).as_imm(),
                d32, Int32(hist), Int32(model.emb), Int32(hid), Int32(level), Int32(S),
                grid_dim=ceildiv(count * hid, GBLOCK), block_dim=GBLOCK,
            )
            self.ctx.enqueue_function[out](
                TileTensor(self.broot, lroot).as_imm(), TileTensor(self.bw, lw).as_imm(),
                TileTensor(self.bafter, lafter).as_imm(), TileTensor(self.blat, llat),
                d32, Int32(hist), Int32(model.emb), Int32(hid), Int32(level),
                per, residual,
                grid_dim=ceildiv(count * d, GBLOCK), block_dim=GBLOCK,
            )
            if S > 0 and level < horizon:
                self.ctx.enqueue_function[statek](
                    TileTensor(self.blat, llat).as_imm(), TileTensor(self.brw, lrw).as_imm(),
                    TileTensor(self.brstate, lrs).as_imm(), TileTensor(self.bstates, lstates),
                    d32, Int32(hid), Int32(level), Int32(S),
                    grid_dim=ceildiv(count * S, GBLOCK), block_dim=GBLOCK,
                )
        if by_head:
            self.ctx.enqueue_function[first](
                TileTensor(self.blat, llat).as_imm(), TileTensor(self.bwhite, lwhite).as_imm(),
                TileTensor(self.bhw, lhw).as_imm(), TileTensor(self.ba1, lh),
                d32, Int32(h), Int32(nodes),
                grid_dim=ceildiv(nodes * h, GBLOCK), block_dim=GBLOCK,
            )
            self.ctx.enqueue_function[second](
                TileTensor(self.bhw, lhw).as_imm(), TileTensor(self.ba1, lh).as_imm(),
                TileTensor(self.ba2, lh), d32, Int32(h), Int32(nodes),
                grid_dim=ceildiv(nodes * h, GBLOCK), block_dim=GBLOCK,
            )
            self.ctx.enqueue_function[third](
                TileTensor(self.bhw, lhw).as_imm(), TileTensor(self.ba2, lh).as_imm(),
                TileTensor(self.bo, lo), d32, Int32(h), Int32(e), Int32(nodes),
                grid_dim=ceildiv(nodes * e, GBLOCK), block_dim=GBLOCK,
            )
        var living = model.lives > 0 and self.headed > 0
        var unit_ = 1.0 if (by_head or living) else model.step2
        if living:
            comptime livek = plan_live_kernel[type_of(llat)]
            self.ctx.enqueue_function[livek](
                TileTensor(self.blat, llat).as_imm(),
                TileTensor(self.bheads, row_major(20 * (d + 1))).as_imm(),
                TileTensor(self.blived, row_major(9 * nodes)),
                d32, Int32(nodes), Float32(model.die), Float32(model.ahead / (1.0 - model.gamma)),
                Float32(model.nearw),
                grid_dim=ceildiv(nodes, GBLOCK), block_dim=GBLOCK,
            )
            self.ctx.enqueue_copy(dst_ptr=self.lived.unsafe_ptr(), src_buf=self.blived)
        self.ctx.enqueue_function[cost](
            TileTensor(self.blat, llat).as_imm(), TileTensor(self.bo, lo).as_imm(),
            TileTensor(self.bgoal, lgoal).as_imm(), TileTensor(self.bseen, lseen).as_imm(),
            TileTensor(self.blocal, llocal),
            d32, Int32(e), Int32(nodes), Int32(1 if by_head else 0), Int32(places),
            Float32(model.near2), Float32(model.avoid * unit_), Int32(model.place),
            TileTensor(self.bfear, lfear).as_imm(),
            Int32(self.feared if model.flee > 0.0 else 0), Float32(model.flee * unit_),
            Int32(0 if living else 1),
            grid_dim=ceildiv(nodes, GBLOCK), block_dim=GBLOCK,
        )
        self.ctx.enqueue_copy(dst_ptr=self.local.unsafe_ptr(), src_buf=self.blocal)
        self.ctx.synchronize()
        # The costs along the sequences, a level's from the one before.
        var costs = List[Float64](length=nodes, fill=0.0)
        for level in range(1, horizon + 1):
            var at = level_at(level)
            for c in range(1 << (2 * level)):
                var before = costs[level_at(level - 1) + (c >> 2)] if level > 1 else 0.0
                var own = Float64(self.local[at + c])
                if living:
                    # The step's gain read from the latent it is taken
                    # from (the first from the frame he sees), and after
                    # the last what lies ahead of the guess.
                    var act = c & 3
                    var gained: Float64
                    if level == 1:
                        gained = model.gain(window, hist * d - d, act)
                        if model.toward > 0.0:
                            gained += model.toward * model.said(window, hist * d - d, 6, act)
                    else:
                        var par = level_at(level - 1) + (c >> 2)
                        gained = (Float64(self.lived[9 * par + 2 * act])
                                  - model.die * Float64(self.lived[9 * par + 2 * act + 1]))
                    own -= (model.gamma ** Float64(level - 1)) * gained
                    if level == horizon:
                        own -= (model.gamma ** Float64(horizon)) * Float64(
                            self.lived[9 * (at + c) + 8])
                costs[at + c] = before + own
                model.hits += Int(self.local[nodes + at + c])
                model.feared += Float64(self.local[2 * nodes + at + c])
        var last = level_at(horizon)
        var best = -1
        for c in range(1 << (2 * horizon)):
            if ((model.barred >> (c >> (2 * (horizon - 1)))) & 1) != 0:
                continue
            var shift = 2 * (horizon - 1)
            if best < 0 or (costs[last + c] + model.lean[c >> shift]
                            < costs[last + best] + model.lean[best >> shift]):
                best = c
        if best < 0:
            best = 0
        model.parts[0] = costs[last + best]
        return best >> (2 * (horizon - 1))


# The encoder on the GPU (encoder_gpu_open ..): examples/snn_train's
# network as encoder.ent runs it, a batch's frames at once, in Float32, a
# thread a number. A frame's sight is read from pacman.bin's bytes there;
# the weights lie a hidden neuron a row (its inputs' then the hidden
# neurons', nought and masked where there is no synapse), then the
# readouts' (a readout a row), then their biases.
# The sight's bit a row of the see head reads: `code` the bit of a tile
# (predictor_see's channel), 256 times the bits a tile has and 65536
# times the rows a tile has (predictor_colours: a row a ghost's colour,
# the bits one after the other from the channel's).
def see_bit(row: Int, code: Int) -> Int:
    var kinds = max(code >> 16, 1)
    return (row // kinds) * ((code >> 8) & 255) + (code & 255) + row % kinds


def sight_bit[
    LT: TensorLayout
](
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin], record: Int, channel: Int,
    record_bytes: Int,
) -> Float32:
    comptime assert bytes.flat_rank == 1, "rows"
    var byte = Int(bytes[32 + record * record_bytes + 12 + (channel >> 3)])
    return Float32((byte >> (channel & 7)) & 1)


# A measure: the weights as -1, 0 and +1 times a scale a row (with a file
# `tern.on` where the program runs). q is what the network runs on, w
# what Adam moves: a row's weights (a hidden neuron's, a readout's; those
# with a synapse) further from nought than 0.7 of the row's mean size
# become the mean size of those, with their sign, the others nought; the
# gradient of q is taken for w's. The biases as they are. on nought: q is
# w; 2 (a file `ternh.on`): the hidden neurons' rows alone, the
# readouts' as they are.
def enc_tern_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    mask: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    q: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    inputs32: Int32, hid32: Int32, classes32: Int32, on: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var classes = Int(classes32)
    var stride = Int(inputs32) + hid
    var o_out = hid * stride
    var r = global_idx.x
    if r > hid + classes:
        return
    var first = r * stride
    var count = stride
    if r >= hid:
        first = o_out + (r - hid) * hid
        count = hid
    if r == hid + classes:
        count = classes
    if on == 0 or r == hid + classes or (on == 2 and r >= hid):
        for i in range(count):
            q[first + i] = w[first + i]
        return
    var all: Float32 = 0.0
    var n: Float32 = 0.0
    for i in range(count):
        if mask[first + i] != 0.0:
            all += abs(w[first + i])
            n += 1.0
    var edge: Float32 = 0.0
    if n > 0.0:
        edge = 0.7 * all / n
    var big: Float32 = 0.0
    var m: Float32 = 0.0
    for i in range(count):
        if mask[first + i] != 0.0 and abs(w[first + i]) > edge:
            big += abs(w[first + i])
            m += 1.0
    var scale: Float32 = 0.0
    if m > 0.0:
        scale = big / m
    for i in range(count):
        var x = w[first + i]
        var y: Float32 = 0.0
        if mask[first + i] != 0.0 and abs(x) > edge:
            y = scale if x > 0.0 else -scale
        q[first + i] = y


# What a frame's inputs send into each hidden neuron, every step the
# same; and the potentials at rest.
def enc_input_kernel[
    LT: TensorLayout
](
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    iin: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    v: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    inputs32: Int32, hid32: Int32, record_bytes: Int32, frames: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var inputs = Int(inputs32)
    var hid = Int(hid32)
    var tid = global_idx.x
    if tid >= Int(frames) * hid:
        return
    var f = tid // hid
    var j = tid % hid
    var record = Int(seq[f])
    var row = j * (inputs + hid)
    var s: Float32 = 0.0
    for c in range(inputs):
        s += w[row + c] * sight_bit(bytes, record, c, Int(record_bytes))
    iin[tid] = s
    v[tid] = Float32(0.0)


# Step t of every frame: network.ent's propagate and integrate.
def enc_step_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    iin: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    v: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    z: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    psi: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    zb: ImmTileTensor[.uint32, LT, ImmUntrackedOrigin],
    inputs32: Int32, hid32: Int32, steps32: Int32, frames: Int32, t32: Int32,
    alpha: Float32, thr: Float32, gamma: Float32, bits: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var inputs = Int(inputs32)
    var hid = Int(hid32)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= Int(frames) * hid:
        return
    var f = tid // hid
    var j = tid % hid
    var s = iin[tid]
    if t > 0:
        var row = j * (inputs + hid) + inputs
        if bits != 0:
            # (the spikes of the step before as bits, enc_pack_kernel:
            # the weights of those that fired, in the same turn)
            var words = (hid + 31) // 32
            var wasb = (f * Int(steps32) + t - 1) * words
            for k in range(words):
                var word = Int(zb[wasb + k])
                while word != 0:
                    s += w[row + k * 32 + count_trailing_zeros(word)]
                    word &= word - 1
        else:
            var was = (f * Int(steps32) + t - 1) * hid
            for i in range(hid):
                s += w[row + i] * z[was + i]
    var x = alpha * v[tid] + s
    var near = 1.0 - abs(x - thr) / thr
    var at = (f * Int(steps32) + t) * hid + j
    var fired: Float32 = 0.0
    if gamma < 0.0:
        # (a measure: no spikes, network.ent's integrate with Net.gamma
        # below nought)
        fired = min(max(x / thr, 0.0), 1.0)
        var slope: Float32 = 0.0
        if x > 0.0 and x < thr:
            slope = 1.0 / thr
        psi[at] = slope
    else:
        psi[at] = gamma * max(near, 0.0) / thr
        if x >= thr:
            fired = 1.0
            x -= thr
    z[at] = fired
    v[tid] = x


# A measure (with a file `bits.on` where the program runs): step t's
# spikes of every frame 32 to a word, a neuron a bit, for the sums over
# them to read.
def enc_pack_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    zb: MutTileTensor[.uint32, LT, MutUntrackedOrigin],
    hid32: Int32, steps32: Int32, frames: Int32, t32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var words = (hid + 31) // 32
    var tid = global_idx.x
    if tid >= Int(frames) * words:
        return
    var f = tid // words
    var k = tid % words
    var at = (f * Int(steps32) + Int(t32)) * hid + k * 32
    var word = 0
    for b in range(min(32, hid - k * 32)):
        if z[at + b] != 0.0:
            word |= 1 << b
    zb[(f * Int(steps32) + Int(t32)) * words + k] = UInt32(word)


# The readouts over a frame's steps, and their mean: the latent.
def enc_read_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    lat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    zb: ImmTileTensor[.uint32, LT, ImmUntrackedOrigin],
    inputs32: Int32, hid32: Int32, classes32: Int32, steps32: Int32, frames: Int32,
    kappa: Float32, bits: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var classes = Int(classes32)
    var steps = Int(steps32)
    var tid = global_idx.x
    if tid >= Int(frames) * classes:
        return
    var f = tid // classes
    var k = tid % classes
    var o_out = hid * (Int(inputs32) + hid)
    var bias = w[o_out + classes * hid + k]
    var y: Float32 = 0.0
    var vote: Float32 = 0.0
    for t in range(steps):
        var s: Float32 = 0.0
        if bits != 0:
            var words = (hid + 31) // 32
            for m in range(words):
                var word = Int(zb[(f * steps + t) * words + m])
                while word != 0:
                    s += w[o_out + k * hid + m * 32 + count_trailing_zeros(word)]
                    word &= word - 1
        else:
            var at = (f * steps + t) * hid
            for j in range(hid):
                s += w[o_out + k * hid + j] * z[at + j]
        y = kappa * y + s + bias
        vote += y
    lat[tid] = vote / Float32(steps)


# 1 + kappa + .. : what an error of every step comes to at step t, going
# back from the last (bptt.ent's ybar over the error).
def after_sum(kappa: Float32, steps: Int, t: Int) -> Float32:
    var s: Float32 = 0.0
    for _ in range(steps - t):
        s = 1.0 + kappa * s
    return s


# Step t backwards: bptt.ent's zbar and vbar (vbar's row `steps` nought).
def enc_back_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    psi: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    vbar: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    inputs32: Int32, hid32: Int32, classes32: Int32, steps32: Int32, frames: Int32,
    t32: Int32, alpha: Float32, kappa: Float32, through: Float32,
):
    comptime assert w.flat_rank == 1, "rows"
    var inputs = Int(inputs32)
    var hid = Int(hid32)
    var classes = Int(classes32)
    var steps = Int(steps32)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= Int(frames) * hid:
        return
    var f = tid // hid
    var j = tid % hid
    var o_out = hid * (inputs + hid)
    var out: Float32 = 0.0
    for k in range(classes):
        out += w[o_out + k * hid + j] * gz[f * classes + k]
    out *= after_sum(kappa, steps, t) / Float32(steps)
    var next = (f * (steps + 1) + t + 1) * hid
    var rec: Float32 = 0.0
    for m in range(hid):
        rec += w[m * (inputs + hid) + inputs + j] * vbar[next + m]
    var zbar = out + through * rec
    vbar[(f * (steps + 1) + t) * hid + j] = (
        psi[(f * steps + t) * hid + j] * zbar
        + alpha * vbar[next + j]
    )


# A weight's gradient, summed over the batch's frames and steps.
def enc_grad_kernel[
    LT: TensorLayout
](
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    gz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    vbar: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    mask: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    zb: ImmTileTensor[.uint32, LT, ImmUntrackedOrigin],
    inputs32: Int32, hid32: Int32, classes32: Int32, steps32: Int32, frames32: Int32,
    record_bytes: Int32, kappa: Float32, bits: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var words = (Int(hid32) + 31) // 32
    var inputs = Int(inputs32)
    var hid = Int(hid32)
    var classes = Int(classes32)
    var steps = Int(steps32)
    var frames = Int(frames32)
    var stride = inputs + hid
    var o_out = hid * stride
    var o_bias = o_out + classes * hid
    var i = global_idx.x
    if i >= o_bias + classes:
        return
    var g: Float32 = 0.0
    if i < o_out:
        var j = i // stride
        var c = i % stride
        if mask[i] != 0.0:
            if c < inputs:
                for f in range(frames):
                    if sight_bit(bytes, Int(seq[f]), c, Int(record_bytes)) != 0.0:
                        for t in range(steps):
                            g += vbar[(f * (steps + 1) + t) * hid + j]
            elif bits != 0:
                var kw = (c - inputs) >> 5
                var kb = (c - inputs) & 31
                for f in range(frames):
                    for t in range(1, steps):
                        if (Int(zb[(f * steps + t - 1) * words + kw]) >> kb) & 1 != 0:
                            g += vbar[(f * (steps + 1) + t) * hid + j]
            else:
                for f in range(frames):
                    for t in range(1, steps):
                        g += vbar[(f * (steps + 1) + t) * hid + j] * z[(f * steps + t - 1) * hid + c - inputs]
    elif i < o_bias:
        var k = (i - o_out) // hid
        var j = (i - o_out) % hid
        for f in range(frames if mask[i] != 0.0 else 0):
            var err = gz[f * classes + k] / Float32(steps)
            for t in range(steps):
                if bits != 0:
                    if (Int(zb[(f * steps + t) * words + (j >> 5)]) >> (j & 31)) & 1 != 0:
                        g += err * after_sum(kappa, steps, t)
                else:
                    g += err * after_sum(kappa, steps, t) * z[(f * steps + t) * hid + j]
    else:
        var k = i - o_bias
        var all: Float32 = 0.0
        for t in range(steps):
            all += after_sum(kappa, steps, t)
        for f in range(frames):
            g += gz[f * classes + k] / Float32(steps) * all
    grad[i] = g


# Each hidden neuron's spikes of the batch, added to those before.
def enc_rate_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rates: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hid32: Int32, steps32: Int32, frames: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var hid = Int(hid32)
    var j = global_idx.x
    if j >= hid:
        return
    var s = rates[j]
    for r in range(Int(frames) * Int(steps32)):
        s += z[r * hid + j]
    rates[j] = s


# ---- A measure: the encoder as a small convolutional network ----------
#
# In the spiking network's place (encoder_gpu_conv, after the open): two
# stacks side by side, as the two encoders in one are. The first sees
# the walls alone (a tile's first channel) and gives the latent's first
# `place` dimensions, the second sees all of a tile's channels and gives
# the others. A stack: three layers of 3 by 3 filters over the side by
# side tiles (nought beyond the edge), ReLU after each, and all of the
# third layer's tiles and channels into its dimensions, linear. No
# steps: a frame goes through once. The weights in bw, a stack after the
# other: filters (out, tap, in) and biases of each layer, then the
# dimensions' rows and biases.

# A frame's sight as numbers, a row a frame.
def conv_in_kernel[
    LT: TensorLayout
](
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    x: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    inputs32: Int32, record_bytes: Int32, frames: Int32,
):
    comptime assert x.flat_rank == 1, "rows"
    var inputs = Int(inputs32)
    var tid = global_idx.x
    if tid >= Int(frames) * inputs:
        return
    var f = tid // inputs
    var c = tid % inputs
    x[tid] = sight_bit(bytes, Int(seq[f]), c, Int(record_bytes))


# A layer of filters: `cin` of the input's `stride` channels a tile in,
# `cout` out, ReLU.
def conv_fwd_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    xin: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    xout: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, side32: Int32, stride32: Int32, cin32: Int32, cout32: Int32,
    woff32: Int32, boff32: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var side = Int(side32)
    var stride = Int(stride32)
    var cin = Int(cin32)
    var cout = Int(cout32)
    var tiles = side * side
    var tid = global_idx.x
    if tid >= Int(frames) * tiles * cout:
        return
    var co = tid % cout
    var p = (tid // cout) % tiles
    var f = tid // (cout * tiles)
    var py = p // side
    var px = p % side
    var y = w[Int(boff32) + co]
    for tap in range(9):
        var qy = py + tap // 3 - 1
        var qx = px + tap % 3 - 1
        if qy >= 0 and qy < side and qx >= 0 and qx < side:
            var src = (f * tiles + qy * side + qx) * stride
            var row = Int(woff32) + (co * 9 + tap) * cin
            for ci in range(cin):
                y += w[row + ci] * xin[src + ci]
    xout[tid] = max(y, 0.0)


# The stack's dimensions from its last layer, linear.
def conv_fc_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    xin: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    lat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, n32: Int32, dims32: Int32, woff32: Int32, boff32: Int32,
    loff32: Int32, classes32: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var n = Int(n32)
    var dims = Int(dims32)
    var tid = global_idx.x
    if tid >= Int(frames) * dims:
        return
    var f = tid // dims
    var k = tid % dims
    var y = w[Int(boff32) + k]
    var row = Int(woff32) + k * n
    for i in range(n):
        y += w[row + i] * xin[f * n + i]
    lat[f * Int(classes32) + Int(loff32) + k] = y


# Back: dL/d of the last layer's outputs from dL/dz.
def conv_fc_back_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, n32: Int32, dims32: Int32, woff32: Int32,
    loff32: Int32, classes32: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var n = Int(n32)
    var tid = global_idx.x
    if tid >= Int(frames) * n:
        return
    var f = tid // n
    var i = tid % n
    var s: Float32 = 0.0
    if a[tid] > 0.0:
        for k in range(Int(dims32)):
            s += w[Int(woff32) + k * n + i] * gz[f * Int(classes32) + Int(loff32) + k]
    d[tid] = s


# Back through a layer of filters: dL/d of its inputs (the layer
# before's outputs `ain`, of `cin` channels) from dL/d of its outputs.
def conv_back_kernel[
    LT: TensorLayout
](
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dout: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    ain: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    din: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, side32: Int32, cin32: Int32, cout32: Int32, woff32: Int32,
):
    comptime assert w.flat_rank == 1, "rows"
    var side = Int(side32)
    var cin = Int(cin32)
    var cout = Int(cout32)
    var tiles = side * side
    var tid = global_idx.x
    if tid >= Int(frames) * tiles * cin:
        return
    var ci = tid % cin
    var q = (tid // cin) % tiles
    var f = tid // (cin * tiles)
    var qy = q // side
    var qx = q % side
    var s: Float32 = 0.0
    if ain[tid] > 0.0:
        for tap in range(9):
            var py = qy - (tap // 3 - 1)
            var px = qx - (tap % 3 - 1)
            if py >= 0 and py < side and px >= 0 and px < side:
                var src = (f * tiles + py * side + px) * cout
                for co in range(cout):
                    s += w[Int(woff32) + (co * 9 + tap) * cin + ci] * dout[src + co]
    din[tid] = s


# A layer's filters' and biases' gradient, summed over the frames.
def conv_grad_kernel[
    LT: TensorLayout
](
    xin: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dout: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, side32: Int32, stride32: Int32, cin32: Int32, cout32: Int32,
    woff32: Int32,
):
    comptime assert grad.flat_rank == 1, "rows"
    var side = Int(side32)
    var stride = Int(stride32)
    var cin = Int(cin32)
    var cout = Int(cout32)
    var tiles = side * side
    var i = global_idx.x
    if i >= cout * 9 * cin + cout:
        return
    var g: Float32 = 0.0
    if i < cout * 9 * cin:
        var co = i // (9 * cin)
        var tap = (i // cin) % 9
        var ci = i % cin
        var oy = tap // 3 - 1
        var ox = tap % 3 - 1
        for f in range(Int(frames)):
            for p in range(tiles):
                var qy = p // side + oy
                var qx = p % side + ox
                if qy >= 0 and qy < side and qx >= 0 and qx < side:
                    g += dout[(f * tiles + p) * cout + co] * xin[(f * tiles + qy * side + qx) * stride + ci]
    else:
        var co = i - cout * 9 * cin
        for r in range(Int(frames) * tiles):
            g += dout[r * cout + co]
    grad[Int(woff32) + i] = g


# The dimensions' rows' and biases' gradient.
def conv_fc_grad_kernel[
    LT: TensorLayout
](
    xin: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    grad: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    frames: Int32, n32: Int32, dims32: Int32, woff32: Int32,
    loff32: Int32, classes32: Int32,
):
    comptime assert grad.flat_rank == 1, "rows"
    var n = Int(n32)
    var dims = Int(dims32)
    var i = global_idx.x
    if i >= dims * n + dims:
        return
    var g: Float32 = 0.0
    if i < dims * n:
        var k = i // n
        var j = i % n
        for f in range(Int(frames)):
            g += gz[f * Int(classes32) + Int(loff32) + k] * xin[f * n + j]
    else:
        var k = i - dims * n
        for f in range(Int(frames)):
            g += gz[f * Int(classes32) + Int(loff32) + k]
    grad[Int(woff32) + i] = g


# How many weights a stack has: `cin` channels seen, `c` a layer, `dims`
# dimensions, `tiles` tiles.
def conv_stack_size(cin: Int, c: Int, dims: Int, tiles: Int) -> Int:
    return c * 9 * cin + c + 2 * (c * 9 * c + c) + dims * tiles * c + dims


def conv_stack_forward(
    ctx: DeviceContext, bw: DeviceBuffer[DType.float32], size: Int,
    bx: DeviceBuffer[DType.float32], nx: Int,
    b1: DeviceBuffer[DType.float32], b2: DeviceBuffer[DType.float32],
    b3: DeviceBuffer[DType.float32], na: Int,
    blat: DeviceBuffer[DType.float32], nlat: Int,
    frames: Int, side: Int, chans: Int, cin: Int, c: Int, dims: Int, off: Int,
    loff: Int, classes: Int,
) raises:
    var lw = row_major(size)
    var lx = row_major(nx)
    var la = row_major(na)
    var ll = row_major(nlat)
    comptime fwd = conv_fwd_kernel[type_of(lw)]
    comptime fc = conv_fc_kernel[type_of(lw)]
    var tiles = side * side
    var w1 = off
    var w2 = w1 + c * 9 * cin + c
    var w3 = w2 + c * 9 * c + c
    var wf = w3 + c * 9 * c + c
    var f32 = Int32(frames)
    var s32 = Int32(side)
    var c32 = Int32(c)
    var grid = ceildiv(frames * tiles * c, GBLOCK)
    ctx.enqueue_function[fwd](
        TileTensor(bw, lw).as_imm(), TileTensor(bx, lx).as_imm(), TileTensor(b1, la),
        f32, s32, Int32(chans), Int32(cin), c32, Int32(w1), Int32(w1 + c * 9 * cin),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[fwd](
        TileTensor(bw, lw).as_imm(), TileTensor(b1, la).as_imm(), TileTensor(b2, la),
        f32, s32, c32, c32, c32, Int32(w2), Int32(w2 + c * 9 * c),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[fwd](
        TileTensor(bw, lw).as_imm(), TileTensor(b2, la).as_imm(), TileTensor(b3, la),
        f32, s32, c32, c32, c32, Int32(w3), Int32(w3 + c * 9 * c),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[fc](
        TileTensor(bw, lw).as_imm(), TileTensor(b3, la).as_imm(), TileTensor(blat, ll),
        f32, Int32(tiles * c), Int32(dims), Int32(wf), Int32(wf + dims * tiles * c),
        Int32(loff), Int32(classes),
        grid_dim=ceildiv(frames * dims, GBLOCK), block_dim=GBLOCK,
    )


# (d1 .. d3: dL/d of the layers' outputs)
def conv_stack_backward(
    ctx: DeviceContext, bw: DeviceBuffer[DType.float32], size: Int,
    bg: DeviceBuffer[DType.float32],
    bx: DeviceBuffer[DType.float32], nx: Int,
    b1: DeviceBuffer[DType.float32], b2: DeviceBuffer[DType.float32],
    b3: DeviceBuffer[DType.float32],
    d1: DeviceBuffer[DType.float32], d2: DeviceBuffer[DType.float32],
    d3: DeviceBuffer[DType.float32], na: Int,
    bgz: DeviceBuffer[DType.float32], nlat: Int,
    frames: Int, side: Int, chans: Int, cin: Int, c: Int, dims: Int, off: Int,
    loff: Int, classes: Int,
) raises:
    var lw = row_major(size)
    var lx = row_major(nx)
    var la = row_major(na)
    var ll = row_major(nlat)
    comptime fcb = conv_fc_back_kernel[type_of(lw)]
    comptime back = conv_back_kernel[type_of(lw)]
    comptime grads = conv_grad_kernel[type_of(lw)]
    comptime fcg = conv_fc_grad_kernel[type_of(lw)]
    var tiles = side * side
    var w1 = off
    var w2 = w1 + c * 9 * cin + c
    var w3 = w2 + c * 9 * c + c
    var wf = w3 + c * 9 * c + c
    var f32 = Int32(frames)
    var s32 = Int32(side)
    var c32 = Int32(c)
    var n32 = Int32(tiles * c)
    var grid = ceildiv(frames * tiles * c, GBLOCK)
    ctx.enqueue_function[fcb](
        TileTensor(bw, lw).as_imm(), TileTensor(bgz, ll).as_imm(),
        TileTensor(b3, la).as_imm(), TileTensor(d3, la),
        f32, n32, Int32(dims), Int32(wf), Int32(loff), Int32(classes),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[back](
        TileTensor(bw, lw).as_imm(), TileTensor(d3, la).as_imm(),
        TileTensor(b2, la).as_imm(), TileTensor(d2, la),
        f32, s32, c32, c32, Int32(w3),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[back](
        TileTensor(bw, lw).as_imm(), TileTensor(d2, la).as_imm(),
        TileTensor(b1, la).as_imm(), TileTensor(d1, la),
        f32, s32, c32, c32, Int32(w2),
        grid_dim=grid, block_dim=GBLOCK,
    )
    ctx.enqueue_function[grads](
        TileTensor(bx, lx).as_imm(), TileTensor(d1, la).as_imm(), TileTensor(bg, lw),
        f32, s32, Int32(chans), Int32(cin), c32, Int32(w1),
        grid_dim=ceildiv(c * 9 * cin + c, GBLOCK), block_dim=GBLOCK,
    )
    ctx.enqueue_function[grads](
        TileTensor(b1, la).as_imm(), TileTensor(d2, la).as_imm(), TileTensor(bg, lw),
        f32, s32, c32, c32, c32, Int32(w2),
        grid_dim=ceildiv(c * 9 * c + c, GBLOCK), block_dim=GBLOCK,
    )
    ctx.enqueue_function[grads](
        TileTensor(b2, la).as_imm(), TileTensor(d3, la).as_imm(), TileTensor(bg, lw),
        f32, s32, c32, c32, c32, Int32(w3),
        grid_dim=ceildiv(c * 9 * c + c, GBLOCK), block_dim=GBLOCK,
    )
    ctx.enqueue_function[fcg](
        TileTensor(b3, la).as_imm(), TileTensor(bgz, ll).as_imm(), TileTensor(bg, lw),
        f32, n32, Int32(dims), Int32(wf), Int32(loff), Int32(classes),
        grid_dim=ceildiv(dims * tiles * c + dims, GBLOCK), block_dim=GBLOCK,
    )


# A stack on the processor, one frame: `x` the sight's numbers, the
# dimensions into `out` from `loff`.
def conv_stack_here(
    w: List[Float32], x: List[Float32], mut out: List[Float32],
    side: Int, chans: Int, cin: Int, c: Int, dims: Int, off: Int, loff: Int,
):
    var tiles = side * side
    var a = List[Float32](length=tiles * c, fill=0.0)
    var b = List[Float32](length=tiles * c, fill=0.0)
    var woff = off
    for layer in range(3):
        var stride = chans if layer == 0 else c
        var n_in = cin if layer == 0 else c
        var boff = woff + c * 9 * n_in
        for p in range(tiles):
            var py = p // side
            var px = p % side
            for co in range(c):
                var y = w[boff + co]
                for tap in range(9):
                    var qy = py + tap // 3 - 1
                    var qx = px + tap % 3 - 1
                    if qy >= 0 and qy < side and qx >= 0 and qx < side:
                        var src = (qy * side + qx) * stride
                        var row = woff + (co * 9 + tap) * n_in
                        if layer == 0:
                            for ci in range(n_in):
                                y += w[row + ci] * x[src + ci]
                        else:
                            for ci in range(n_in):
                                y += w[row + ci] * a[src + ci]
                b[p * c + co] = max(y, 0.0)
        for i in range(tiles * c):
            a[i] = b[i]
        woff = boff + c
    var n = tiles * c
    for k in range(dims):
        var y = w[woff + dims * n + k]
        for i in range(n):
            y += w[woff + k * n + i] * a[i]
        out[loff + k] = y


struct GpuEncoder(Movable):
    var ctx: DeviceContext
    var inputs: Int
    var hid: Int
    var classes: Int
    var steps: Int
    var room: Int  # the most frames a batch has
    var joint: Int  # the predictor's part there (a GpuJoint's address), 0 none
    var frames: Int  # the batch encoded last
    var record_bytes: Int
    var nbytes: Int
    var size: Int
    var alpha: Float32
    var kappa: Float32
    var thr: Float32
    var gamma: Float32
    var through: Float32
    var p1: Float32
    var p2: Float32
    var bbytes: DeviceBuffer[DType.uint8]
    var bseq: DeviceBuffer[DType.int32]
    var bw: DeviceBuffer[DType.float32]
    var bq: DeviceBuffer[DType.float32]  # what the network runs on (enc_tern_kernel)
    var tern: Int
    var bg: DeviceBuffer[DType.float32]
    var bm: DeviceBuffer[DType.float32]
    var bv: DeviceBuffer[DType.float32]
    var bmask: DeviceBuffer[DType.float32]
    var biin: DeviceBuffer[DType.float32]
    var bpot: DeviceBuffer[DType.float32]
    var bz: DeviceBuffer[DType.float32]
    var bzb: DeviceBuffer[DType.uint32]  # the spikes as bits (enc_pack_kernel)
    var bits: Int
    var bpsi: DeviceBuffer[DType.float32]
    var bvbar: DeviceBuffer[DType.float32]
    var blat: DeviceBuffer[DType.float32]
    var bgz: DeviceBuffer[DType.float32]
    var brates: DeviceBuffer[DType.float32]
    var seq: List[Int32]
    var lat: List[Float32]
    var gz: List[Float32]
    var wf: List[Float32]
    # the convolutional network in the spiking one's place (conv 1)
    var conv: Int
    var side: Int
    var chans: Int
    var ca: Int
    var cb: Int
    var place: Int
    var bx0: DeviceBuffer[DType.float32]
    var ba1: DeviceBuffer[DType.float32]
    var ba2: DeviceBuffer[DType.float32]
    var ba3: DeviceBuffer[DType.float32]
    var bda1: DeviceBuffer[DType.float32]
    var bda2: DeviceBuffer[DType.float32]
    var bda3: DeviceBuffer[DType.float32]
    var bb1: DeviceBuffer[DType.float32]
    var bb2: DeviceBuffer[DType.float32]
    var bb3: DeviceBuffer[DType.float32]
    var bdb1: DeviceBuffer[DType.float32]
    var bdb2: DeviceBuffer[DType.float32]
    var bdb3: DeviceBuffer[DType.float32]

    def __init__(
        out self, inputs: Int, hid: Int, classes: Int, steps: Int, room: Int,
        record_bytes: Int, nbytes: Int,
    ) raises:
        self.inputs = inputs
        self.hid = hid
        self.classes = classes
        self.steps = steps
        self.room = room
        self.joint = 0
        self.frames = 0
        self.record_bytes = record_bytes
        self.nbytes = nbytes
        self.size = hid * (inputs + hid) + classes * hid + classes
        self.alpha = 0.9
        self.kappa = 0.9
        self.thr = 1.0
        self.gamma = 0.3
        self.through = 1.0
        self.p1 = 1.0
        self.p2 = 1.0
        self.ctx = DeviceContext()
        self.bbytes = self.ctx.enqueue_create_buffer[.uint8](nbytes)
        self.bseq = self.ctx.enqueue_create_buffer[.int32](room)
        self.bw = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bq = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.tern = 1 if Path("tern.on").exists() else 0
        if Path("ternh.on").exists():
            self.tern = 2
        self.bg = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bm = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bv = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bmask = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.biin = self.ctx.enqueue_create_buffer[.float32](room * hid)
        self.bpot = self.ctx.enqueue_create_buffer[.float32](room * hid)
        self.bz = self.ctx.enqueue_create_buffer[.float32](room * steps * hid)
        self.bzb = self.ctx.enqueue_create_buffer[.uint32](room * steps * ((hid + 31) // 32))
        self.bits = 1 if Path("bits.on").exists() else 0
        self.bpsi = self.ctx.enqueue_create_buffer[.float32](room * steps * hid)
        self.bvbar = self.ctx.enqueue_create_buffer[.float32](room * (steps + 1) * hid)
        self.blat = self.ctx.enqueue_create_buffer[.float32](room * classes)
        self.bgz = self.ctx.enqueue_create_buffer[.float32](room * classes)
        self.brates = self.ctx.enqueue_create_buffer[.float32](hid)
        self.bm.enqueue_fill(0.0)
        self.bv.enqueue_fill(0.0)
        self.bg.enqueue_fill(0.0)
        self.bvbar.enqueue_fill(0.0)
        self.brates.enqueue_fill(0.0)
        self.seq = List[Int32](length=room, fill=0)
        self.lat = List[Float32](length=room * classes, fill=0.0)
        self.gz = List[Float32](length=room * classes, fill=0.0)
        self.wf = List[Float32](length=self.size, fill=0.0)
        self.conv = 0
        self.side = 0
        self.chans = 0
        self.ca = 0
        self.cb = 0
        self.place = 0
        self.bx0 = self.ctx.enqueue_create_buffer[.float32](1)
        self.ba1 = self.ctx.enqueue_create_buffer[.float32](1)
        self.ba2 = self.ctx.enqueue_create_buffer[.float32](1)
        self.ba3 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bda1 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bda2 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bda3 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bb1 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bb2 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bb3 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bdb1 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bdb2 = self.ctx.enqueue_create_buffer[.float32](1)
        self.bdb3 = self.ctx.enqueue_create_buffer[.float32](1)

    # The convolutional network in the spiking one's place: its buffers,
    # and weights drawn from `seed` (filters uniform within
    # sqrt(6 / inputs), the dimensions' rows within sqrt(3 / inputs),
    # biases nought).
    def convolve(
        mut self, side: Int, chans: Int, ca: Int, cb: Int, place: Int, seed: Int
    ) raises:
        var tiles = side * side
        self.conv = 1
        self.side = side
        self.chans = chans
        self.ca = ca
        self.cb = cb
        self.place = place
        var size_a = conv_stack_size(1, ca, place, tiles)
        self.size = size_a + conv_stack_size(chans, cb, self.classes - place, tiles)
        self.wf = List[Float32](length=self.size, fill=0.0)
        var state = UInt64(seed) * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D
        var off = 0
        for stack in range(2):
            var cin = 1 if stack == 0 else chans
            var c = ca if stack == 0 else cb
            var dims = place if stack == 0 else self.classes - place
            for layer in range(4):
                var fan = 9 * (cin if layer == 0 else c)
                var count = c * fan
                var bias = c
                var reach = sqrt(6.0 / Float32(fan))
                if layer == 3:
                    fan = tiles * c
                    count = dims * fan
                    bias = dims
                    reach = sqrt(3.0 / Float32(fan))
                for i in range(count):
                    state ^= state << 13
                    state ^= state >> 7
                    state ^= state << 17
                    var u = Float32(Int(state >> 40)) / 16777216.0
                    self.wf[off + i] = (2.0 * u - 1.0) * reach
                off += count + bias
        self.bw = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bg = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bm = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bv = self.ctx.enqueue_create_buffer[.float32](self.size)
        self.bm.enqueue_fill(0.0)
        self.bv.enqueue_fill(0.0)
        self.bg.enqueue_fill(0.0)
        var room = self.room
        self.bx0 = self.ctx.enqueue_create_buffer[.float32](room * self.inputs)
        self.ba1 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.ba2 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.ba3 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.bda1 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.bda2 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.bda3 = self.ctx.enqueue_create_buffer[.float32](room * tiles * ca)
        self.bb1 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.bb2 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.bb3 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.bdb1 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.bdb2 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.bdb3 = self.ctx.enqueue_create_buffer[.float32](room * tiles * cb)
        self.ctx.enqueue_copy(dst_buf=self.bw, src_ptr=self.wf.unsafe_ptr())
        self.ctx.synchronize()

    def conv_forward(mut self, frames: Int) raises:
        var lb = row_major(self.nbytes)
        var ls = row_major(self.room)
        var lx = row_major(self.room * self.inputs)
        comptime first = conv_in_kernel[type_of(lb)]
        var tiles = self.side * self.side
        self.frames = frames
        self.ctx.enqueue_copy(dst_buf=self.bseq, src_ptr=self.seq.unsafe_ptr())
        self.ctx.enqueue_function[first](
            TileTensor(self.bbytes, lb).as_imm(), TileTensor(self.bseq, ls).as_imm(),
            TileTensor(self.bx0, lx), Int32(self.inputs), Int32(self.record_bytes),
            Int32(frames),
            grid_dim=ceildiv(frames * self.inputs, GBLOCK), block_dim=GBLOCK,
        )
        conv_stack_forward(
            self.ctx, self.bw, self.size, self.bx0, self.room * self.inputs,
            self.ba1, self.ba2, self.ba3, self.room * tiles * self.ca,
            self.blat, self.room * self.classes,
            frames, self.side, self.chans, 1, self.ca, self.place, 0, 0, self.classes,
        )
        conv_stack_forward(
            self.ctx, self.bw, self.size, self.bx0, self.room * self.inputs,
            self.bb1, self.bb2, self.bb3, self.room * tiles * self.cb,
            self.blat, self.room * self.classes,
            frames, self.side, self.chans, self.chans, self.cb,
            self.classes - self.place, conv_stack_size(1, self.ca, self.place, tiles),
            self.place, self.classes,
        )

    def conv_backward(mut self) raises:
        var tiles = self.side * self.side
        var frames = self.frames
        conv_stack_backward(
            self.ctx, self.bw, self.size, self.bg, self.bx0, self.room * self.inputs,
            self.ba1, self.ba2, self.ba3, self.bda1, self.bda2, self.bda3,
            self.room * tiles * self.ca, self.bgz, self.room * self.classes,
            frames, self.side, self.chans, 1, self.ca, self.place, 0, 0, self.classes,
        )
        conv_stack_backward(
            self.ctx, self.bw, self.size, self.bg, self.bx0, self.room * self.inputs,
            self.bb1, self.bb2, self.bb3, self.bdb1, self.bdb2, self.bdb3,
            self.room * tiles * self.cb, self.bgz, self.room * self.classes,
            frames, self.side, self.chans, self.chans, self.cb,
            self.classes - self.place, conv_stack_size(1, self.ca, self.place, tiles),
            self.place, self.classes,
        )

    # The frames of the records in self.seq forward, their latents into
    # self.lat; the spikes and slopes kept for the way back.
    def encode(mut self, frames: Int) raises:
        self.forward(frames)
        self.ctx.enqueue_copy(dst_ptr=self.lat.unsafe_ptr(), src_buf=self.blat)
        self.ctx.synchronize()

    # self.bq of self.bw: the weights the network runs on.
    def quantise(mut self) raises:
        var lw = row_major(self.size)
        comptime tern = enc_tern_kernel[type_of(lw)]
        self.ctx.enqueue_function[tern](
            TileTensor(self.bw, lw).as_imm(), TileTensor(self.bmask, lw).as_imm(),
            TileTensor(self.bq, lw), Int32(self.inputs), Int32(self.hid),
            Int32(self.classes), Int32(self.tern),
            grid_dim=ceildiv(self.hid + self.classes + 1, GBLOCK), block_dim=GBLOCK,
        )

    def forward(mut self, frames: Int) raises:
        if self.conv == 1:
            self.conv_forward(frames)
            return
        var hid = self.hid
        var lb = row_major(self.nbytes)
        var ls = row_major(self.room)
        var lw = row_major(self.size)
        var lh = row_major(self.room * hid)
        var lt = row_major(self.room * self.steps * hid)
        var ll = row_major(self.room * self.classes)
        var lr = row_major(hid)
        comptime first = enc_input_kernel[type_of(lb)]
        comptime step = enc_step_kernel[type_of(lw)]
        comptime read = enc_read_kernel[type_of(lw)]
        comptime rate = enc_rate_kernel[type_of(lt)]
        comptime pack = enc_pack_kernel[type_of(lt)]
        var words = (hid + 31) // 32
        var lzb = row_major(self.room * self.steps * words)
        # (the spikes as bits: not for the network without spikes)
        var bits = Int32(1 if self.bits == 1 and self.gamma >= 0.0 else 0)
        self.frames = frames
        var i32 = Int32(self.inputs)
        var h32 = Int32(hid)
        var c32 = Int32(self.classes)
        var s32 = Int32(self.steps)
        var f32 = Int32(frames)
        self.ctx.enqueue_copy(dst_buf=self.bseq, src_ptr=self.seq.unsafe_ptr())
        self.quantise()
        self.ctx.enqueue_function[first](
            TileTensor(self.bbytes, lb).as_imm(), TileTensor(self.bseq, ls).as_imm(),
            TileTensor(self.bq, lw).as_imm(), TileTensor(self.biin, lh),
            TileTensor(self.bpot, lh), i32, h32, Int32(self.record_bytes), f32,
            grid_dim=ceildiv(frames * hid, GBLOCK), block_dim=GBLOCK,
        )
        for t in range(self.steps):
            self.ctx.enqueue_function[step](
                TileTensor(self.bq, lw).as_imm(), TileTensor(self.biin, lh).as_imm(),
                TileTensor(self.bpot, lh), TileTensor(self.bz, lt),
                TileTensor(self.bpsi, lt), TileTensor(self.bzb, lzb).as_imm(),
                i32, h32, s32, f32, Int32(t),
                self.alpha, self.thr, self.gamma, bits,
                grid_dim=ceildiv(frames * hid, GBLOCK), block_dim=GBLOCK,
            )
            if bits != 0:
                self.ctx.enqueue_function[pack](
                    TileTensor(self.bz, lt).as_imm(), TileTensor(self.bzb, lzb),
                    h32, s32, f32, Int32(t),
                    grid_dim=ceildiv(frames * words, GBLOCK), block_dim=GBLOCK,
                )
        self.ctx.enqueue_function[read](
            TileTensor(self.bq, lw).as_imm(), TileTensor(self.bz, lt).as_imm(),
            TileTensor(self.blat, ll), TileTensor(self.bzb, lzb).as_imm(),
            i32, h32, c32, s32, f32, self.kappa, bits,
            grid_dim=ceildiv(frames * self.classes, GBLOCK), block_dim=GBLOCK,
        )
        self.ctx.enqueue_function[rate](
            TileTensor(self.bz, lt).as_imm(), TileTensor(self.brates, lr),
            h32, s32, f32,
            grid_dim=ceildiv(hid, GBLOCK), block_dim=GBLOCK,
        )

    # From dL/dz in self.gz of the batch encoded last: the weights'
    # gradient, and a step of Adam at `rate` (learn.ent's apply).
    def learn(mut self, rate: Float32) raises:
        self.ctx.enqueue_copy(dst_buf=self.bgz, src_ptr=self.gz.unsafe_ptr())
        self.backward(rate)
        self.ctx.synchronize()

    # (rate nought: the gradient only, Adam's count as it was)
    def backward(mut self, rate: Float32) raises:
        var hid = self.hid
        var frames = self.frames
        var lb = row_major(self.nbytes)
        var ls = row_major(self.room)
        var lw = row_major(self.size)
        var lt = row_major(self.room * self.steps * hid)
        var lv = row_major(self.room * (self.steps + 1) * hid)
        var ll = row_major(self.room * self.classes)
        comptime back = enc_back_kernel[type_of(lw)]
        comptime grads = enc_grad_kernel[type_of(lb)]
        comptime adam = adam_kernel[type_of(lw)]
        var i32 = Int32(self.inputs)
        var h32 = Int32(hid)
        var c32 = Int32(self.classes)
        var s32 = Int32(self.steps)
        var f32 = Int32(frames)
        if self.conv == 1:
            self.conv_backward()
            if rate == 0.0:
                return
            self.p1 *= 0.9
            self.p2 *= 0.999
            var lc = row_major(self.size)
            comptime adam_c = adam_kernel[type_of(lc)]
            self.ctx.enqueue_function[adam_c](
                TileTensor(self.bg, lc).as_imm(), TileTensor(self.bw, lc),
                TileTensor(self.bm, lc), TileTensor(self.bv, lc),
                Int32(self.size), rate, 1.0 - self.p1, 1.0 - self.p2,
                grid_dim=ceildiv(self.size, GBLOCK), block_dim=GBLOCK,
            )
            return
        for back_t in range(self.steps):
            var t = self.steps - 1 - back_t
            self.ctx.enqueue_function[back](
                TileTensor(self.bq, lw).as_imm(), TileTensor(self.bgz, ll).as_imm(),
                TileTensor(self.bpsi, lt).as_imm(), TileTensor(self.bvbar, lv),
                i32, h32, c32, s32, f32, Int32(t), self.alpha, self.kappa, self.through,
                grid_dim=ceildiv(frames * hid, GBLOCK), block_dim=GBLOCK,
            )
        self.ctx.enqueue_function[grads](
            TileTensor(self.bbytes, lb).as_imm(), TileTensor(self.bseq, ls).as_imm(),
            TileTensor(self.bgz, ll).as_imm(), TileTensor(self.bz, lt).as_imm(),
            TileTensor(self.bvbar, lv).as_imm(), TileTensor(self.bmask, lw).as_imm(),
            TileTensor(self.bg, lw),
            TileTensor(self.bzb, row_major(self.room * self.steps * ((hid + 31) // 32))).as_imm(),
            i32, h32, c32, s32, f32, Int32(self.record_bytes), self.kappa,
            Int32(1 if self.bits == 1 and self.gamma >= 0.0 else 0),
            grid_dim=ceildiv(self.size, GBLOCK), block_dim=GBLOCK,
        )
        if rate == 0.0:
            return
        self.p1 *= 0.9
        self.p2 *= 0.999
        self.ctx.enqueue_function[adam](
            TileTensor(self.bg, lw).as_imm(), TileTensor(self.bw, lw),
            TileTensor(self.bm, lw), TileTensor(self.bv, lw),
            Int32(self.size), rate, 1.0 - self.p1, 1.0 - self.p2,
            grid_dim=ceildiv(self.size, GBLOCK), block_dim=GBLOCK,
        )


def encoder_at(handle: Int64) -> MutPointer[GpuEncoder, MutUntrackedOrigin]:
    return MutPointer[GpuEncoder, MutUntrackedOrigin](unsafe_from_address=Int(handle))


@export("ent_predictor_encoder_gpu_open")
def encoder_gpu_open(
    inputs: Int32, hidden: Int32, classes: Int32, steps: Int32, room: Int32,
    record_bytes: Int32, alpha: Float32, kappa: Float32, thr: Float32, gamma: Float32,
    through: Float32,
    nbytes: Int32, bytes: ImmPointer[UInt8, _],
    nw: Int32, w: ImmPointer[Float32, _], nmask: Int32, mask: ImmPointer[Float32, _],
) abi("C") -> Int64:
    comptime if not has_accelerator():
        return 0
    else:
        try:
            var memory = alloc(Layout[GpuEncoder](count=1))
            var enc = memory^.unsafe_leak()
            enc.unsafe_write(
                GpuEncoder(
                    Int(inputs), Int(hidden), Int(classes), Int(steps), Int(room),
                    Int(record_bytes), Int(nbytes),
                )
            )
            if Int(nw) != enc[].size or Int(nmask) != enc[].size:
                print("encoder on the GPU: the weights are", enc[].size, "numbers")
                return 0
            enc[].alpha = alpha
            enc[].kappa = kappa
            enc[].thr = thr
            enc[].gamma = gamma
            enc[].through = through
            enc[].ctx.enqueue_copy(dst_buf=enc[].bbytes, src_ptr=bytes)
            enc[].ctx.enqueue_copy(dst_buf=enc[].bw, src_ptr=w)
            enc[].ctx.enqueue_copy(dst_buf=enc[].bmask, src_ptr=mask)
            enc[].ctx.synchronize()
            return Int64(Int(enc))
        except e:
            print("encoder: none on the GPU:", String(e))
            return 0


# The convolutional network in the spiking one's place, before the
# join: how many weights it has, 0 if not done.
@export("ent_predictor_encoder_gpu_conv")
def encoder_gpu_conv(
    handle: Int64, side: Int32, chans: Int32, ca: Int32, cb: Int32, place: Int32,
    seed: Int64,
) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or Int(side) * Int(side) * Int(chans) != enc[].inputs:
            return 0
        if Int(place) < 1 or Int(place) >= enc[].classes:
            return 0
        try:
            enc[].convolve(Int(side), Int(chans), Int(ca), Int(cb), Int(place), Int(seed))
        except e:
            print("encoder on the GPU:", String(e))
            return 0
        return Int32(enc[].size)


# A check of the convolutional network, before any batch: 8 frames
# (records 0, 37, 74, ..), a loss that is a fixed weight a latent
# number summed; its gradient from the way back against the loss's
# change at 40 weights moved by 0.01 each (the network is linear in
# pieces); and the latents of the GPU against conv_stack_here's. Says
# both, 1 if within a hundredth.
@export("ent_predictor_encoder_conv_check")
def encoder_conv_check(handle: Int64) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or enc[].conv != 1 or enc[].room < 8:
            return 0
        var frames = 8
        var classes = enc[].classes
        var tiles = enc[].side * enc[].side
        try:
            for f in range(frames):
                enc[].seq[f] = Int32(f * 37)
            enc[].encode(frames)
            var base = List[Float32](length=frames * classes, fill=0.0)
            var loss: Float64 = 0.0
            for i in range(frames * classes):
                base[i] = enc[].lat[i]
                enc[].gz[i] = Float32((i * 7919) % 13 - 6) / 6.0
                loss += Float64(enc[].gz[i]) * Float64(base[i])
            enc[].learn(0.0)
            var grad = List[Float32](length=enc[].size, fill=0.0)
            enc[].ctx.enqueue_copy(dst_ptr=grad.unsafe_ptr(), src_buf=enc[].bg)
            enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].bw)
            enc[].ctx.synchronize()
            var worst: Float64 = 0.0
            var largest: Float64 = 0.0
            for n in range(40):
                var i = (n * (enc[].size // 40) + n * 3) % enc[].size
                var kept = enc[].wf[i]
                # (the smaller step where the larger crosses a ReLU's bend)
                var best: Float64 = 1.0e30
                for step in range(2):
                    var eps: Float32 = 0.01 if step == 0 else 0.002
                    enc[].wf[i] = kept + eps
                    enc[].ctx.enqueue_copy(dst_buf=enc[].bw, src_ptr=enc[].wf.unsafe_ptr())
                    enc[].encode(frames)
                    var up: Float64 = 0.0
                    for k in range(frames * classes):
                        up += Float64(enc[].gz[k]) * Float64(enc[].lat[k])
                    enc[].wf[i] = kept - eps
                    enc[].ctx.enqueue_copy(dst_buf=enc[].bw, src_ptr=enc[].wf.unsafe_ptr())
                    enc[].encode(frames)
                    var down: Float64 = 0.0
                    for k in range(frames * classes):
                        down += Float64(enc[].gz[k]) * Float64(enc[].lat[k])
                    var slope = (up - down) / (2.0 * Float64(eps))
                    best = min(best, abs(slope - Float64(grad[i])))
                if best > worst:
                    worst = best
                if abs(Float64(grad[i])) > largest:
                    largest = abs(Float64(grad[i]))
                enc[].wf[i] = kept
            enc[].ctx.enqueue_copy(dst_buf=enc[].bw, src_ptr=enc[].wf.unsafe_ptr())
            enc[].ctx.synchronize()
            # the processor's way against the GPU's, frame by frame
            var far: Float32 = 0.0
            var most: Float32 = 0.0
            var seen = List[Float32](length=enc[].inputs, fill=0.0)
            var z = List[Float32](length=classes, fill=0.0)
            with enc[].bx0.map_to_host() as x:
                for f in range(frames):
                    for c in range(enc[].inputs):
                        seen[c] = x[f * enc[].inputs + c]
                    conv_stack_here(
                        enc[].wf, seen, z, enc[].side, enc[].chans, 1, enc[].ca,
                        enc[].place, 0, 0,
                    )
                    conv_stack_here(
                        enc[].wf, seen, z, enc[].side, enc[].chans, enc[].chans,
                        enc[].cb, classes - enc[].place,
                        conv_stack_size(1, enc[].ca, enc[].place, tiles), enc[].place,
                    )
                    for k in range(classes):
                        far = max(far, abs(z[k] - base[f * classes + k]))
                        most = max(most, abs(base[f * classes + k]))
            print(
                "the convolutional encoder checked: the gradient of 40 weights apart from the loss's change at most",
                worst, "of at most", largest, "; the processor's latents apart from the GPU's at most",
                far, "of at most", most,
            )
            if largest == 0.0 or worst > 0.01 * largest or far > 0.01 * most:
                return 0
            return 1
        except e:
            print("encoder on the GPU:", String(e))
            return 0


# Its weights from the GPU to where conv_see reads them.
@export("ent_predictor_encoder_conv_home")
def encoder_conv_home(handle: Int64) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or enc[].conv != 1:
            return 0
        try:
            enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].bw)
            enc[].ctx.synchronize()
            # (For a talk's pages: with a file `conv.on` where the program
            # runs, the weights to conv.txt, a number a line.)
            if Path("conv.on").exists():
                var at = 0
                while at < len(enc[].wf):
                    var lines = String("")
                    for i in range(at, min(at + 1000, len(enc[].wf))):
                        lines += String(Float64(enc[].wf[i])) + "\n"
                    with open("conv.txt", "w" if at == 0 else "a") as f:
                        f.write(lines)
                    at += 1000
        except e:
            print("encoder on the GPU:", String(e))
            return 0
        return Int32(len(enc[].wf))


# One sight through it on the processor: `x` its numbers, the latent
# into `out`.
@export("ent_predictor_encoder_conv_see")
def encoder_conv_see(
    handle: Int64, nx: Int32, x: ImmPointer[Float32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C") -> Int32:
    var enc = encoder_at(handle)
    if handle == 0 or enc[].conv != 1 or Int(nx) != enc[].inputs:
        return 0
    if Int(capacity) < enc[].classes:
        return 0
    var seen = List[Float32](length=enc[].inputs, fill=0.0)
    for i in range(enc[].inputs):
        seen[i] = x[unsafe_offset=i]
    var z = List[Float32](length=enc[].classes, fill=0.0)
    var tiles = enc[].side * enc[].side
    conv_stack_here(
        enc[].wf, seen, z, enc[].side, enc[].chans, 1, enc[].ca, enc[].place, 0, 0
    )
    conv_stack_here(
        enc[].wf, seen, z, enc[].side, enc[].chans, enc[].chans, enc[].cb,
        enc[].classes - enc[].place, conv_stack_size(1, enc[].ca, enc[].place, tiles),
        enc[].place,
    )
    for k in range(enc[].classes):
        out_.unsafe_offset(k).unsafe_write(z[k])
    nout[] = Int32(enc[].classes)
    return 1


@export("ent_predictor_encoder_gpu_encode")
def encoder_gpu_encode(
    handle: Int64, nseq: Int32, seq: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C") -> Int32:
    var enc = encoder_at(handle)
    var frames = Int(nseq)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or frames < 1 or frames > enc[].room or Int(capacity) < frames * enc[].classes:
            print("encoder on the GPU: a batch of", frames, "frames does not fit")
            return 0
        for f in range(frames):
            enc[].seq[f] = seq[unsafe_offset=f]
        try:
            enc[].encode(frames)
        except e:
            print("encoder on the GPU:", String(e))
            return 0
        for i in range(frames * enc[].classes):
            out_.unsafe_offset(i).unsafe_write(enc[].lat[i])
        nout[] = Int32(frames * enc[].classes)
        return 1


@export("ent_predictor_encoder_gpu_learn")
def encoder_gpu_learn(
    handle: Int64, rate: Float32, ng: Int32, g: ImmPointer[Float32, _]
) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or Int(ng) != enc[].frames * enc[].classes:
            print("encoder on the GPU: a gradient a latent of the batch encoded last")
            return 0
        for i in range(Int(ng)):
            enc[].gz[i] = g[unsafe_offset=i]
        try:
            enc[].learn(rate)
        except e:
            print("encoder on the GPU:", String(e))
            return 0
        return 1


# what 0: the weights, 1: the gradient of the batch learned from last,
# 2: each hidden neuron's spikes since asked last (the first `hidden`
# numbers; counted from nought again).
@export("ent_predictor_encoder_gpu_read")
def encoder_gpu_read(
    handle: Int64, what: Int32,
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        var count = enc[].hid if what == 2 else enc[].size
        if what == 3:
            if handle == 0 or enc[].joint == 0 or Int(capacity) < joint_at(enc)[].size:
                return 0
            var joint = joint_at(enc)
            try:
                enc[].ctx.enqueue_copy(dst_ptr=joint[].wf.unsafe_ptr(), src_buf=joint[].bg)
                enc[].ctx.synchronize()
            except e:
                return 0
            for i in range(joint[].size):
                out_.unsafe_offset(i).unsafe_write(joint[].wf[i])
            if Int(nout[]) < joint[].size:
                nout[] = Int32(joint[].size)
            return 1
        if handle == 0 or Int(capacity) < count:
            return 0
        try:
            if what == 2:
                enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].brates)
                enc[].ctx.synchronize()
                enc[].brates.enqueue_fill(0.0)
            elif what == 1:
                enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].bg)
                enc[].ctx.synchronize()
            elif enc[].conv == 1:
                enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].bw)
                enc[].ctx.synchronize()
            else:
                # (the weights the network runs on: with tern.on those
                # of three values)
                enc[].quantise()
                enc[].ctx.enqueue_copy(dst_ptr=enc[].wf.unsafe_ptr(), src_buf=enc[].bq)
                enc[].ctx.synchronize()
        except e:
            print("encoder on the GPU:", String(e))
            return 0
        for i in range(count):
            out_.unsafe_offset(i).unsafe_write(enc[].wf[i])
        if Int(nout[]) < count:
            nout[] = Int32(count)
        return 1


# The predictor's step of a batch on the GPU with the encoder's
# (encoder_gpu_step): Model.evaluate in Float32 on the latents where the
# encoder left them, dL/dz put where the encoder's way back reads it.
# The rows guessed from: run r's frames hist - 1 .. length - 2, in turn.
def joint_rows_kernel[
    LT: TensorLayout
](
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    at: MutTileTensor[.int32, LT, MutUntrackedOrigin],
    act: MutTileTensor[.int32, LT, MutUntrackedOrigin],
    hist: Int32, length: Int32, rows: Int32,
):
    comptime assert a.flat_rank == 1, "rows"
    var b = global_idx.x
    if b >= Int(rows):
        return
    var each = Int(length) - Int(hist)
    var i = (b // each) * Int(length) + Int(hist) - 1 + b % each
    at[b] = Int32(i)
    # (bit 8: the frame guessed begins an episode, the guess counts nothing)
    act[b] = (a[i] & 7) | (a[i + 1] & 8)


# A direction's part of SVReg: what dL/dz takes of it (a scale and the
# mean along it) and its share of the loss.
def joint_sv_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    u: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    stat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, dirs32: Int32, lam: Float32, ceiling: Float32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var dir = global_idx.x
    if dir >= Int(dirs32):
        return
    var mean: Float32 = 0.0
    for i in range(n):
        var s: Float32 = 0.0
        for j in range(d):
            s += z[i * d + j] * u[dir * d + j]
        mean += s
    mean /= Float32(n)
    var spread: Float32 = 0.0
    for i in range(n):
        var s: Float32 = 0.0
        for j in range(d):
            s += z[i * d + j] * u[dir * d + j]
        spread += (s - mean) * (s - mean)
    var sd = sqrt(spread / Float32(n))
    var share: Float32 = 0.0
    var slope: Float32 = 0.0
    if sd < 1.0:
        share = (1.0 - sd) * (1.0 - sd) / Float32(Int(dirs32))
        slope = -2.0 * (1.0 - sd)
    elif ceiling > 0.0 and sd > ceiling:
        share = (sd - ceiling) * (sd - ceiling) / Float32(Int(dirs32))
        slope = 2.0 * (sd - ceiling)
    var scale: Float32 = 0.0
    if slope != 0.0 and sd > 1.0e-12:
        scale = lam * slope / (Float32(Int(dirs32)) * Float32(n) * sd)
    stat[dir * 3] = scale
    stat[dir * 3 + 1] = mean
    stat[dir * 3 + 2] = share


# A dimension's part of the slowness: its mean, its spread and how far it
# moved, summed; and (the thread after the last) the gates' mean.
def joint_slow_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    stat: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, length32: Int32, o_c: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var length = Int(length32)
    var j = global_idx.x
    if j > d:
        return
    if j == d:
        var gates: Float32 = 0.0
        for k in range(d):
            gates += w[Int(o_c) + k]
        stat[3 * d] = gates / Float32(d)
        return
    var mean: Float32 = 0.0
    for i in range(n):
        mean += z[i * d + j]
    mean /= Float32(n)
    var spread: Float32 = 0.0
    var moved: Float32 = 0.0
    for i in range(n):
        var e = z[i * d + j] - mean
        spread += e * e
        if i % length < length - 1 and (Int(a[i + 1]) & 8) == 0:
            var m = z[(i + 1) * d + j] - z[i * d + j]
            moved += m * m
    stat[j * 3] = mean
    stat[j * 3 + 1] = spread
    stat[j * 3 + 2] = moved


# dL/dz of a latent's dimension: the prediction's (as the guess's target,
# as what it was guessed from), SVReg's and the slowness's.
def joint_gz_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dz: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    u: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sv: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    slow: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    ew: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dl: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, length32: Int32,
    n32: Int32, dirs32: Int32, slow32: Int32, residual: Int32, stop: Int32,
    beta: Float32, apart: Float32, margin: Float32, eat: Float32, s32: Int32,
    place32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var hid = Int(hid32)
    var length = Int(length32)
    var n = Int(n32)
    var nin = hist * d + Int(emb32)
    var tid = global_idx.x
    if tid >= n * d:
        return
    var f = tid // d
    var j = tid % d
    var r = f // length
    var t = f % length
    var each = length - hist
    var g: Float32 = 0.0
    # (stop: 1 no gradient through the target; 2 none back through the
    # predictor's weights, Model.cut 1; 3 nor by the residual, cut 2)
    if stop != 1 and t - 1 >= hist - 1:
        g -= dz[(r * each + t - hist) * d + j]
    for k in range(hist):
        var ti = t + hist - 1 - k
        if ti < hist - 1 or ti > length - 2:
            continue
        var b = r * each + ti - (hist - 1)
        if stop < 2:
            for q in range(hid):
                g += w[q * nin + k * d + j] * dh[b * hid + q]
        if k == hist - 1 and residual != 0 and stop != 3:
            g += dz[b * d + j]
    # (through the carried state: the frame's latent into its three gates)
    var S = Int(s32)
    if S > 0 and stop < 2:
        var stride = d + S + 1
        var G = S * stride
        for q in range(S):
            var rr = hid * S + q * stride
            var at = (f * S + q) * 3
            g += (
                rw[rr + j] * dl[at]
                + rw[rr + G + j] * dl[at + 1]
                + rw[rr + 2 * G + j] * dl[at + 2]
            )
    for dir in range(Int(dirs32)):
        var scale = sv[dir * 3]
        if scale != 0.0:
            var p: Float32 = 0.0
            for q in range(d):
                p += z[f * d + q] * u[dir * d + q]
            g += scale * (p - sv[dir * 3 + 1]) * u[dir * d + j]
    var first = d - Int(slow32)
    if j >= first:
        var spread: Float32 = 0.0
        var moved: Float32 = 0.0
        for q in range(first, d):
            spread += slow[q * 3 + 1]
            moved += slow[q * 3 + 2]
        var pairs = Float32((n // length) * (length - 1))
        moved /= pairs
        spread = spread / Float32(n) + 1.0e-12
        var da = beta / (2.0 * spread)
        var dv = -beta * moved / (2.0 * spread * spread)
        var here = z[f * d + j]
        if t < length - 1 and (Int(a[f + 1]) & 8) == 0:
            g -= da * 2.0 * (z[(f + 1) * d + j] - here) / pairs
        if t > 0 and (Int(a[f]) & 8) == 0:
            g += da * 2.0 * (here - z[(f - 1) * d + j]) / pairs
        g += dv * 2.0 * (here - slow[j * 3]) / Float32(n)
    # Apart: two frames he moved between (the action not blocked, the next
    # frame not an episode's first) nearer than `margin`, squared, are
    # pushed apart: apart * max(0, margin - |z' - z|^2), the mean over a
    # batch's pairs.
    var pd = Int(place32) if place32 > 0 else d
    if apart > 0.0 and j < pd:
        var per_pair = apart / Float32((n // length) * (length - 1))
        var here = z[f * d + j]
        if t < length - 1:
            var act = Int(a[f])
            var nxt = Int(a[f + 1])
            if (act & 4) == 0 and (nxt & 8) == 0:
                var far: Float32 = 0.0
                for q in range(pd):
                    var x = z[(f + 1) * d + q] - z[f * d + q]
                    far += x * x
                if far < margin:
                    g += per_pair * 2.0 * (z[(f + 1) * d + j] - here)
        if t > 0:
            var act = Int(a[f - 1])
            var nxt = Int(a[f])
            if (act & 4) == 0 and (nxt & 8) == 0:
                var far: Float32 = 0.0
                for q in range(pd):
                    var x = z[f * d + q] - z[(f - 1) * d + q]
                    far += x * x
                if far < margin:
                    g -= per_pair * 2.0 * (here - z[(f - 1) * d + j])
    # Eat: whether the frame's action eats a pellet (its bit 16), read
    # from the latent by a row of weights an action: the cross-entropy,
    # the mean over a batch's frames.
    if eat > 0.0:
        var act = Int(a[f])
        var base = (act & 3) * (d + 1)
        var logit = ew[base + d]
        for q in range(d):
            logit += ew[base + q] * z[f * d + q]
        var said: Float32 = 1.0 / (1.0 + exp(-logit))
        var ate: Float32 = 1.0 if (act & 16) != 0 else 0.0
        g += eat * (said - ate) * ew[base + j] / Float32(n)
    gz[tid] = g


# What a row of the see head is to say of a record: a tile's bit of its
# sight (see_bit), or with `code` from 2^30 (predictor_colours with 22
# rows a colour; its low bits the radius of his sight) where a colour's
# ghost is from him, by the record's columns and rows: a colour 2 side
# rows, one a column of his sight, then one a row, the one the ghost is
# in told 1 (none with it out of his sight).
def see_y[
    LT: TensorLayout
](
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin], record: Int, row: Int, code: Int,
    record_bytes: Int,
) -> Float32:
    comptime assert bytes.flat_rank == 1, "rows"
    if (code >> 30) == 0:
        return sight_bit(bytes, record, see_bit(row, code), record_bytes)
    var r = code & 255
    var side = 2 * r + 1
    var kind = row // (2 * side)
    var axis = (row % (2 * side)) // side
    var j = row % side
    var at = 32 + record * record_bytes
    var gc = Int(bytes[at + 4 + 2 * kind])
    var gr = Int(bytes[at + 5 + 2 * kind])
    if gc == 255:
        return Float32(0.0)
    var dx = ((gc - Int(bytes[at + 2]) + 42) % 28) - 14
    var dy = gr - Int(bytes[at + 3])
    if dx < -r or dx > r or dy < -r or dy > r:
        return Float32(0.0)
    var hit = (dx + r == j) if axis == 0 else (dy + r == j)
    return Float32(1.0) if hit else Float32(0.0)


# The see term: of a frame's tile, what was said of it less what is
# there (the tile's bit `channel` of the record's sight).
def joint_see_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    sw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sres: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, tiles32: Int32, channel: Int32, record_bytes: Int32,
    place32: Int32, up: Float32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var tiles = Int(tiles32)
    var tid = global_idx.x
    if tid >= Int(n32) * tiles:
        return
    var f = tid // tiles
    var t = tid % tiles
    var base = t * (d + 1)
    var logit = sw[base + d]
    for q in range(Int(place32), d):
        logit += sw[base + q] * z[f * d + q]
    var y = see_y(bytes, Int(seq[f]), t, Int(channel), Int(record_bytes))
    var times: Float32 = up if y > 0.5 else 1.0
    sres[tid] = times * (Float32(1.0) / (1.0 + exp(-logit)) - y)


# The see term of the guesses: what the head as it is says of a tile
# from the guess of a frame, less what is on it in that frame. The head
# does not learn from it; the predictor does, and what it guessed from.
def joint_fore_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    w: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    f: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    act: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    sw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    fres: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
    tiles32: Int32, channel: Int32, record_bytes: Int32, place32: Int32,
    up: Float32, residual: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hid = Int(hid32)
    var tiles = Int(tiles32)
    var nin = Int(hist32) * d + Int(emb32)
    var tid = global_idx.x
    if tid >= Int(batch) * tiles:
        return
    var b = tid // tiles
    var t = tid % tiles
    var i = Int(at[b])
    if (Int(act[b]) & 8) != 0:
        fres[tid] = Float32(0.0)
        return
    var o_c = hid * nin + hid + ACTIONS * d * hid + ACTIONS * d + ACTIONS * Int(emb32)
    var base = t * (d + 1)
    var logit = sw[base + d]
    for q in range(Int(place32), d):
        var guess = f[b * d + q]
        if residual != 0:
            guess = z[i * d + q] + w[o_c + q] * guess
        logit += sw[base + q] * guess
    var y = see_y(bytes, Int(seq[i + 1]), t, Int(channel), Int(record_bytes))
    var times: Float32 = up if y > 0.5 else 1.0
    fres[tid] = times * (Float32(1.0) / (1.0 + exp(-logit)) - y)


# Its dL/dguess, added to the prediction's and kept by itself too.
def joint_fore_dz_kernel[
    LT: TensorLayout
](
    sw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    fres: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    dzs: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, batch: Int32, tiles32: Int32, fore: Float32, place32: Int32,
):
    comptime assert dz.flat_rank == 1, "rows"
    var d = Int(d32)
    var tiles = Int(tiles32)
    var tid = global_idx.x
    if tid >= Int(batch) * d:
        return
    var b = tid // d
    var j = tid % d
    var by: Float32 = 0.0
    if j >= Int(place32):
        for t in range(tiles):
            by += fres[b * tiles + t] * sw[t * (d + 1) + j]
        by = fore * by / Float32(Int(batch) * tiles)
    dzs[tid] = by
    dz[tid] = dz[tid] + by


# The frame guessed is no part of that term: what joint_gz_kernel took
# from its dL/dz with the prediction's is given back.
def joint_fore_gz_kernel[
    LT: TensorLayout
](
    dzs: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, hist32: Int32, length32: Int32, n32: Int32,
):
    comptime assert gz.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var length = Int(length32)
    var tid = global_idx.x
    if tid >= Int(n32) * d:
        return
    var fr = tid // d
    var j = tid % d
    var r = fr // length
    var t = fr % length
    if t < hist:
        return
    var b = r * (length - hist) + t - hist
    gz[tid] = gz[tid] + dzs[b * d + j]


# Its dL/dz, added to the others' (a kernel of its own: with these
# arguments more joint_gz_kernel would have 33, and past 32 they did
# not arrive as sent).
def joint_see_gz_kernel[
    LT: TensorLayout
](
    sw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sres: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, tiles32: Int32, see: Float32, place32: Int32,
):
    comptime assert gz.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var tiles = Int(tiles32)
    var tid = global_idx.x
    if tid >= n * d:
        return
    var f = tid // d
    var j = tid % d
    if j < Int(place32):
        return
    var by: Float32 = 0.0
    for t in range(tiles):
        by += sres[f * tiles + t] * sw[t * (d + 1) + j]
    gz[tid] = gz[tid] + see * by / Float32(n * tiles)


# A frame's: its cross-entropy summed over the tiles, what was said
# summed over the tiles with the bit, how many those are, and what was
# said summed over the others.
def joint_see_told_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    bytes: ImmTileTensor[.uint8, LT, ImmUntrackedOrigin],
    seq: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    sw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    told: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, tiles32: Int32, channel: Int32, record_bytes: Int32,
    place32: Int32, up: Float32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var tiles = Int(tiles32)
    var f = global_idx.x
    if f >= Int(n32):
        return
    var record = Int(seq[f])
    var loss: Float32 = 0.0
    var on: Float32 = 0.0
    var count: Float32 = 0.0
    var others: Float32 = 0.0
    for t in range(tiles):
        var base = t * (d + 1)
        var logit = sw[base + d]
        for q in range(Int(place32), d):
            logit += sw[base + q] * z[f * d + q]
        var y = see_y(bytes, record, t, Int(channel), Int(record_bytes))
        var size = logit if logit > 0.0 else -logit
        loss += (up if y > 0.5 else Float32(1.0)) * (
            log(1.0 + exp(-size)) + (logit if logit > 0.0 else Float32(0.0)) - y * logit
        )
        var said: Float32 = 1.0 / (1.0 + exp(-logit))
        if y > 0.5:
            on += said
            count += 1.0
        else:
            others += said
    told[4 * f] = loss
    told[4 * f + 1] = on
    told[4 * f + 2] = count
    told[4 * f + 3] = others


# Its weights' gradient (a thread a weight, over the batch's frames),
# times `see`.
def joint_see_grad_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sres: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    sg: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, tiles32: Int32, see: Float32, place32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var tiles = Int(tiles32)
    var p = global_idx.x
    if p >= tiles * (d + 1):
        return
    var t = p // (d + 1)
    var j = p % (d + 1)
    var g: Float32 = 0.0
    for f in range(n if j >= Int(place32) else 0):
        var x: Float32 = z[f * d + j] if j < d else 1.0
        g += sres[f * tiles + t] * x
    sg[p] = see * g / Float32(n * tiles)


# The same here, in f64, for the check: the term's mean over the frames
# and the tiles (before its weight), its gradient times `weight` added
# to `gz` and, by the weights `w` (a row of d and a bias a tile), into
# `gw`; `y` what is on each frame's tiles.
def see_here(
    d: Int, tiles: Int, place: Int, up: Float64, weight: Float64, w: List[Float64], z: List[Float64],
    y: List[Float64], mut gz: List[Float64], mut gw: List[Float64],
) -> Float64:
    var frames = len(y) // tiles
    var total = 0.0
    var per = weight / Float64(frames * tiles)
    for f in range(frames):
        for t in range(tiles):
            var base = t * (d + 1)
            var logit = w[base + d]
            for q in range(place, d):
                logit += w[base + q] * z[f * d + q]
            var there = y[f * tiles + t]
            var times = up if there > 0.5 else 1.0
            total += times * (log(1.0 + exp(-abs(logit))) + max(logit, 0.0) - there * logit)
            var said = 1.0 / (1.0 + exp(-logit))
            if len(gz) > 0:
                for q in range(place, d):
                    gz[f * d + q] += per * times * (said - there) * w[base + q]
            if len(gw) > 0:
                for q in range(place, d):
                    gw[base + q] += per * times * (said - there) * z[f * d + q]
                gw[base + d] += per * times * (said - there)
    return total / Float64(frames * tiles)


# What a frame's action word tells head `k` of the eat term, 0 to 1:
# 0 the action ate a pellet (bit 16); 1 it got him caught (bit 32); then
# seven bits each, in 127ths: 2 (from 256) the pellets ahead, each step
# later counting 0.9 of one now, a tenth of that sum; 3 (from 32768)
# being caught ahead, by 0.9 a step; 4 (from 4194304) how near the
# nearest pellet is after the step, 0.9 a step of the way to it.
# encoder.ent's load and learn_map.ent's told_near make the word.
def told_of(act: Int, k: Int) -> Float32:
    if k == 0:
        return Float32(1.0) if (act & 16) != 0 else Float32(0.0)
    if k == 1:
        return Float32(1.0) if (act & 32) != 0 else Float32(0.0)
    if k == 5:
        return Float32(1.0) if (act & 4) != 0 else Float32(0.0)
    if k == 6:
        return Float32(1.0) if (act & (1 << 29)) != 0 else Float32(0.0)
    return Float32((act >> (8 + 7 * (k - 2))) & 127) / 127.0


# The eat term of a frame: its heads' cross-entropies and what they said.
def joint_eat_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    ew: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    told: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, heads32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var heads = Int(heads32)
    var f = global_idx.x
    if f >= Int(n32):
        return
    var act = Int(a[f])
    for k in range(heads):
        var base = (k * 4 + (act & 3)) * (d + 1)
        var logit = ew[base + d]
        for q in range(d):
            logit += ew[base + q] * z[f * d + q]
        var size = logit if logit > 0.0 else -logit
        var loss: Float32 = log(1.0 + exp(-size)) + (logit if logit > 0.0 else Float32(0.0))
        loss -= told_of(act, k) * logit
        told[2 * (f * heads + k)] = loss
        told[2 * (f * heads + k) + 1] = Float32(1.0) / (1.0 + exp(-logit))


# The heads after the first, their dL/dz added to the others' (the
# first's is in joint_gz_kernel).
def joint_told_gz_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    ew: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gz: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, eat: Float32, heads32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var tid = global_idx.x
    if tid >= n * d:
        return
    var f = tid // d
    var j = tid % d
    var act = Int(a[f])
    var g: Float32 = 0.0
    for k in range(1, Int(heads32)):
        var base = (k * 4 + (act & 3)) * (d + 1)
        var logit = ew[base + d]
        for q in range(d):
            logit += ew[base + q] * z[f * d + q]
        var said: Float32 = 1.0 / (1.0 + exp(-logit))
        g += eat * (said - told_of(act, k)) * ew[base + j] / Float32(n)
    gz[tid] = gz[tid] + g


# Its weights' gradient (a thread a weight, over the batch's frames of
# the weight's action), times `eat`.
def joint_eat_grad_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    ew: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    eg: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, n32: Int32, eat: Float32, heads32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var n = Int(n32)
    var p = global_idx.x
    if p >= Int(heads32) * 4 * (d + 1):
        return
    var mine = (p // (d + 1)) % 4
    var head = p // (4 * (d + 1))
    var j = p % (d + 1)
    var base = (p // (d + 1)) * (d + 1)
    var g: Float32 = 0.0
    for f in range(n):
        var act = Int(a[f])
        if (act & 3) == mine:
            var logit = ew[base + d]
            for q in range(d):
                logit += ew[base + q] * z[f * d + q]
            var said: Float32 = 1.0 / (1.0 + exp(-logit))
            var ate: Float32 = told_of(act, head)
            var x: Float32 = z[f * d + j] if j < d else 1.0
            g += (said - ate) * x
    eg[p] = eat * g / Float32(n)


# The same here, in f64, for the check: the term's mean over the frames
# (before its weight), its gradient times `weight` added to `gz` and, by
# the weights `w` (4 rows of d and a bias), into `gw`; how many ate.
def eat_here(
    d: Int, weight: Float64, w: List[Float64], z: List[Float64], a: List[Int],
    mut gz: List[Float64], mut gw: List[Float64], mut ate: Int,
) -> Float64:
    var frames = len(a)
    var total = 0.0
    ate = 0
    var heads = len(w) // (4 * (d + 1))
    for f in range(frames):
        if (a[f] & 16) != 0:
            ate += 1
        for k in range(heads):
            var base = (k * 4 + (a[f] & 3)) * (d + 1)
            var logit = w[base + d]
            for q in range(d):
                logit += w[base + q] * z[f * d + q]
            var y = Float64(told_of(a[f], k))
            total += log(1.0 + exp(-abs(logit))) + max(logit, 0.0) - y * logit
            var said = 1.0 / (1.0 + exp(-logit))
            if len(gz) > 0:
                for q in range(d):
                    gz[f * d + q] += weight * (said - y) * w[base + q] / Float64(frames)
            if len(gw) > 0:
                for q in range(d):
                    gw[base + q] += weight * (said - y) * z[f * d + q] / Float64(frames)
                gw[base + d] += weight * (said - y) / Float64(frames)
    return total / Float64(frames)


# The apart term of a frame and the next: max(0, margin - their squared
# distance) where he moved between them, else nought.
def joint_apart_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    short: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, length32: Int32, n32: Int32, margin: Float32, place32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var f = global_idx.x
    if f >= Int(n32):
        return
    var by: Float32 = 0.0
    if f % Int(length32) < Int(length32) - 1:
        var act = Int(a[f])
        var nxt = Int(a[f + 1])
        if (act & 4) == 0 and (nxt & 8) == 0:
            var far: Float32 = 0.0
            for q in range(Int(place32) if place32 > 0 else d):
                var x = z[(f + 1) * d + q] - z[f * d + q]
                far += x * x
            if far < margin:
                by = margin - far
    short[f] = by


# The same here, in f64, for the check: the term's mean over the pairs
# (before its weight), its gradient times `weight` added to `gz`, and how
# many pairs were short of the margin.
def apart_here(
    d: Int, length: Int, place: Int, margin: Float64, weight: Float64,
    z: List[Float64], a: List[Int], mut gz: List[Float64], mut short: Int,
) -> Float64:
    var frames = len(a)
    var pairs = Float64((frames // length) * (length - 1))
    var total = 0.0
    short = 0
    var pd = place if place > 0 else d
    for f in range(frames):
        if f % length == length - 1:
            continue
        if (a[f] & 4) != 0 or (a[f + 1] & 8) != 0:
            continue
        var far = 0.0
        for q in range(pd):
            var x = z[(f + 1) * d + q] - z[f * d + q]
            far += x * x
        if far < margin:
            short += 1
            total += margin - far
            for q in range(pd):
                var x = z[(f + 1) * d + q] - z[f * d + q]
                if len(gz) > 0:
                    gz[(f + 1) * d + q] -= weight * 2.0 * x / pairs
                    gz[f * d + q] += weight * 2.0 * x / pairs
    return total / pairs


# The carried state on the GPU (Model.gru_step and evaluate's way back
# through it, in Float32). The states, a frame's after another, in `st`;
# what made a unit's (reset, update, new, what the reset gates) in `gate`,
# four a unit; dL/d(the three gates before their squashing) in `dl`, three
# a unit; dL/dstate in `ds`. `carry`: the states the runs begin from.
#
# Frame t of every run: its state from the one before.
def rec_step_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    carry: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    st: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    gate: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, s32: Int32, hid32: Int32, length32: Int32, runs32: Int32, t32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var S = Int(s32)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= Int(runs32) * S:
        return
    var r = tid // S
    var u = tid % S
    var f = r * Int(length32) + t
    var stride = d + S + 1
    var G = S * stride
    var rr = Int(hid32) * S + u * stride
    var ru = rr + G
    var rn = ru + G
    var ar = rw[rr + d + S]
    var au = rw[ru + d + S]
    var cx = rw[rn + d + S]
    var ch = rw[Int(hid32) * S + 3 * G + u]
    for j in range(d):
        var x = z[f * d + j]
        ar += rw[rr + j] * x
        au += rw[ru + j] * x
        cx += rw[rn + j] * x
    var mine: Float32 = 0.0
    if (Int(a[f]) & 8) == 0:
        if t == 0:
            for j in range(S):
                var x = carry[r * S + j]
                ar += rw[rr + d + j] * x
                au += rw[ru + d + j] * x
                ch += rw[rn + d + j] * x
            mine = carry[r * S + u]
        else:
            for j in range(S):
                var x = st[(f - 1) * S + j]
                ar += rw[rr + d + j] * x
                au += rw[ru + d + j] * x
                ch += rw[rn + d + j] * x
            mine = st[(f - 1) * S + u]
    var gr = sigmoid32(ar)
    var q = sigmoid32(au)
    var nw = tanh(cx + gr * ch)
    st[f * S + u] = (1.0 - q) * nw + q * mine
    gate[(f * S + u) * 4] = gr
    gate[(f * S + u) * 4 + 1] = q
    gate[(f * S + u) * 4 + 2] = nw
    gate[(f * S + u) * 4 + 3] = ch


# dL/dstate of every frame from the guess made at it (the hidden layer's
# weights from the state), nought where none is made.
def rec_dstate_kernel[
    LT: TensorLayout
](
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    ds: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    hist32: Int32, length32: Int32, hid32: Int32, s32: Int32, frames32: Int32,
):
    comptime assert rw.flat_rank == 1, "rows"
    var S = Int(s32)
    var hid = Int(hid32)
    var hist = Int(hist32)
    var length = Int(length32)
    var tid = global_idx.x
    if tid >= Int(frames32) * S:
        return
    var f = tid // S
    var j = tid % S
    var t = f % length
    var g: Float32 = 0.0
    if t >= hist - 1 and t <= length - 2:
        var b = (f // length) * (length - hist) + t - (hist - 1)
        for u in range(hid):
            g += rw[u * S + j] * dh[b * hid + u]
    ds[tid] = g


# Frame t of every run, on the way back: dL/d(its gates before their
# squashing) from dL/d(its state).
def rec_back_kernel[
    LT: TensorLayout
](
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    carry: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    st: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gate: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    ds: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dl: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    s32: Int32, length32: Int32, runs32: Int32, t32: Int32,
):
    comptime assert a.flat_rank == 1, "rows"
    var S = Int(s32)
    var t = Int(t32)
    var tid = global_idx.x
    if tid >= Int(runs32) * S:
        return
    var r = tid // S
    var u = tid % S
    var f = r * Int(length32) + t
    var mine: Float32 = 0.0
    if (Int(a[f]) & 8) == 0:
        if t == 0:
            mine = carry[r * S + u]
        else:
            mine = st[(f - 1) * S + u]
    var dh = ds[f * S + u]
    var gr = gate[(f * S + u) * 4]
    var q = gate[(f * S + u) * 4 + 1]
    var nw = gate[(f * S + u) * 4 + 2]
    var ch = gate[(f * S + u) * 4 + 3]
    var dan = dh * (1.0 - q) * (1.0 - nw * nw)
    dl[(f * S + u) * 3] = dan * ch * gr * (1.0 - gr)
    dl[(f * S + u) * 3 + 1] = dh * (mine - nw) * q * (1.0 - q)
    dl[(f * S + u) * 3 + 2] = dan


# And from them dL/d(the state before), added to what its own guess gave
# (t >= 1; nothing where the frame begins an episode).
def rec_carry_kernel[
    LT: TensorLayout
](
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    rw: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gate: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dl: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    ds: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, s32: Int32, hid32: Int32, length32: Int32, runs32: Int32, t32: Int32,
):
    comptime assert a.flat_rank == 1, "rows"
    var d = Int(d32)
    var S = Int(s32)
    var tid = global_idx.x
    if tid >= Int(runs32) * S:
        return
    var r = tid // S
    var j = tid % S
    var f = r * Int(length32) + Int(t32)
    if (Int(a[f]) & 8) != 0:
        return
    var stride = d + S + 1
    var G = S * stride
    var base = Int(hid32) * S + d + j
    var g = ds[f * S + j] * gate[(f * S + j) * 4 + 1]
    for u in range(S):
        var at = (f * S + u) * 3
        var row = base + u * stride
        g += (
            rw[row] * dl[at]
            + rw[row + G] * dl[at + 1]
            + rw[row + 2 * G] * dl[at + 2]
            * gate[(f * S + u) * 4]
        )
    ds[(f - 1) * S + j] = ds[(f - 1) * S + j] + g


# The gradient of one of the state's weights, summed over the batch.
def rec_grad_kernel[
    LT: TensorLayout
](
    z: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    a: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    at: ImmTileTensor[.int32, LT, ImmUntrackedOrigin],
    dh: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    carry: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    st: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    gate: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    dl: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    rg: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    d32: Int32, s32: Int32, hid32: Int32, length32: Int32, frames32: Int32, rows32: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var S = Int(s32)
    var hid = Int(hid32)
    var length = Int(length32)
    var frames = Int(frames32)
    var stride = d + S + 1
    var G = S * stride
    var i = global_idx.x
    if i >= hid * S + 3 * G + S:
        return
    var g: Float32 = 0.0
    if i < hid * S:
        var u = i // S
        var j = i % S
        for b in range(Int(rows32)):
            g += dh[b * hid + u] * st[Int(at[b]) * S + j]
    elif i < hid * S + 3 * G:
        var k = i - hid * S
        var which = k // G
        var u = (k % G) // stride
        var c = (k % G) % stride
        for f in range(frames):
            var delta = dl[(f * S + u) * 3 + which]
            if c < d:
                g += delta * z[f * d + c]
            elif c < d + S:
                if (Int(a[f]) & 8) == 0:
                    if which == 2:
                        delta *= gate[(f * S + u) * 4]
                    if f % length == 0:
                        g += delta * carry[(f // length) * S + c - d]
                    else:
                        g += delta * st[(f - 1) * S + c - d]
            else:
                g += delta
    else:
        var u = i - hid * S - 3 * G
        for f in range(frames):
            g += dl[(f * S + u) * 3 + 2] * gate[(f * S + u) * 4]
    rg[i] = g


# The runs' last states kept, for the next batch to begin from.
def rec_keep_kernel[
    LT: TensorLayout
](
    st: ImmTileTensor[.float32, LT, ImmUntrackedOrigin],
    carry: MutTileTensor[.float32, LT, MutUntrackedOrigin],
    s32: Int32, length32: Int32, runs32: Int32,
):
    comptime assert st.flat_rank == 1, "rows"
    var S = Int(s32)
    var tid = global_idx.x
    if tid >= Int(runs32) * S:
        return
    var r = tid // S
    carry[tid] = st[(r * Int(length32) + Int(length32) - 1) * S + tid % S]


struct GpuJoint(Movable):
    var size: Int
    var room: Int
    var dirs: Int
    var bw: DeviceBuffer[DType.float32]
    var bg: DeviceBuffer[DType.float32]
    var bm: DeviceBuffer[DType.float32]
    var bv: DeviceBuffer[DType.float32]
    var ba: DeviceBuffer[DType.int32]
    var bat: DeviceBuffer[DType.int32]
    var bact: DeviceBuffer[DType.int32]
    var bbefore: DeviceBuffer[DType.float32]
    var bafter: DeviceBuffer[DType.float32]
    var bdh: DeviceBuffer[DType.float32]
    var bf: DeviceBuffer[DType.float32]
    var bdz: DeviceBuffer[DType.float32]
    var bloss: DeviceBuffer[DType.float32]
    var bshort: DeviceBuffer[DType.float32]
    var short: List[Float32]
    var bew: DeviceBuffer[DType.float32]  # the eat term's weights, their gradient, Adam's
    var beg: DeviceBuffer[DType.float32]
    var bem: DeviceBuffer[DType.float32]
    var bev: DeviceBuffer[DType.float32]
    var beat: DeviceBuffer[DType.float32]  # a frame's loss and what was said
    var ew: List[Float32]
    var eaten: List[Float32]
    var tiles: Int  # the see term's: the tiles in sight, its weights, gradient, Adam's
    var bsw: DeviceBuffer[DType.float32]
    var bsg: DeviceBuffer[DType.float32]
    var bsm: DeviceBuffer[DType.float32]
    var bsv2: DeviceBuffer[DType.float32]
    var bsres: DeviceBuffer[DType.float32]  # a frame's tile: said less there
    var bfres: DeviceBuffer[DType.float32]  # the same of a guess
    var bdzs: DeviceBuffer[DType.float32]  # the guesses' see term's dL/dguess
    var bseen: DeviceBuffer[DType.float32]  # a frame's four sums
    var sw: List[Float32]
    var seen: List[Float32]
    var bdx: DeviceBuffer[DType.float32]
    var bu: DeviceBuffer[DType.float32]
    var bsv: DeviceBuffer[DType.float32]
    var bslow: DeviceBuffer[DType.float32]
    var a: List[Int32]
    var u: List[Float32]
    var loss: List[Float32]
    var sv: List[Float32]
    var slow: List[Float32]
    var wf: List[Float32]
    # The carried state's (one number each where there is none).
    var st: Int
    var rsize: Int
    var brw: DeviceBuffer[DType.float32]
    var brg: DeviceBuffer[DType.float32]
    var brm: DeviceBuffer[DType.float32]
    var brv: DeviceBuffer[DType.float32]
    var bst: DeviceBuffer[DType.float32]
    var bgate: DeviceBuffer[DType.float32]
    var bdl: DeviceBuffer[DType.float32]
    var bds: DeviceBuffer[DType.float32]
    var bcarry: DeviceBuffer[DType.float32]
    var rwf: List[Float32]
    var hc: List[Float32]

    # The model's weights and what its Adam has gathered, there.
    def __init__(out self, ctx: DeviceContext, model: Model, room: Int, tiles: Int) raises:
        var d = model.d
        var size = model.size
        self.size = size
        self.room = room
        self.dirs = model.dirs
        self.bw = ctx.enqueue_create_buffer[.float32](size)
        self.bg = ctx.enqueue_create_buffer[.float32](size)
        self.bm = ctx.enqueue_create_buffer[.float32](size)
        self.bv = ctx.enqueue_create_buffer[.float32](size)
        self.ba = ctx.enqueue_create_buffer[.int32](room)
        self.bat = ctx.enqueue_create_buffer[.int32](room)
        self.bact = ctx.enqueue_create_buffer[.int32](room)
        self.bbefore = ctx.enqueue_create_buffer[.float32](room * model.hid)
        self.bafter = ctx.enqueue_create_buffer[.float32](room * model.hid)
        self.bdh = ctx.enqueue_create_buffer[.float32](room * model.hid)
        self.bf = ctx.enqueue_create_buffer[.float32](room * d)
        self.bdz = ctx.enqueue_create_buffer[.float32](room * d)
        self.bloss = ctx.enqueue_create_buffer[.float32](room * d)
        self.bshort = ctx.enqueue_create_buffer[.float32](room)
        self.short = List[Float32](length=room, fill=0.0)
        var rows = model.heads * 4 * (d + 1)
        self.bew = ctx.enqueue_create_buffer[.float32](rows)
        self.beg = ctx.enqueue_create_buffer[.float32](rows)
        self.bem = ctx.enqueue_create_buffer[.float32](rows)
        self.bev = ctx.enqueue_create_buffer[.float32](rows)
        self.bem.enqueue_fill(0.0)
        self.bev.enqueue_fill(0.0)
        self.beat = ctx.enqueue_create_buffer[.float32](2 * model.heads * room)
        self.eaten = List[Float32](length=max(2 * model.heads * room, rows), fill=0.0)
        self.ew = List[Float32](length=rows, fill=0.0)
        var ekey = mix(model.seed ^ 0xEA7)
        for i in range(rows):
            self.ew[i] = Float32(0.1 * normal(ekey, UInt64(i)))
        ctx.enqueue_copy(dst_buf=self.bew, src_ptr=self.ew.unsafe_ptr())
        ctx.synchronize()
        held(self.ew)
        self.tiles = tiles
        var srows = tiles * (d + 1)
        self.bsw = ctx.enqueue_create_buffer[.float32](srows)
        self.bsg = ctx.enqueue_create_buffer[.float32](srows)
        self.bsm = ctx.enqueue_create_buffer[.float32](srows)
        self.bsv2 = ctx.enqueue_create_buffer[.float32](srows)
        self.bsm.enqueue_fill(0.0)
        self.bsv2.enqueue_fill(0.0)
        self.bfres = ctx.enqueue_create_buffer[.float32](room * tiles)
        self.bdzs = ctx.enqueue_create_buffer[.float32](room * model.d)
        self.bsres = ctx.enqueue_create_buffer[.float32](room * tiles)
        self.bsres.enqueue_fill(0.0)
        self.bseen = ctx.enqueue_create_buffer[.float32](4 * room)
        self.seen = List[Float32](length=4 * room, fill=0.0)
        self.sw = List[Float32](length=srows, fill=0.0)
        var skey = mix(model.seed ^ 0x5EE)
        for i in range(srows):
            self.sw[i] = Float32(0.1 * normal(skey, UInt64(i)))
        ctx.enqueue_copy(dst_buf=self.bsw, src_ptr=self.sw.unsafe_ptr())
        ctx.synchronize()
        held(self.sw)
        self.bdx = ctx.enqueue_create_buffer[.float32](room * model.emb)
        self.bu = ctx.enqueue_create_buffer[.float32](model.dirs * d)
        self.bsv = ctx.enqueue_create_buffer[.float32](model.dirs * 3)
        self.bslow = ctx.enqueue_create_buffer[.float32](3 * d + 1)
        self.bslow.enqueue_fill(0.0)
        self.a = List[Int32](length=room, fill=0)
        self.u = List[Float32](length=model.dirs * d, fill=0.0)
        self.loss = List[Float32](length=room * d, fill=0.0)
        self.sv = List[Float32](length=model.dirs * 3, fill=0.0)
        self.slow = List[Float32](length=3 * d + 1, fill=0.0)
        self.wf = List[Float32](length=size, fill=0.0)
        for i in range(size):
            self.wf[i] = Float32(model.w[i])
        ctx.enqueue_copy(dst_buf=self.bw, src_ptr=self.wf.unsafe_ptr())
        ctx.synchronize()
        for i in range(size):
            self.wf[i] = Float32(model.m[i])
        ctx.enqueue_copy(dst_buf=self.bm, src_ptr=self.wf.unsafe_ptr())
        ctx.synchronize()
        for i in range(size):
            self.wf[i] = Float32(model.v[i])
        ctx.enqueue_copy(dst_buf=self.bv, src_ptr=self.wf.unsafe_ptr())
        ctx.synchronize()
        var S = model.st
        var rsize = max(model.rsize, 1)
        self.st = S
        self.rsize = model.rsize
        self.brw = ctx.enqueue_create_buffer[.float32](rsize)
        self.brg = ctx.enqueue_create_buffer[.float32](rsize)
        self.brm = ctx.enqueue_create_buffer[.float32](rsize)
        self.brv = ctx.enqueue_create_buffer[.float32](rsize)
        self.bst = ctx.enqueue_create_buffer[.float32](max(room * S, 1))
        self.bgate = ctx.enqueue_create_buffer[.float32](max(room * S * 4, 1))
        self.bdl = ctx.enqueue_create_buffer[.float32](max(room * S * 3, 1))
        self.bds = ctx.enqueue_create_buffer[.float32](max(room * S, 1))
        self.bcarry = ctx.enqueue_create_buffer[.float32](max(room * S, 1))
        self.bcarry.enqueue_fill(0.0)
        self.bdl.enqueue_fill(0.0)
        self.rwf = List[Float32](length=rsize, fill=0.0)
        self.hc = List[Float32](length=max(room * S, 1), fill=0.0)
        for i in range(model.rsize):
            self.rwf[i] = Float32(model.rw[i])
        ctx.enqueue_copy(dst_buf=self.brw, src_ptr=self.rwf.unsafe_ptr())
        ctx.synchronize()
        for i in range(model.rsize):
            self.rwf[i] = Float32(model.rm[i])
        ctx.enqueue_copy(dst_buf=self.brm, src_ptr=self.rwf.unsafe_ptr())
        ctx.synchronize()
        for i in range(model.rsize):
            self.rwf[i] = Float32(model.rv[i])
        ctx.enqueue_copy(dst_buf=self.brv, src_ptr=self.rwf.unsafe_ptr())
        ctx.synchronize()
        held(self.rwf)

    # They come back into the model.
    def home(mut self, ctx: DeviceContext, mut model: Model) raises:
        ctx.enqueue_copy(dst_ptr=self.wf.unsafe_ptr(), src_buf=self.bw)
        ctx.synchronize()
        for i in range(self.size):
            model.w[i] = Float64(self.wf[i])
        ctx.enqueue_copy(dst_ptr=self.wf.unsafe_ptr(), src_buf=self.bm)
        ctx.synchronize()
        for i in range(self.size):
            model.m[i] = Float64(self.wf[i])
        ctx.enqueue_copy(dst_ptr=self.wf.unsafe_ptr(), src_buf=self.bv)
        ctx.synchronize()
        for i in range(self.size):
            model.v[i] = Float64(self.wf[i])
        if self.rsize > 0:
            ctx.enqueue_copy(dst_ptr=self.rwf.unsafe_ptr(), src_buf=self.brw)
            ctx.synchronize()
            for i in range(self.rsize):
                model.rw[i] = Float64(self.rwf[i])
            ctx.enqueue_copy(dst_ptr=self.rwf.unsafe_ptr(), src_buf=self.brm)
            ctx.synchronize()
            for i in range(self.rsize):
                model.rm[i] = Float64(self.rwf[i])
            ctx.enqueue_copy(dst_ptr=self.rwf.unsafe_ptr(), src_buf=self.brv)
            ctx.synchronize()
            for i in range(self.rsize):
                model.rv[i] = Float64(self.rwf[i])
            held(self.rwf)
        ctx.enqueue_copy(dst_ptr=self.sw.unsafe_ptr(), src_buf=self.bsw)
        ctx.synchronize()
        model.sw = List[Float64](length=len(self.sw), fill=0.0)
        for i in range(len(self.sw)):
            model.sw[i] = Float64(self.sw[i])
        held(self.sw)
        ctx.enqueue_copy(dst_ptr=self.ew.unsafe_ptr(), src_buf=self.bew)
        ctx.synchronize()
        model.ew = List[Float64](length=len(self.ew), fill=0.0)
        for i in range(len(self.ew)):
            model.ew[i] = Float64(self.ew[i])
        held(self.ew)


# A batch: the frames of enc.seq encoded, the predictor's loss of their
# latents (runs of `length`; joint.a their actions) and its gradients, a
# step of Adam for both when `learn`. The loss; its parts in model.parts.
def joint_step(
    mut enc: GpuEncoder, mut joint: GpuJoint, mut model: Model, frames: Int,
    length: Int, draw: UInt64, rate: Float32, learn: Bool,
) raises -> Float64:
    var d = model.d
    var hid = model.hid
    var hist = model.hist
    var emb = model.emb
    var size = model.size
    var room = joint.room
    var rows = (frames // length) * (length - hist)
    # (the directions of this draw, as Model.evaluate's)
    var key = mix(model.seed ^ mix(draw ^ 0xD1EC7))
    for dir in range(model.dirs):
        var norm = 0.0
        for j in range(d):
            var x = normal(key, UInt64(dir * d + j))
            norm += x * x
        norm = sqrt(norm)
        for j in range(d):
            joint.u[dir * d + j] = Float32(normal(key, UInt64(dir * d + j)) / norm)
    enc.forward(frames)
    var lz = row_major(enc.room * enc.classes)
    var owning = model.place > 0 and model.own > 0
    var lw = row_major(size)
    var lb = row_major(room)
    var lh = row_major(room * hid)
    var lo = row_major(room * d)
    var le = row_major(room * emb)
    var lu = row_major(model.dirs * d)
    var lsv = row_major(model.dirs * 3)
    var lsl = row_major(3 * d + 1)
    var lew = row_major(model.heads * 4 * (d + 1))
    var lea = row_major(2 * model.heads * room)
    var tiles = joint.tiles
    var lsw = row_major(tiles * (d + 1))
    var lsres = row_major(room * tiles)
    var lseen = row_major(4 * room)
    var S = model.st
    var runs = frames // length
    var lrw = row_major(max(model.rsize, 1))
    var lst = row_major(max(room * S, 1))
    var lgate = row_major(max(room * S * 4, 1))
    var ldl = row_major(max(room * S * 3, 1))
    comptime recstep = rec_step_kernel[type_of(lz)]
    comptime recds = rec_dstate_kernel[type_of(lrw)]
    comptime recback = rec_back_kernel[type_of(lb)]
    comptime reccarry = rec_carry_kernel[type_of(lb)]
    comptime recgrad = rec_grad_kernel[type_of(lz)]
    comptime reckeep = rec_keep_kernel[type_of(lst)]
    var s32 = Int32(S)
    comptime rowsk = joint_rows_kernel[type_of(lb)]
    comptime hidden = hidden_kernel[type_of(lz)]
    comptime out = out_kernel[type_of(lz)]
    comptime back = back_kernel[type_of(lw)]
    comptime embed = embed_kernel[type_of(lw)]
    comptime grads = grad_kernel[type_of(lz)]
    comptime adam = adam_kernel[type_of(lw)]
    comptime svk = joint_sv_kernel[type_of(lz)]
    comptime slowk = joint_slow_kernel[type_of(lz)]
    comptime gzk = joint_gz_kernel[type_of(lz)]
    var d32 = Int32(d)
    var h32 = Int32(hist)
    var e32 = Int32(emb)
    var hid32 = Int32(hid)
    var b32 = Int32(rows)
    var per: Int32 = 1 if model.per else 0
    var residual: Int32 = 1 if model.residual else 0
    enc.ctx.enqueue_copy(dst_buf=joint.ba, src_ptr=joint.a.unsafe_ptr())
    enc.ctx.enqueue_copy(dst_buf=joint.bu, src_ptr=joint.u.unsafe_ptr())
    comptime ownk = own_mask_kernel[type_of(lw)]
    comptime ownsk = own_state_kernel[type_of(lrw)]
    if owning:
        enc.ctx.enqueue_function[ownk](
            TileTensor(joint.bw, lw), d32, h32, e32, hid32, Int32(model.place),
            Int32(model.own),
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
        )
        if S > 0:
            enc.ctx.enqueue_function[ownsk](
                TileTensor(joint.brw, lrw), hid32, s32, Int32(model.own),
                grid_dim=ceildiv(model.own * S, GBLOCK), block_dim=GBLOCK,
            )
    enc.ctx.enqueue_function[rowsk](
        TileTensor(joint.ba, lb).as_imm(), TileTensor(joint.bat, lb),
        TileTensor(joint.bact, lb), h32, Int32(length), b32,
        grid_dim=ceildiv(rows, GBLOCK), block_dim=GBLOCK,
    )
    # (the states first, a frame of every run at a time)
    for t in range(length if S > 0 else 0):
        enc.ctx.enqueue_function[recstep](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.brw, lrw).as_imm(), TileTensor(joint.bcarry, lst).as_imm(),
            TileTensor(joint.bst, lst), TileTensor(joint.bgate, lgate),
            d32, s32, hid32, Int32(length), Int32(runs), Int32(t),
            grid_dim=ceildiv(runs * S, GBLOCK), block_dim=GBLOCK,
        )
    enc.ctx.enqueue_function[hidden](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bw, lw).as_imm(),
        TileTensor(joint.bat, lb).as_imm(), TileTensor(joint.bact, lb).as_imm(),
        TileTensor(joint.bbefore, lh), TileTensor(joint.bafter, lh),
        TileTensor(joint.brw, lrw).as_imm(), TileTensor(joint.bst, lst).as_imm(),
        d32, h32, e32, hid32, b32, s32,
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    enc.ctx.enqueue_function[out](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bw, lw).as_imm(),
        TileTensor(joint.bat, lb).as_imm(), TileTensor(joint.bact, lb).as_imm(),
        TileTensor(joint.bafter, lh).as_imm(),
        TileTensor(joint.bf, lo), TileTensor(joint.bdz, lo), TileTensor(joint.bloss, lo),
        d32, h32, e32, hid32, b32, per, residual, Float32(model.wall),
        grid_dim=ceildiv(rows * d, GBLOCK), block_dim=GBLOCK,
    )
    var foreseeing = model.fore > 0.0 and model.see > 0.0 and (
        not model.fore_late or (learn and rate == 0.0)
    )
    if foreseeing:
        comptime forek = joint_fore_kernel[type_of(lz)]
        comptime foredz = joint_fore_dz_kernel[type_of(lz)]
        enc.ctx.enqueue_function[forek](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bw, lw).as_imm(),
            TileTensor(joint.bf, lo).as_imm(), TileTensor(joint.bat, lb).as_imm(),
            TileTensor(joint.bact, lb).as_imm(),
            TileTensor(enc.bbytes, row_major(enc.nbytes)).as_imm(),
            TileTensor(enc.bseq, row_major(enc.room)).as_imm(),
            TileTensor(joint.bsw, lsw).as_imm(), TileTensor(joint.bfres, lsres),
            d32, h32, e32, hid32, b32, Int32(tiles), Int32(model.see_code()),
            Int32(enc.record_bytes), Int32(model.place), Float32(model.see_up), residual,
            grid_dim=ceildiv(rows * tiles, GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_function[foredz](
            TileTensor(joint.bsw, lsw).as_imm(), TileTensor(joint.bfres, lsres).as_imm(),
            TileTensor(joint.bdz, lo), TileTensor(joint.bdzs, lo),
            d32, b32, Int32(tiles), Float32(model.fore), Int32(model.place),
            grid_dim=ceildiv(rows * d, GBLOCK), block_dim=GBLOCK,
        )
    enc.ctx.enqueue_function[back](
        TileTensor(joint.bw, lw).as_imm(), TileTensor(joint.bact, lb).as_imm(),
        TileTensor(joint.bbefore, lh).as_imm(), TileTensor(joint.bdz, lo).as_imm(),
        TileTensor(joint.bdh, lh),
        d32, h32, e32, hid32, b32, per, residual,
        grid_dim=ceildiv(rows * hid, GBLOCK), block_dim=GBLOCK,
    )
    enc.ctx.enqueue_function[embed](
        TileTensor(joint.bw, lw).as_imm(), TileTensor(joint.bdh, lh).as_imm(),
        TileTensor(joint.bdx, le),
        d32, h32, e32, hid32, b32,
        grid_dim=ceildiv(rows * emb, GBLOCK), block_dim=GBLOCK,
    )
    enc.ctx.enqueue_function[grads](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bat, lb).as_imm(),
        TileTensor(joint.bact, lb).as_imm(), TileTensor(joint.bafter, lh).as_imm(),
        TileTensor(joint.bf, lo).as_imm(), TileTensor(joint.bdz, lo).as_imm(),
        TileTensor(joint.bdh, lh).as_imm(), TileTensor(joint.bdx, le).as_imm(),
        TileTensor(joint.bw, lw).as_imm(), TileTensor(joint.bg, lw),
        d32, h32, e32, hid32, b32, per, residual,
        grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
    )
    # (back through the states, the runs' last frame first; then their
    # weights' gradient)
    if S > 0:
        enc.ctx.enqueue_function[recds](
            TileTensor(joint.brw, lrw).as_imm(), TileTensor(joint.bdh, lh).as_imm(),
            TileTensor(joint.bds, lst),
            h32, Int32(length), hid32, s32, Int32(frames),
            grid_dim=ceildiv(frames * S, GBLOCK), block_dim=GBLOCK,
        )
        for back_t in range(length):
            var t = length - 1 - back_t
            enc.ctx.enqueue_function[recback](
                TileTensor(joint.ba, lb).as_imm(), TileTensor(joint.bcarry, lst).as_imm(),
                TileTensor(joint.bst, lst).as_imm(), TileTensor(joint.bgate, lgate).as_imm(),
                TileTensor(joint.bds, lst).as_imm(), TileTensor(joint.bdl, ldl),
                s32, Int32(length), Int32(runs), Int32(t),
                grid_dim=ceildiv(runs * S, GBLOCK), block_dim=GBLOCK,
            )
            if t > 0:
                enc.ctx.enqueue_function[reccarry](
                    TileTensor(joint.ba, lb).as_imm(), TileTensor(joint.brw, lrw).as_imm(),
                    TileTensor(joint.bgate, lgate).as_imm(),
                    TileTensor(joint.bdl, ldl).as_imm(), TileTensor(joint.bds, lst),
                    d32, s32, hid32, Int32(length), Int32(runs), Int32(t),
                    grid_dim=ceildiv(runs * S, GBLOCK), block_dim=GBLOCK,
                )
        enc.ctx.enqueue_function[recgrad](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.bat, lb).as_imm(), TileTensor(joint.bdh, lh).as_imm(),
            TileTensor(joint.bcarry, lst).as_imm(), TileTensor(joint.bst, lst).as_imm(),
            TileTensor(joint.bgate, lgate).as_imm(), TileTensor(joint.bdl, ldl).as_imm(),
            TileTensor(joint.brg, lrw),
            d32, s32, hid32, Int32(length), Int32(frames), b32,
            grid_dim=ceildiv(model.rsize, GBLOCK), block_dim=GBLOCK,
        )
    enc.ctx.enqueue_function[svk](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bu, lu).as_imm(),
        TileTensor(joint.bsv, lsv),
        d32, Int32(frames), Int32(model.dirs), Float32(model.lam), Float32(model.ceiling),
        grid_dim=ceildiv(model.dirs, GBLOCK), block_dim=GBLOCK,
    )
    enc.ctx.enqueue_function[slowk](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bw, lw).as_imm(),
        TileTensor(joint.ba, lb).as_imm(),
        TileTensor(joint.bslow, lsl), d32, Int32(frames), Int32(length),
        Int32(model.o_c),
        grid_dim=ceildiv(d + 1, GBLOCK), block_dim=GBLOCK,
    )
    if model.see > 0.0:
        comptime seek = joint_see_kernel[type_of(lz)]
        enc.ctx.enqueue_function[seek](
            TileTensor(enc.blat, lz).as_imm(),
            TileTensor(enc.bbytes, row_major(enc.nbytes)).as_imm(),
            TileTensor(enc.bseq, row_major(enc.room)).as_imm(),
            TileTensor(joint.bsw, lsw).as_imm(), TileTensor(joint.bsres, lsres),
            d32, Int32(frames), Int32(tiles), Int32(model.see_code()),
            Int32(enc.record_bytes), Int32(model.place), Float32(model.see_up),
            grid_dim=ceildiv(frames * tiles, GBLOCK), block_dim=GBLOCK,
        )
    enc.ctx.enqueue_function[gzk](
        TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bw, lw).as_imm(),
        TileTensor(joint.bdz, lo).as_imm(), TileTensor(joint.bdh, lh).as_imm(),
        TileTensor(joint.bu, lu).as_imm(), TileTensor(joint.bsv, lsv).as_imm(),
        TileTensor(joint.bslow, lsl).as_imm(), TileTensor(enc.bgz, lz),
        TileTensor(joint.ba, lb).as_imm(), TileTensor(joint.bew, lew).as_imm(),
        TileTensor(joint.brw, lrw).as_imm(), TileTensor(joint.bdl, ldl).as_imm(),
        d32, h32, e32, hid32, Int32(length), Int32(frames), Int32(model.dirs),
        Int32(model.slow), residual, Int32(1 if model.stop else (model.cut + 1 if model.cut > 0 else 0)), Float32(model.beta),
        Float32(model.apart), Float32(model.margin), Float32(model.eat), s32,
        Int32(model.place),
        grid_dim=ceildiv(frames * d, GBLOCK), block_dim=GBLOCK,
    )
    if model.eat > 0.0 and model.heads > 1:
        comptime toldgz = joint_told_gz_kernel[type_of(lz)]
        enc.ctx.enqueue_function[toldgz](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.bew, lew).as_imm(), TileTensor(enc.bgz, lz),
            d32, Int32(frames), Float32(model.eat), Int32(model.heads),
            grid_dim=ceildiv(frames * d, GBLOCK), block_dim=GBLOCK,
        )
    if foreseeing and not model.stop:
        comptime foregz = joint_fore_gz_kernel[type_of(lz)]
        enc.ctx.enqueue_function[foregz](
            TileTensor(joint.bdzs, lo).as_imm(), TileTensor(enc.bgz, lz),
            d32, h32, Int32(length), Int32(frames),
            grid_dim=ceildiv(frames * d, GBLOCK), block_dim=GBLOCK,
        )
    if model.see > 0.0:
        comptime seez = joint_see_gz_kernel[type_of(lz)]
        enc.ctx.enqueue_function[seez](
            TileTensor(joint.bsw, lsw).as_imm(), TileTensor(joint.bsres, lsres).as_imm(),
            TileTensor(enc.bgz, lz), d32, Int32(frames), Int32(tiles), Float32(model.see),
            Int32(model.place),
            grid_dim=ceildiv(frames * d, GBLOCK), block_dim=GBLOCK,
        )
        comptime seet = joint_see_told_kernel[type_of(lz)]
        comptime seeg = joint_see_grad_kernel[type_of(lz)]
        enc.ctx.enqueue_function[seet](
            TileTensor(enc.blat, lz).as_imm(),
            TileTensor(enc.bbytes, row_major(enc.nbytes)).as_imm(),
            TileTensor(enc.bseq, row_major(enc.room)).as_imm(),
            TileTensor(joint.bsw, lsw).as_imm(), TileTensor(joint.bseen, lseen),
            d32, Int32(frames), Int32(tiles), Int32(model.see_code()),
            Int32(enc.record_bytes), Int32(model.place), Float32(model.see_up),
            grid_dim=ceildiv(frames, GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_function[seeg](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.bsres, lsres).as_imm(),
            TileTensor(joint.bsg, lsw), d32, Int32(frames), Int32(tiles),
            Float32(model.see), Int32(model.place),
            grid_dim=ceildiv(tiles * (d + 1), GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_copy(dst_ptr=joint.seen.unsafe_ptr(), src_buf=joint.bseen)
    if model.eat > 0.0:
        comptime eatk = joint_eat_kernel[type_of(lz)]
        comptime eatg = joint_eat_grad_kernel[type_of(lz)]
        enc.ctx.enqueue_function[eatk](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.bew, lew).as_imm(), TileTensor(joint.beat, lea),
            d32, Int32(frames), Int32(model.heads),
            grid_dim=ceildiv(frames, GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_function[eatg](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.bew, lew).as_imm(), TileTensor(joint.beg, lew),
            d32, Int32(frames), Float32(model.eat), Int32(model.heads),
            grid_dim=ceildiv(model.heads * 4 * (d + 1), GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_copy(dst_ptr=joint.eaten.unsafe_ptr(), src_buf=joint.beat)
    # (learning at a rate of nought: the predictor alone, the encoder as
    # it is, its way back not gone)
    if not (learn and rate == 0.0):
        enc.backward(rate if learn else Float32(0.0))
    if S > 0 and model.carrying:
        enc.ctx.enqueue_function[reckeep](
            TileTensor(joint.bst, lst).as_imm(), TileTensor(joint.bcarry, lst),
            s32, Int32(length), Int32(runs),
            grid_dim=ceildiv(runs * S, GBLOCK), block_dim=GBLOCK,
        )
    if learn:
        model.steps += 1
        var c1 = Float32(1.0 - 0.9 ** model.steps)
        var c2 = Float32(1.0 - 0.999 ** model.steps)
        enc.ctx.enqueue_function[adam](
            TileTensor(joint.bg, lw).as_imm(), TileTensor(joint.bw, lw),
            TileTensor(joint.bm, lw), TileTensor(joint.bv, lw),
            Int32(size), Float32(model.rate), c1, c2,
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
        )
        if S > 0:
            enc.ctx.enqueue_function[adam](
                TileTensor(joint.brg, lrw).as_imm(), TileTensor(joint.brw, lrw),
                TileTensor(joint.brm, lrw), TileTensor(joint.brv, lrw),
                Int32(model.rsize), Float32(model.rate), c1, c2,
                grid_dim=ceildiv(model.rsize, GBLOCK), block_dim=GBLOCK,
            )
        if owning:
            enc.ctx.enqueue_function[ownk](
                TileTensor(joint.bw, lw), d32, h32, e32, hid32, Int32(model.place),
                Int32(model.own),
                grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
            )
            if S > 0:
                enc.ctx.enqueue_function[ownsk](
                    TileTensor(joint.brw, lrw), hid32, s32, Int32(model.own),
                    grid_dim=ceildiv(model.own * S, GBLOCK), block_dim=GBLOCK,
                )
        if model.eat > 0.0:
            enc.ctx.enqueue_function[adam](
                TileTensor(joint.beg, lew).as_imm(), TileTensor(joint.bew, lew),
                TileTensor(joint.bem, lew), TileTensor(joint.bev, lew),
                Int32(model.heads * 4 * (d + 1)), Float32(model.rate), c1, c2,
                grid_dim=ceildiv(model.heads * 4 * (d + 1), GBLOCK), block_dim=GBLOCK,
            )
        if model.see > 0.0:
            enc.ctx.enqueue_function[adam](
                TileTensor(joint.bsg, lsw).as_imm(), TileTensor(joint.bsw, lsw),
                TileTensor(joint.bsm, lsw), TileTensor(joint.bsv2, lsw),
                Int32(tiles * (d + 1)), Float32(model.rate), c1, c2,
                grid_dim=ceildiv(tiles * (d + 1), GBLOCK), block_dim=GBLOCK,
            )
    if model.apart > 0.0:
        comptime apartk = joint_apart_kernel[type_of(lz)]
        enc.ctx.enqueue_function[apartk](
            TileTensor(enc.blat, lz).as_imm(), TileTensor(joint.ba, lb).as_imm(),
            TileTensor(joint.bshort, lb), d32, Int32(length), Int32(frames),
            Float32(model.margin), Int32(model.place),
            grid_dim=ceildiv(frames, GBLOCK), block_dim=GBLOCK,
        )
        enc.ctx.enqueue_copy(dst_ptr=joint.short.unsafe_ptr(), src_buf=joint.bshort)
    enc.ctx.enqueue_copy(dst_ptr=joint.loss.unsafe_ptr(), src_buf=joint.bloss)
    enc.ctx.enqueue_copy(dst_ptr=joint.sv.unsafe_ptr(), src_buf=joint.bsv)
    enc.ctx.enqueue_copy(dst_ptr=joint.slow.unsafe_ptr(), src_buf=joint.bslow)
    enc.ctx.synchronize()
    var lp = 0.0
    for i in range(rows * d):
        lp += Float64(joint.loss[i])
    lp /= Float64(rows)
    var sv = 0.0
    for dir in range(model.dirs):
        sv += Float64(joint.sv[dir * 3 + 2])
    var spread = 0.0
    var moved = 0.0
    for j in range(d - model.slow, d):
        spread += Float64(joint.slow[j * 3 + 1])
        moved += Float64(joint.slow[j * 3 + 2])
    moved /= Float64((frames // length) * (length - 1))
    spread = spread / Float64(frames) + 1.0e-12
    var sl = moved / (2.0 * spread)
    model.parts[0] = lp
    model.parts[1] = sv
    model.parts[2] = sl
    model.parts[3] = Float64(joint.slow[3 * d])
    model.apart_loss = 0.0
    if model.apart > 0.0:
        for f in range(frames):
            model.apart_loss += Float64(joint.short[f])
        model.apart_loss /= Float64((frames // length) * (length - 1))
    model.eat_loss = 0.0
    model.eat_said = 0.0
    model.eat_none = 0.0
    if model.eat > 0.0:
        var ate = 0
        var K = model.heads
        for f in range(frames):
            if (Int(joint.a[f]) & 16) != 0:
                ate += 1
                model.eat_said += Float64(joint.eaten[2 * f * K + 1])
            else:
                model.eat_none += Float64(joint.eaten[2 * f * K + 1])
        model.eat_said /= Float64(max(ate, 1))
        model.eat_none /= Float64(max(frames - ate, 1))
        # (the term is the heads' sum)
        for k in range(K):
            var loss = 0.0
            var hi = 0.0
            var lo = 0.0
            var his = 0
            for f in range(frames):
                loss += Float64(joint.eaten[2 * (f * K + k)])
                if told_of(Int(joint.a[f]), k) >= 0.5:
                    his += 1
                    hi += Float64(joint.eaten[2 * (f * K + k) + 1])
                else:
                    lo += Float64(joint.eaten[2 * (f * K + k) + 1])
            model.told_loss[k] = loss / Float64(frames)
            model.told_hi[k] = hi / Float64(max(his, 1))
            model.told_lo[k] = lo / Float64(max(frames - his, 1))
            model.eat_loss += model.told_loss[k]
    model.see_loss = 0.0
    model.see_on = 0.0
    model.see_none = 0.0
    model.see_share = 0.0
    if model.see > 0.0:
        var count = 0.0
        for f in range(frames):
            model.see_loss += Float64(joint.seen[4 * f])
            model.see_on += Float64(joint.seen[4 * f + 1])
            count += Float64(joint.seen[4 * f + 2])
            model.see_none += Float64(joint.seen[4 * f + 3])
        var all = Float64(frames * tiles)
        model.see_loss /= all
        model.see_on /= max(count, 1.0)
        model.see_none /= max(all - count, 1.0)
        model.see_share = count / all
    return (lp + model.lam * sv + model.beta * sl + model.apart * model.apart_loss
            + model.eat * model.eat_loss + model.see * model.see_loss)


def joint_at(enc: MutPointer[GpuEncoder, MutUntrackedOrigin]) -> MutPointer[GpuJoint, MutUntrackedOrigin]:
    return MutPointer[GpuJoint, MutUntrackedOrigin](unsafe_from_address=enc[].joint)


# The model's weights there, for encoder_gpu_step.
@export("ent_predictor_encoder_gpu_join")
def encoder_gpu_join(handle: Int64, model_handle: Int64) abi("C") -> Int32:
    var enc = encoder_at(handle)
    var model = model_at(model_handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or model[].d != enc[].classes:
            return 0
        try:
            var memory = alloc(Layout[GpuJoint](count=1))
            var joint = memory^.unsafe_leak()
            joint.unsafe_write(GpuJoint(enc[].ctx, model[], enc[].room, model[].see_rows(enc[].inputs)))
            enc[].joint = Int(joint)
            return 1
        except e:
            print("encoder on the GPU: no predictor there:", String(e))
            return 0


# learn 1: a batch learned from, the encoder's rate `rate`; 0: its loss
# only, and the gradients kept for encoder_gpu_read (1 the encoder's, 3
# the predictor's). The loss (its parts by predictor_part), -1 if not done.
@export("ent_predictor_encoder_gpu_step")
def encoder_gpu_step(
    handle: Int64, model_handle: Int64, length: Int32, draw: Int64, rate: Float32,
    learn: Int32,
    nseq: Int32, seq: ImmPointer[Int32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var enc = encoder_at(handle)
    var model = model_at(model_handle)
    var frames = Int(nseq)
    comptime if not has_accelerator():
        return -1.0
    else:
        if (handle == 0 or enc[].joint == 0 or frames < 1 or frames > enc[].room
                or na != nseq or Int(length) <= model[].hist or frames % Int(length) != 0):
            print("encoder on the GPU: a batch of", frames, "frames in runs of", length, "does not fit")
            return -1.0
        var joint = joint_at(enc)
        for f in range(frames):
            enc[].seq[f] = seq[unsafe_offset=f]
            joint[].a[f] = a[unsafe_offset=f]
        try:
            return joint_step(
                enc[], joint[], model[], frames, Int(length), UInt64(draw), rate,
                learn != 0,
            )
        except e:
            print("encoder on the GPU:", String(e))
            return -1.0


# encoder_gpu_step without learning against Model.evaluate on the latents
# given (the same frames' encoded here): the most the predictor's
# weights' gradient is apart, relative to its largest, and (parts 1) the
# same of dL/dz, (parts 0) of the loss. -1 if not done.
@export("ent_predictor_encoder_gpu_check")
def encoder_gpu_check(
    handle: Int64, model_handle: Int64, length: Int32, draw: Int64,
    nseq: Int32, seq: ImmPointer[Int32, _], na: Int32, a: ImmPointer[Int32, _],
    nz: Int32, z: ImmPointer[Float32, _],
) abi("C") -> Float64:
    var enc = encoder_at(handle)
    var model = model_at(model_handle)
    var frames = Int(nseq)
    comptime if not has_accelerator():
        return -1.0
    else:
        if (handle == 0 or enc[].joint == 0 or frames < 1 or frames > enc[].room
                or na != nseq or Int(nz) != frames * model[].d):
            return -1.0
        var joint = joint_at(enc)
        for f in range(frames):
            enc[].seq[f] = seq[unsafe_offset=f]
            joint[].a[f] = a[unsafe_offset=f]
        var there: Float64
        var S = model[].st
        var runs = frames // Int(length)
        try:
            # (the states the runs begin from there, for the model here)
            if S > 0:
                enc[].ctx.enqueue_copy(dst_ptr=joint[].hc.unsafe_ptr(), src_buf=joint[].bcarry)
                enc[].ctx.synchronize()
                model[].carry = List[Float64](length=runs * S, fill=0.0)
                for i in range(runs * S):
                    model[].carry[i] = Float64(joint[].hc[i])
            there = joint_step(
                enc[], joint[], model[], frames, Int(length), UInt64(draw), 0.0, False
            )
            if S > 0:
                enc[].ctx.enqueue_copy(dst_ptr=joint[].rwf.unsafe_ptr(), src_buf=joint[].brg)
            enc[].ctx.enqueue_copy(dst_ptr=joint[].wf.unsafe_ptr(), src_buf=joint[].bg)
            enc[].ctx.enqueue_copy(dst_ptr=enc[].gz.unsafe_ptr(), src_buf=enc[].bgz)
            enc[].ctx.enqueue_copy(dst_ptr=joint[].ew.unsafe_ptr(), src_buf=joint[].bew)
            enc[].ctx.enqueue_copy(dst_ptr=joint[].eaten.unsafe_ptr(), src_buf=joint[].beg)
            enc[].ctx.synchronize()
        except e:
            print("encoder on the GPU:", String(e))
            return -1.0
        var gz = List[Float64](length=Int(nz), fill=0.0)
        var zs = latents(nz, z)
        var acts = actions(na, a)
        # (the see term of the guesses is in the model's loss here: the
        # head's rows and the frames' tiles for it)
        model[].fore_y = List[Float64]()
        if model[].fore > 0.0 and model[].see > 0.0:
            var d = model[].d
            var tiles = joint[].tiles
            var bytes = List[UInt8](length=enc[].nbytes, fill=0)
            try:
                enc[].ctx.enqueue_copy(dst_ptr=bytes.unsafe_ptr(), src_buf=enc[].bbytes)
                enc[].ctx.enqueue_copy(dst_ptr=joint[].sw.unsafe_ptr(), src_buf=joint[].bsw)
                enc[].ctx.synchronize()
            except e:
                print("encoder on the GPU:", String(e))
                return -1.0
            model[].sw = List[Float64](length=tiles * (d + 1), fill=0.0)
            for i in range(tiles * (d + 1)):
                model[].sw[i] = Float64(joint[].sw[i])
            model[].fore_y = List[Float64](length=frames * tiles, fill=0.0)
            for f in range(frames):
                var record = Int(enc[].seq[f])
                for t in range(tiles):
                    var c = see_bit(t, model[].see_code())
                    var byte = Int(bytes[32 + record * enc[].record_bytes + 12 + (c >> 3)])
                    model[].fore_y[f * tiles + t] = Float64((byte >> (c & 7)) & 1)
        var here = model[].evaluate(Int(length), UInt64(draw), zs, acts, True, gz)
        model[].fore_y = List[Float64]()
        # The apart term is not in the model's loss here: its own, and
        # that against differences of it (parts[2]; the pairs short of
        # the margin in parts[3]).
        model[].parts[2] = 0.0
        model[].parts[3] = 0.0
        if model[].apart > 0.0:
            var d = model[].d
            var short = 0
            var none = List[Float64]()
            var own = List[Float64](length=Int(nz), fill=0.0)
            var term = apart_here(d, Int(length), model[].place, model[].margin, 1.0, zs, acts, own, short)
            here += model[].apart * term
            var most = 0.0
            var off = 0.0
            for i in range(Int(nz)):
                gz[i] += model[].apart * own[i]
                most = max(most, abs(own[i]))
            var count = 0
            for i in range(0, Int(nz), 3):
                var kept = zs[i]
                zs[i] = kept + 1.0e-6
                var up = apart_here(d, Int(length), model[].place, model[].margin, 1.0, zs, acts, none, count)
                zs[i] = kept - 1.0e-6
                var down = apart_here(d, Int(length), model[].place, model[].margin, 1.0, zs, acts, none, count)
                zs[i] = kept
                off = max(off, abs((up - down) / 2.0e-6 - own[i]))
            model[].parts[2] = off / max(most, 1.0e-30)
            model[].parts[3] = Float64(short)
        # The eat term the same way: its own form here, its weights'
        # gradient against the GPU's (eat_off), its dL/dz against
        # differences of it (eat_diff).
        model[].eat_off = 0.0
        model[].eat_diff = 0.0
        model[].eat_frames = 0
        if model[].eat > 0.0:
            var d = model[].d
            var rows = model[].heads * 4 * (d + 1)
            var ew = List[Float64](length=rows, fill=0.0)
            for i in range(rows):
                ew[i] = Float64(joint[].ew[i])
            var none = List[Float64]()
            var nor = List[Float64]()
            var own = List[Float64](length=Int(nz), fill=0.0)
            var gw = List[Float64](length=rows, fill=0.0)
            var ate = 0
            var term = eat_here(d, 1.0, ew, zs, acts, own, gw, ate)
            here += model[].eat * term
            var most = 0.0
            for i in range(Int(nz)):
                gz[i] += model[].eat * own[i]
                most = max(most, abs(own[i]))
            var most_w = 0.0
            var off_w = 0.0
            for i in range(rows):
                most_w = max(most_w, abs(model[].eat * gw[i]))
                off_w = max(off_w, abs(model[].eat * gw[i] - Float64(joint[].eaten[i])))
            var off = 0.0
            var count = 0
            for i in range(0, Int(nz), 3):
                var kept = zs[i]
                zs[i] = kept + 1.0e-6
                var up = eat_here(d, 1.0, ew, zs, acts, none, nor, count)
                zs[i] = kept - 1.0e-6
                var down = eat_here(d, 1.0, ew, zs, acts, none, nor, count)
                zs[i] = kept
                off = max(off, abs((up - down) / 2.0e-6 - own[i]))
            model[].eat_off = off_w / max(most_w, 1.0e-30)
            model[].eat_diff = off / max(most, 1.0e-30)
            model[].eat_frames = ate
        # And the see term: what is on the tiles from the records as
        # they are there, brought back.
        model[].see_off = 0.0
        model[].see_diff = 0.0
        if model[].see > 0.0:
            var d = model[].d
            var tiles = joint[].tiles
            var rows = tiles * (d + 1)
            var bytes = List[UInt8](length=enc[].nbytes, fill=0)
            var sgf = List[Float32](length=rows, fill=0.0)
            try:
                enc[].ctx.enqueue_copy(dst_ptr=bytes.unsafe_ptr(), src_buf=enc[].bbytes)
                enc[].ctx.enqueue_copy(dst_ptr=joint[].sw.unsafe_ptr(), src_buf=joint[].bsw)
                enc[].ctx.enqueue_copy(dst_ptr=sgf.unsafe_ptr(), src_buf=joint[].bsg)
                enc[].ctx.synchronize()
            except e:
                print("encoder on the GPU:", String(e))
                return -1.0
            var sw = List[Float64](length=rows, fill=0.0)
            for i in range(rows):
                sw[i] = Float64(joint[].sw[i])
            var ys = List[Float64](length=frames * tiles, fill=0.0)
            for f in range(frames):
                var record = Int(enc[].seq[f])
                for t in range(tiles):
                    var c = see_bit(t, model[].see_code())
                    var byte = Int(bytes[32 + record * enc[].record_bytes + 12 + (c >> 3)])
                    ys[f * tiles + t] = Float64((byte >> (c & 7)) & 1)
            var none = List[Float64]()
            var nor = List[Float64]()
            var own = List[Float64](length=Int(nz), fill=0.0)
            var gw = List[Float64](length=rows, fill=0.0)
            var term = see_here(d, tiles, model[].place, model[].see_up, 1.0, sw, zs, ys, own, gw)
            here += model[].see * term
            var most = 0.0
            for i in range(Int(nz)):
                gz[i] += model[].see * own[i]
                most = max(most, abs(own[i]))
            var most_w = 0.0
            var off_w = 0.0
            for i in range(rows):
                most_w = max(most_w, abs(model[].see * gw[i]))
                off_w = max(off_w, abs(model[].see * gw[i] - Float64(sgf[i])))
            var off = 0.0
            for i in range(0, Int(nz), 3):
                var kept = zs[i]
                zs[i] = kept + 1.0e-6
                var up = see_here(d, tiles, model[].place, model[].see_up, 1.0, sw, zs, ys, none, nor)
                zs[i] = kept - 1.0e-6
                var down = see_here(d, tiles, model[].place, model[].see_up, 1.0, sw, zs, ys, none, nor)
                zs[i] = kept
                off = max(off, abs((up - down) / 2.0e-6 - own[i]))
            model[].see_off = off_w / max(most_w, 1.0e-30)
            model[].see_diff = off / max(most, 1.0e-30)
        var largest = 0.0
        var apart = 0.0
        for i in range(model[].size):
            largest = max(largest, abs(model[].grad[i]))
            apart = max(apart, abs(model[].grad[i] - Float64(joint[].wf[i])))
        # The state's weights' gradient, in rec_off.
        var largest_r = 0.0
        var apart_r = 0.0
        for i in range(model[].rsize):
            largest_r = max(largest_r, abs(model[].rgrad[i]))
            apart_r = max(apart_r, abs(model[].rgrad[i] - Float64(joint[].rwf[i])))
        model[].rec_off = apart_r / max(largest_r, 1.0e-30)
        model[].carry = List[Float64]()
        var largest_z = 0.0
        var apart_z = 0.0
        for i in range(Int(nz)):
            largest_z = max(largest_z, abs(gz[i]))
            apart_z = max(apart_z, abs(gz[i] - Float64(enc[].gz[i])))
        model[].parts[0] = abs(there - here) / abs(here)
        model[].parts[1] = apart_z / largest_z
        return apart / largest


# The predictor's weights and Adam's moments back into the model.
@export("ent_predictor_encoder_gpu_home")
def encoder_gpu_home(handle: Int64, model_handle: Int64) abi("C") -> Int32:
    var enc = encoder_at(handle)
    comptime if not has_accelerator():
        return 0
    else:
        if handle == 0 or enc[].joint == 0:
            return 0
        try:
            joint_at(enc)[].home(enc[].ctx, model_at(model_handle)[])
            return 1
        except e:
            print("encoder on the GPU:", String(e))
            return 0


def model_at(handle: Int64) -> MutPointer[Model, MutUntrackedOrigin]:
    return MutPointer[Model, MutUntrackedOrigin](unsafe_from_address=Int(handle))


def latents(count: Int32, z: ImmPointer[Float32, _]) -> List[Float64]:
    var out = List[Float64](length=Int(count), fill=0.0)
    for i in range(Int(count)):
        out[i] = Float64(z[unsafe_offset=i])
    return out^


def actions(count: Int32, a: ImmPointer[Int32, _]) -> List[Int]:
    var out = List[Int](length=Int(count), fill=0)
    for i in range(Int(count)):
        out[i] = Int(a[unsafe_offset=i])
    return out^


# Whether the batch is as the model needs: a latent a frame, whole runs
# long enough for the history and a guess.
def fits(model: MutPointer[Model, MutUntrackedOrigin], length: Int32,
         nz: Int32, na: Int32) -> Bool:
    var l = Int(length)
    var n = Int(na)
    if l <= model[].hist or n == 0 or n % l != 0 or Int(nz) != n * model[].d:
        print("predictor: a batch of", nz, "latents and", na,
              "actions in runs of", length, "does not fit the model (dim",
              model[].d, "history", model[].hist, ")")
        return False
    return True


@export("ent_predictor_predictor_open")
def predictor_open(
    dim: Int32, hidden: Int32, history: Int32, slow: Int32, embed: Int32, seed: Int64
) abi("C") -> Int64:
    var memory = alloc(Layout[Model](count=1))
    var model = memory^.unsafe_leak()
    model.unsafe_write(
        Model(Int(dim), Int(hidden), Int(history), Int(slow), Int(embed), UInt64(seed))
    )
    return Int64(Int(model))


@export("ent_predictor_predictor_set")
def predictor_set(
    handle: Int64, lam: Float32, beta: Float32, rate: Float32, directions: Int32
) abi("C"):
    var model = model_at(handle)
    model[].lam = Float64(lam)
    model[].beta = Float64(beta)
    model[].rate = Float64(rate)
    model[].dirs = Int(directions)


@export("ent_predictor_predictor_mode")
def predictor_mode(handle: Int64, residual: Int32, stop: Int32) abi("C"):
    var model = model_at(handle)
    model[].residual = residual != 0
    model[].stop = stop == 1
    model[].cut = Int(stop) - 1 if stop >= 2 else 0
    if model[].cut > 0:
        print("predictor: a measure, the prediction's error does not reach the encoder back through the predictor's weights" + (", nor by the residual" if model[].cut > 1 else ""))


@export("ent_predictor_predictor_plan")
def predictor_plan(
    handle: Int64, horizon: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C") -> Int32:
    var model = model_at(handle)
    var d = model[].d
    var span = model[].hist * d
    if Int(nz) < span + d or horizon < 1:
        print("predictor: a plan needs", model[].hist, "latents and a goal's")
        return -1
    var window = List[Float64](length=span, fill=0.0)
    var goal = List[Float64](length=d, fill=0.0)
    for i in range(span):
        window[i] = Float64(z[unsafe_offset=i])
    for k in range(d):
        goal[k] = Float64(z[unsafe_offset=span + k])
    if not model[].pending:
        model[].talk_said(window, span - d)
    if model[].spike > 0 and model[].sp_carry and not model[].pending:
        # The spiking predictor's carried state a step on: by the frame
        # before this one and the way he took from it, as it went in the
        # pairs it learned from. At rest where a life begins.
        var P = 2 * model[].spike
        if model[].sp_fresh or model[].last_way < 0 or model[].hist < 2:
            for j in range(P):
                model[].sp_live[j] = 0.0
            model[].sp_fresh = False
        else:
            for j in range(P):
                model[].sp_from[j] = model[].sp_live[j]
            var gone = List[Float64](length=d, fill=0.0)
            model[].spike_guess(window, span - 2 * d, model[].last_way, gone)
            for j in range(P):
                model[].sp_live[j] = model[].sp_to[j]
        for j in range(P):
            model[].sp_from[j] = model[].sp_live[j]
    # A first step guessed to leave him where he is (a wall, the model
    # says) is not planned first, unless all four are so.
    # (called again after -7, the steps ahead weighed by the program:
    # on from where ghosts_step stopped, nothing before it done twice)
    var resume = model[].pending
    var asked = model[].barred
    var tried = asked
    if not resume and model[].lives > 0 and model[].heads >= 6:
        # With the sixth head (the way is blocked): a first step it says
        # is into a wall is not planned, unless all four are so.
        var walls = asked
        for act in range(ACTIONS):
            if model[].said(window, span - d, 5, act) > 0.5:
                walls |= 1 << act
        if model[].mapped and model[].lives == 1:
            # What the map knows of this place's ways goes before what
            # the head says of them: a way that led somewhere is open, one
            # that left him standing is a wall.
            var known = model[].spot_of(window, span - d, False)
            if known >= 0:
                for act in range(ACTIONS):
                    var to = model[].ways[4 * known + act]
                    if to >= 0:
                        model[].opens += 1
                        if ((walls >> act) & 1) != 0 and ((tried >> act) & 1) == 0:
                            model[].unwalled += 1
                            walls &= ~(1 << act)
                    elif to == -2:
                        walls |= 1 << act
        if walls != 15:
            asked = walls
            model[].barred = walls
    var unshy = asked
    if resume:
        asked = model[].s_asked
        unshy = model[].s_unshy
        tried = model[].s_tried
    if not resume and model[].lives > 0 and model[].shy > 0.0 and model[].heads >= 5:
        # A first step the caught head of the frame he sees says is
        # above `shy` is not planned: the frame is seen, the guesses
        # after it are not. The least of the ways left stays.
        var least = 2.0
        for act in range(ACTIONS):
            if ((asked >> act) & 1) == 0:
                least = min(least, model[].said(window, span - d, 1, act))
        for act in range(ACTIONS):
            if ((asked >> act) & 1) == 0:
                var c = model[].said(window, span - d, 1, act)
                if c > model[].shy and c > least:
                    asked |= 1 << act
                    model[].shied += 1
        model[].barred = asked
    if model[].lives == 2:
        var best = -1
        var most = 0.0
        for act in range(ACTIONS):
            if ((asked >> act) & 1) != 0:
                continue
            var q = model[].worth(window, span - d, act)
            if best < 0 or q > most:
                best = act
                most = q
        return Int32(max(best, 0))
    # With a ghost about (the caught-ahead head of the frame, the most of
    # the four ways, above `calm`) the places he has been at cost a plan
    # nothing: the way back is the way from it.
    var avoid = model[].avoid
    if resume:
        avoid = model[].s_avoid
    if not resume and model[].lives > 0 and model[].bore > 0 and model[].idle < model[].bore:
        # (eating, he is not kept from where he has been)
        model[].avoid = 0.0
    if not resume and model[].lives > 0 and model[].calm > 0.0 and model[].heads >= 5:
        var most = 0.0
        for act in range(ACTIONS):
            most = max(most, model[].said(window, span - d, 3, act))
        model[].plans += 1
        if most > model[].calm:
            model[].fled += 1
            model[].avoid = 0.0
    # The second layer, a map: the places he has seen (the walk he
    # learned from, and his own steps) and where each way led from them.
    # He is at the place his latent is nearest; the way he took last led
    # here; and after `bore` steps without a pellet he takes the first
    # step of the shortest way the map knows to a place he has not been
    # at in this life, unless that step is one left out above.
    if model[].lives == 1 and model[].mapped:
        var here = -1
        if resume:
            here = model[].last_spot
        if not resume and model[].sure and model[].last_spot >= 0 and model[].last_way >= 0:
            # (no place near the latent: he is where the way led before)
            var led = model[].ways[4 * model[].last_spot + model[].last_way]
            # (nor is a place near it that is another: the latent of a tile
            # is not always the same, and a second place of a tile has
            # few ways and none of the ghosts)
            if led >= 0 and model[].spot_of(window, span - d, False) != led:
                here = led
                model[].relocated += 1
        if not resume and here < 0:
            here = model[].spot_of(window, span - d, True)
        if not resume and model[].last_spot >= 0 and model[].last_way >= 0:
            # (a way that left him where he was is a wall: -2)
            model[].ways[4 * model[].last_spot + model[].last_way] = (
                here if here != model[].last_spot else -2)
            # (and the way back, not known, is to where he came from)
            if model[].sure and here != model[].last_spot and model[].ways[4 * here + (model[].last_way + 2) % 4] == -1:
                model[].ways[4 * here + (model[].last_way + 2) % 4] = model[].last_spot
        if not resume:
            model[].met[here] = True
            model[].last_spot = here
            model[].head_way = model[].last_way
            model[].last_way = -1
        if not resume and model[].haunted and model[].sure:
            # (a way known one way is open the other way too: the walk
            # he learned from took many one way alone, and a ghost may
            # come the other)
            for i in range(len(model[].met)):
                for act in range(4):
                    var to = model[].ways[4 * i + act]
                    if to >= 0 and to != i and model[].ways[4 * to + (act + 2) % 4] == -1:
                        model[].ways[4 * to + (act + 2) % 4] = i
                        model[].mended += 1
        if model[].haunted:
            if resume:
                model[].pending = False
                var said = model[].ext_live.copy()
                model[].ghosts_tail(here, said, True)
            else:
                model[].ghosts_step(window, span - d, here)
                if model[].pending:
                    model[].s_asked = asked
                    model[].s_unshy = unshy
                    model[].s_tried = tried
                    model[].s_avoid = avoid
                    return Int32(-7)
            # (where the ways were weighed by the ghosts on the map, that
            # goes before what the caught head says of the frame)
            if model[].most1 >= 0.0 and (unshy | model[].ghost_bar) != 15:
                var shied = asked
                asked = unshy | model[].ghost_bar
                if (asked | shied) != 15:
                    asked |= shied
                model[].barred = asked
            if model[].must >= 0:
                model[].last_way = model[].must
                model[].avoid = avoid
                return Int32(model[].must)
        if model[].heads >= 6:
            # (a way not known that the blocked head says is a wall is
            # taken for one in this life: the head errs now and then, and
            # the map is kept)
            for act in range(ACTIONS):
                if (model[].ways[4 * here + act] == -1
                        and model[].said(window, span - d, 5, act) > 0.5):
                    model[].shut[4 * here + act] = True
        if model[].bore > 0 and model[].idle >= model[].bore:
            var first = model[].route(here)
            model[].route_said(here, first)
            if first >= 0 and ((asked >> first) & 1) == 0:
                model[].routed += 1
                model[].last_way = first
                model[].barred = asked
                model[].avoid = avoid
                return Int32(first)
            model[].lost += 1
            if first >= 0:
                model[].vetoed += 1
                if ((tried >> first) & 1) != 0:
                    model[].vetoed_tried += 1
    model[].lean_to(window)
    for j in range(model[].st):
        model[].sg[j] = model[].live[j]
    if model[].still2 > 0.0:
        var next = List[Float64](length=d, fill=0.0)
        var bars = asked
        for act in range(ACTIONS):
            model[].guess(window, 0, act, next)
            var far = 0.0
            for k in range(d):
                var x = next[k] - window[span - d + k]
                far += x * x
            if far < model[].still2:
                bars |= 1 << act
        if bars != 15:
            for act in range(ACTIONS):
                if ((bars >> act) & 1) != 0 and ((asked >> act) & 1) == 0:
                    model[].stills += 1
            model[].barred = bars
    comptime if has_accelerator():
        if model[].gpu != 0 and model[].spike == 0 and len(model[].seen) <= PLACES * d:
            var search = MutPointer[GpuPlan, MutUntrackedOrigin](
                unsafe_from_address=model[].gpu
            )
            if search[].horizon == Int(horizon):
                try:
                    var way = search[].plan(model[], window, goal)
                    model[].barred = asked
                    model[].avoid = avoid
                    model[].last_way = way
                    return Int32(way)
                except e:
                    print("predictor: no plan on the GPU:", String(e))
                    model[].gpu = 0
    var way = model[].plan(window, goal, Int(horizon))
    model[].barred = asked
    model[].avoid = avoid
    model[].last_way = way
    return Int32(way)


# 1: predictor_plan searches on the GPU from now, in f32, for plans of
# `horizon` steps (the weights and the head as they are now go there: to
# be called again when they change); 0: on the CPU again. Whether it
# does: 0 where there is no GPU.
@export("ent_predictor_predictor_plan_gpu")
def predictor_plan_gpu(handle: Int64, on: Int32, horizon: Int32) abi("C") -> Int32:
    var model = model_at(handle)
    model[].gpu = 0
    if on == 0 or horizon < 1 or horizon > 8:
        return 0
    # (two measures, by files beside the run: rest.on, the guesses read
    # no carried state; cpu.on, the search is the processor's. The first
    # is the processor's search too: the GPU's has the state in it.)
    model[].rested = Path("rest.on").exists()
    if model[].rested:
        print("predictor: a measure, the guesses read no carried state; the search on the processor")
        return 0
    if Path("cpu.on").exists():
        print("predictor: a measure, the search on the processor")
        return 0
    comptime if not has_accelerator():
        return 0
    else:
        try:
            var memory = alloc(Layout[GpuPlan](count=1))
            var search = memory^.unsafe_leak()
            search.unsafe_write(GpuPlan(model[], Int(horizon)))
            model[].gpu = Int(search)
            return 1
        except e:
            print("predictor: no search on the GPU:", String(e))
            return 0


# A spiking predictor taken in the perceptron's place, from the numbers
# of spike.bin after its 12 bytes (examples/jepa/spike_data.ent's keep):
# the guesses are its from now, and the planner's search is on the
# processor. 1, or 0 where the numbers are not so many or the latent's
# dimensions not 64.
@export("ent_predictor_predictor_spike")
def predictor_spike(
    handle: Int64, hidden: Int32, steps: Int32, n: Int32, w: ImmPointer[Float32, _]
) abi("C") -> Int32:
    var model = model_at(handle)
    var h = Int(hidden)
    var d = model[].d
    # (steps below nought: the state is carried, so many steps a guess)
    var carried = steps < 0
    var outs = 64
    if h >= 1 and Int(n) == 129 + h * 68 + h * h + 256 * h + 256:
        outs = 256
    if d != 64 or h < 1 or Int(n) != 129 + h * 68 + h * h + outs * h + outs:
        print("predictor: not a spiking predictor's numbers for this model")
        return 0
    model[].sp_outs = outs
    model[].sp_mean = List[Float64](length=d, fill=0.0)
    model[].sp_dev = List[Float64](length=d, fill=1.0)
    for k in range(d):
        model[].sp_mean[k] = Float64(w[unsafe_offset=k])
        model[].sp_dev[k] = Float64(w[unsafe_offset=64 + k])
    model[].sp_scale = Float64(w[unsafe_offset=128])
    var at = 129
    model[].sp_in = List[Float64](length=h * 68, fill=0.0)
    for i in range(h * 68):
        model[].sp_in[i] = Float64(w[unsafe_offset=at + i])
    at += h * 68
    # (in the file a row is what comes into a neuron; here a column is
    # what goes out of one)
    model[].sp_rec = List[Float64](length=h * h, fill=0.0)
    for u in range(h):
        for p in range(h):
            model[].sp_rec[p * h + u] = Float64(w[unsafe_offset=at + u * h + p])
    at += h * h
    model[].sp_out = List[Float64](length=h * outs, fill=0.0)
    for k in range(outs):
        for p in range(h):
            model[].sp_out[p * outs + k] = Float64(w[unsafe_offset=at + k * h + p])
    at += outs * h
    model[].sp_bias = List[Float64](length=outs, fill=0.0)
    for k in range(outs):
        model[].sp_bias[k] = Float64(w[unsafe_offset=at + k])
    model[].sp_drive = List[Float64](length=h, fill=0.0)
    model[].sp_v = List[Float64](length=h, fill=0.0)
    model[].sp_y = List[Float64](length=d, fill=0.0)
    model[].sp_now = List[Int](length=h, fill=0)
    model[].sp_next = List[Int](length=h, fill=0)
    model[].sp_steps = -Int(steps) if carried else Int(steps)
    model[].spike = h
    model[].sp_carry = carried
    model[].sp_fresh = True
    model[].sp_live = List[Float64](length=2 * h if carried else 0, fill=0.0)
    model[].sp_from = List[Float64](length=2 * h if carried else 0, fill=0.0)
    model[].sp_to = List[Float64](length=2 * h if carried else 0, fill=0.0)
    model[].sp_tmp = List[Float64](length=d, fill=0.0)
    model[].mix = 0
    # (what check/spike.py says of the same file: the answers' sizes
    # from the mean latent, action 0)
    var window = List[Float64](length=model[].hist * d, fill=0.0)
    for j in range(model[].hist):
        for k in range(d):
            window[j * d + k] = model[].sp_mean[k]
    var next = List[Float64](length=d, fill=0.0)
    model[].guess(window, 0, 0, next)
    var total = 0.0
    for k in range(d):
        total += abs(next[k] - model[].sp_mean[k]) / abs(model[].sp_scale)
    print("predictor: a spiking predictor of", h, "neurons,", outs, "readouts,", model[].sp_steps, "steps,",
          "a carried state;" if carried else "from rest each guess;", "from the mean latent, action 0, the answers' sizes sum to", total)
    model[].sp_fired = 0
    model[].sp_could = 0
    if Path("mix_place.on").exists():
        model[].mix = 1
        print("predictor: a measure, a guess's first", model[].place, "dimensions are his own predictor's, the others the spiking one's")
    elif Path("mix_rest.on").exists():
        model[].mix = 2
        print("predictor: a measure, a guess's first", model[].place, "dimensions are the spiking predictor's, the others his own's")
    return 1


@export("ent_predictor_predictor_guess")
def predictor_guess(
    handle: Int64, action: Int32, nz: Int32, z: ImmPointer[Float32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    var span = model[].hist * d
    if Int(nz) < span or Int(capacity) < d:
        print("predictor: a guess needs", model[].hist, "latents and room for one")
        nout[] = 0
        return
    var window = List[Float64](length=span, fill=0.0)
    for i in range(span):
        window[i] = Float64(z[unsafe_offset=i])
    var next = List[Float64](length=d, fill=0.0)
    for j in range(model[].st):
        model[].sg[j] = model[].live[j]
    for j in range(len(model[].sp_live)):
        model[].sp_from[j] = model[].sp_live[j]
    model[].guess(window, 0, Int(action), next)
    for k in range(d):
        out_[unsafe_offset=k] = Float32(next[k])
    nout[] = Int32(d)


# The carried state (Model.state_up): `units` units, 0 none; carrying 1:
# a batch's runs begin from the states the last batch's ended with (the
# batches then to be drawn so: encoder.ent's Streams), 0: from rest. To
# be called before the model is joined to the encoder on the GPU.
@export("ent_predictor_predictor_state")
def predictor_state(handle: Int64, units: Int32, carrying: Int32) abi("C"):
    model_at(handle)[].state_up(max(Int(units), 0), carrying != 0)


# The planner's state a step on by the latent in row `row` (the frame he
# now sees); row < 0: at rest again (a goal's start).
@export("ent_predictor_predictor_observe")
def predictor_observe(
    handle: Int64, row: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    var S = model[].st
    if row < 0:
        model[].sp_fresh = True
    if S == 0:
        return
    if row < 0:
        for j in range(S):
            model[].live[j] = 0.0
        return
    if (Int(row) + 1) * d > Int(nz):
        return
    var one = List[Float64](length=d, fill=0.0)
    for k in range(d):
        one[k] = Float64(z[unsafe_offset=Int(row) * d + k])
    var after = List[Float64](length=S, fill=0.0)
    var none = List[Float64]()
    for j in range(S):
        model[].hp[j] = model[].live[j]
    model[].gru_step(one, 0, after, 0, none, -1)
    for j in range(S):
        model[].live[j] = after[j]


# The states along one continuous sequence (Model.roll), a frame's after
# another, into out.
@export("ent_predictor_predictor_states")
def predictor_states(
    handle: Int64, nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C"):
    var model = model_at(handle)
    var S = model[].st
    var n = Int(na)
    if Int(nz) != n * model[].d or Int(capacity) < n * S:
        print("predictor: the states need a latent an action and room for a state a frame")
        nout[] = 0
        return
    var hs = model[].roll(latents(nz, z), actions(na, a))
    for i in range(n * S):
        out_[unsafe_offset=i] = Float32(hs[i])
    nout[] = Int32(n * S)


@export("ent_predictor_predictor_drift")
def predictor_drift(
    handle: Int64, horizon: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if Int(nz) != Int(na) * model[].d or Int(na) <= model[].hist + Int(horizon):
        print("predictor: a drift needs a latent an action, more than the history and horizon")
        return -1.0
    return model[].drift(latents(nz, z), actions(na, a), Int(horizon))


# A measure, where a file frames.on is beside the run: every step of the
# lives a line to frames.txt, for a look at the frames he comes to in
# play (check/play_pairs.py). The life's step (1: the first), the action
# taken, whether it was blocked, the guess's squared distance from the
# frame then seen and the frame before's (plan.ent's judge_goal), then
# that frame's latent (row `row` of the latents) in hundred-thousandths.
@export("ent_predictor_predictor_frame")
def predictor_frame(
    handle: Int64, steps: Int32, action: Int32, blocked: Int32, err: Float64, still: Float64,
    row: Int32, nz: Int32, z: ImmPointer[Float32, _],
) abi("C"):
    var model = model_at(handle)
    if model[].frames < 0:
        model[].frames = 1 if Path("frames.on").exists() else 0
    if model[].frames == 0:
        return
    var d = model[].d
    if Int(nz) < (Int(row) + 1) * d:
        return
    var line = String(Int(steps)) + " " + String(Int(action)) + " " + String(Int(blocked)) + " " + String(err) + " " + String(still)
    for k in range(d):
        line += " " + String(Int(Float64(z[unsafe_offset=Int(row) * d + k]) * 100000.0))
    line += "\n"
    try:
        with open("frames.txt", "a") as f:
            f.write(line)
    except e:
        model[].frames = 0


# A measure, where a file heads.on is beside the run: Model.heads_drift
# for 1 to 4 steps on, printed.
@export("ent_predictor_predictor_heads_drift")
def predictor_heads_drift(
    handle: Int64, nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C"):
    var model = model_at(handle)
    if not Path("heads.on").exists():
        return
    if Int(nz) != Int(na) * model[].d or Int(na) <= model[].hist + 4:
        return
    var zs = latents(nz, z)
    var acts = actions(na, a)
    if Path("chains.on").exists():
        # (the chains alone)
        model[].chain_place(zs, acts, 2)
        return
    for k in range(1, 5):
        model[].heads_drift(zs, acts, k)
    model[].ways_drift(zs, acts, 5)


@export("ent_predictor_predictor_wall")
def predictor_wall(handle: Int64, weight: Float32) abi("C"):
    model_at(handle)[].wall = Float64(weight)


# Whether the sequence fits the head: a latent an action, enough of them.
def fits_head(model: MutPointer[Model, MutUntrackedOrigin], nz: Int32, na: Int32) -> Bool:
    if Int(nz) != Int(na) * model[].d or Int(na) < 8:
        print("predictor: the distance head needs a latent an action, 8 or more")
        return False
    return True


@export("ent_predictor_predictor_distance")
def predictor_distance(
    handle: Int64, hidden: Int32, embed: Int32, reach: Int32, expectile: Float32,
    steps: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if not fits_head(model, nz, na) or hidden < 1 or embed < 1 or reach < 1:
        return -1.0
    var zs = latents(nz, z)
    var acts = actions(na, a)
    model[].head.place = model[].place
    model[].head.make(model[].d, Int(hidden), Int(embed), model[].seed, zs, Int(na))
    model[].head.reach = Int(reach)
    model[].head.tau = Float64(expectile)
    return model[].head.learn(zs, acts, Int(steps), 4, model[].seed)


@export("ent_predictor_predictor_distance_check")
def predictor_distance_check(
    handle: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    probes: Int32,
) abi("C") -> Float64:
    var model = model_at(handle)
    if not fits_head(model, nz, na) or not model[].head.ready:
        return -1.0
    return model[].head.check(latents(nz, z), actions(na, a), Int(probes), model[].seed)


# predictor_distance on the GPU, in f32: batches of `windows` windows;
# -1 where there is no GPU (the head then made and not taught).
@export("ent_predictor_predictor_distance_gpu")
def predictor_distance_gpu(
    handle: Int64, hidden: Int32, embed: Int32, reach: Int32, expectile: Float32,
    steps: Int32, windows: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if (not fits_head(model, nz, na) or hidden < 1 or embed < 1 or reach < 1
            or windows < 1):
        return -1.0
    var zs = latents(nz, z)
    var acts = actions(na, a)
    model[].head.place = model[].place
    model[].head.make(model[].d, Int(hidden), Int(embed), model[].seed, zs, Int(na))
    model[].head.reach = Int(reach)
    model[].head.tau = Float64(expectile)
    comptime if not has_accelerator():
        return -1.0
    else:
        try:
            var none = List[Float32]()
            return head_gpu(
                model[].head, zs, acts, Int(steps), Int(windows), model[].seed, 1.0, none
            )
        except e:
            print("predictor: no distance head on the GPU:", String(e))
            return -1.0


# The GPU's gradient of the head's first batch of `windows` windows
# against Head.batch's of the same: the most any weight's is apart,
# relative to the largest; -1 where there is no GPU or no head.
@export("ent_predictor_predictor_distance_gpu_check")
def predictor_distance_gpu_check(
    handle: Int64, windows: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if not fits_head(model, nz, na) or not model[].head.ready or windows < 1:
        return -1.0
    comptime if not has_accelerator():
        return -1.0
    else:
        var zs = latents(nz, z)
        var acts = actions(na, a)
        var n = Int(na)
        var size = model[].head.size
        var keep = List[Float32](length=size, fill=0.0)
        var before = model[].head.w.copy()
        try:
            _ = head_gpu(model[].head, zs, acts, 1, Int(windows), model[].seed, 0.0, keep)
        except e:
            print("predictor: no check of the head on the GPU:", String(e))
            return -1.0
        for i in range(size):
            model[].head.w[i] = before[i]
        var length = min(48, n // 2)
        var xs = model[].head.whitened(zs, n)
        var seg = List[Int](length=n, fill=0)
        for i in range(1, n):
            seg[i] = seg[i - 1] + (1 if (acts[i] & 8) != 0 else 0)
        var key = mix(model[].seed ^ 0x57E9)
        var starts = List[Int](length=Int(windows), fill=0)
        for wd in range(Int(windows)):
            starts[wd] = head_start(key, 0, wd, n - length)
        _ = model[].head.batch(xs, seg, starts, length, True)
        var largest = 0.0
        var apart = 0.0
        for i in range(size):
            largest = max(largest, abs(model[].head.grad[i]))
            apart = max(apart, abs(model[].head.grad[i] - Float64(keep[i])))
        if largest == 0.0:
            return 0.0
        return apart / largest


@export("ent_predictor_predictor_cost")
def predictor_cost(handle: Int64, learnt: Int32) abi("C"):
    model_at(handle)[].learnt = learnt != 0


@export("ent_predictor_predictor_tune")
def predictor_tune(
    handle: Int64, length: Int32, batch: Int32, steps: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if (Int(nz) != Int(na) * model[].d or Int(length) <= model[].hist
            or Int(na) <= Int(length) or batch < 1):
        print("predictor: tuning needs a latent an action, more than a run of them")
        return -1.0
    return model[].tune(latents(nz, z), actions(na, a), Int(length), Int(batch), Int(steps))


@export("ent_predictor_predictor_tune_gpu")
def predictor_tune_gpu(
    handle: Int64, batch: Int32, steps: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if Int(nz) != Int(na) * model[].d or Int(na) <= model[].hist + 1 or batch < 1:
        print("predictor: tuning needs a latent an action, more than the history")
        return -1.0
    comptime if not has_accelerator():
        return -1.0
    else:
        try:
            var none = List[Float32]()
            return tune_gpu(
                model[], latents(nz, z), actions(na, a), Int(batch), Int(steps), none
            )
        except e:
            print("predictor: no tuning on the GPU:", String(e))
            return -1.0


# The GPU's gradient of one batch against Model.evaluate's of the same
# frames (each a run of its history and the frame after): the most any
# weight's is apart, relative to the largest; -1 where there is no GPU.
@export("ent_predictor_predictor_gpu_check")
def predictor_gpu_check(
    handle: Int64, batch: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    var hist = model[].hist
    var n = Int(na)
    if Int(nz) != n * d or n <= hist + 1 or batch < 1:
        return -1.0
    comptime if not has_accelerator():
        return -1.0
    else:
        var zs = latents(nz, z)
        var acts = actions(na, a)
        var keep = List[Float32](length=model[].size, fill=0.0)
        var rate = model[].rate
        var before = model[].w.copy()
        model[].rate = 0.0
        try:
            _ = tune_gpu(model[], zs, acts, Int(batch), 1, keep)
        except e:
            print("predictor: no check on the GPU:", String(e))
            model[].rate = rate
            return -1.0
        model[].rate = rate
        # (the weights came back through f32: as they were, for the other checks)
        for i in range(model[].size):
            model[].w[i] = before[i]
        var length = hist + 1
        var zb = List[Float64](length=Int(batch) * length * d, fill=0.0)
        var ab = List[Int](length=Int(batch) * length, fill=0)
        for b in range(Int(batch)):
            var r = mix(model[].seed ^ mix(UInt64(b)))
            var t = hist - 1 + Int(r % UInt64(n - hist))
            for j in range(length * d):
                zb[b * length * d + j] = zs[(t - hist + 1) * d + j]
            for j in range(length):
                ab[b * length + j] = acts[t - hist + 1 + j] & 7
        var gz = List[Float64](length=len(zb), fill=0.0)
        var dirs = model[].dirs
        model[].dirs = 0
        _ = model[].evaluate(length, 0, zb, ab, True, gz)
        model[].dirs = dirs
        var largest = 0.0
        var apart = 0.0
        for i in range(model[].size):
            largest = max(largest, abs(model[].grad[i]))
            apart = max(apart, abs(model[].grad[i] - Float64(keep[i])))
        if largest == 0.0:
            return 0.0
        return apart / largest


@export("ent_predictor_predictor_layers")
def predictor_layers(handle: Int64, per: Int32) abi("C"):
    model_at(handle)[].per = per != 0


@export("ent_predictor_predictor_guesses")
def predictor_guesses(
    handle: Int64, nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    var n = Int(nz) // d
    if Int(capacity) < n * ACTIONS * d or Int(na) != n:
        print("predictor: the guesses need an action a frame and room for four latents a frame")
        nout[] = 0
        return
    var zs = latents(nz, z)
    var next = List[Float64](length=d, fill=0.0)
    var S = model[].st
    var hs = model[].roll(zs, actions(na, a)) if S > 0 else List[Float64]()
    for t in range(n):
        for j in range(S):
            model[].sg[j] = hs[t * S + j]
        for act in range(ACTIONS):
            if t >= model[].hist - 1:
                model[].guess(zs, (t - model[].hist + 1) * d, act, next)
            for k in range(d):
                var g = next[k] if t >= model[].hist - 1 else 0.0
                out_[unsafe_offset=(t * ACTIONS + act) * d + k] = Float32(g)
    nout[] = Int32(n * ACTIONS * d)


@export("ent_predictor_predictor_avoid")
def predictor_avoid(handle: Int64, cost: Float32) abi("C"):
    model_at(handle)[].avoid = Float64(cost)


# A guess costs the planner `cost` steps for each tile within `within`
# steps of his own (in his sight's middle) that the see head says has
# its bit, a ghost if that is what it reads; 0 nothing. The tiles go to
# the GPU's search when it is set up (predictor_plan_gpu after this).
@export("ent_predictor_predictor_flee")
def predictor_flee(handle: Int64, cost: Float32, within: Int32) abi("C"):
    model_at(handle)[].flee = Float64(cost)
    if within >= 0:
        model_at(handle)[].within = Int(within)


# What predictor_flee costs by, of the latent in row `row`: how many of
# the tiles near his own the see head says have its bit.
@export("ent_predictor_predictor_dread")
def predictor_dread(
    handle: Int64, row: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    if row < 0 or (Int(row) + 1) * d > Int(nz):
        return 0.0
    var at = List[Float64](length=d, fill=0.0)
    for k in range(d):
        at[k] = Float64(z[unsafe_offset=Int(row) * d + k])
    return model[].dread(at, model[].near_tiles())


# What the see head says of tile `tile` of his sight (row by row from the
# top left) from the latent in row `row`: the odds as they are (less
# what the tiles with the bit counted for more in its training).
@export("ent_predictor_predictor_tile")
def predictor_tile(
    handle: Int64, tile: Int32, row: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    var rows = max(model[].see_kinds, 1)
    var most = 0.0
    if model[].see_side > 0:
        return 0.0
    for kind in range(rows):
        var base = (Int(tile) * rows + kind) * (d + 1)
        if row < 0 or (Int(row) + 1) * d > Int(nz) or tile < 0 or base + d >= len(model[].sw):
            return 0.0
        var logit = model[].sw[base + d] - log(model[].see_up)
        for q in range(model[].place, d):
            logit += model[].sw[base + q] * Float64(z[unsafe_offset=Int(row) * d + q])
        most = max(most, 1.0 / (1.0 + exp(-logit)))
    return most


@export("ent_predictor_predictor_said")
def predictor_said(
    handle: Int64, head: Int32, act: Int32, row: Int32, nz: Int32,
    z: ImmPointer[Float32, _]
) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    if row < 0 or (Int(row) + 1) * d > Int(nz):
        return 0.0
    var at = List[Float64](length=d, fill=0.0)
    for k in range(d):
        at[k] = Float64(z[unsafe_offset=Int(row) * d + k])
    return model[].said(at, 0, Int(head), Int(act))


@export("ent_predictor_predictor_dread_of")
def predictor_dread_of(
    handle: Int64, row: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C") -> Float64:
    return predictor_dread(handle, row, nz, z)


# A first step costs the planner `cost` steps more for each tile within
# predictor_flee's `within` of where it takes him that the see head says
# has its bit in the frame he sees now (not in a guess); 0 nothing.
@export("ent_predictor_predictor_wary")
def predictor_wary(handle: Int64, cost: Float32) abi("C"):
    model_at(handle)[].wary = Float64(cost)


# The eat term's heads (before encoder_gpu_join): 1 as it was, 5 with
# caught, the pellets ahead, being caught ahead and the nearest pellet
# (told_of).
# predictor_lives' plans with the places been at costing nothing while
# the caught-ahead head of the frame he sees says more than `above` of
# any way (0: they cost always).
@export("ent_predictor_predictor_calm")
def predictor_calm(handle: Int64, above: Float32) abi("C"):
    var model = model_at(handle)
    model[].calm = Float64(above)
    model[].fled = 0
    model[].plans = 0


# predictor_lives' plans without the first steps the caught head of the
# frame he sees says are above `above` (the least of the ways stays; 0:
# off).
# predictor_lives' plans with the places been at costing only once he
# has gone `after` steps without a pellet (0: always), which
# predictor_idle tells each step: the cost is what takes him out of
# pacing between two tiles, and what keeps him from the pellets and the
# way back from a ghost otherwise.
# The map for predictor_lives' second layer, begun from a walk (a latent
# an action, one continuous sequence but where an action has bit 8, its
# frame beginning an episode): its places and where the ways taken led.
# Two latents are one place within a two hundredth of predictor_near's squared
# distance (in the place's dimensions, or all). `on` 0 empties it and
# turns the layer off. predictor_part 46 to 49: the map's places, the
# ways known, steps taken by it, steps it had no way for.
@export("ent_predictor_predictor_map")
def predictor_map(
    handle: Int64, on: Int32,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    model[].spots = List[Float64]()
    model[].ways = List[Int]()
    model[].met = List[Bool]()
    model[].shut = List[Bool]()
    model[].mapped = on != 0
    model[].last_spot = -1
    model[].last_way = -1
    model[].routed = 0
    model[].lost = 0
    model[].vetoed = 0
    if on == 0 or Int(nz) != Int(na) * d:
        return
    var zs = latents(nz, z)
    var before = -1
    var talking = Path("talk.on").exists()
    var told = String("")
    for t in range(Int(na)):
        var act = Int(a[unsafe_offset=t])
        var here = model[].spot_of(zs, t * d, True)
        if talking:
            # (the walk the map begins with: the frame's place and action)
            told += "M " + String(here) + " " + String(act) + "\n"
        if t > 0 and (act & 8) == 0 and before >= 0 and here != before:
            var took = Int(a[unsafe_offset=t - 1])
            if (took & 4) == 0:
                model[].ways[4 * before + (took & 3)] = here
        before = here
    if talking:
        try:
            with open("talk.txt", "a") as f:
                f.write(told)
        except e:
            pass


# The ghosts on the map (predictor_map's): each place a weight, a ghost
# there; a step on the weights go as he has seen ghosts go (nearer him,
# not, staying: counted of those seen a step apart), the places in his
# sight take what the see head says of their tiles (its log odds moved
# by `shift`), and what is to come is said for 8 steps. `on` 0 turns it
# off. For the scores: predictor_truth tells the ghosts in his sight as
# they are (tile by tile), predictor_outcome whether the step taken
# caught him. predictor_part 60 to 62 the moves counted nearer, not,
# staying; 100 + 15 k + 3 b + j (k 0 to 4: said 0, 1, 2, 4, 8 steps
# before; b 0 to 4: under 0.01, 0.05, 0.2, 0.5, above; j 0 the places, 1
# with a ghost, 2 the mean said); 200 + 2 b + j the steps taken by
# their risk and those caught.
@export("ent_predictor_predictor_ghosts")
def predictor_ghosts(handle: Int64, on: Int32, shift: Float32) abi("C"):
    var model = model_at(handle)
    model[].haunted = on != 0
    model[].ghost_shift = Float64(shift)
    for i in range(25):
        model[].cal_n[i] = 0
        model[].cal_y[i] = 0
        model[].cal_p[i] = 0.0
    for i in range(5):
        model[].risk_n[i] = 0
        model[].risk_y[i] = 0
    model[].safer_n = 0


# The ghosts on the map steer: a way known open is left out when he lives
# `ahead` steps on with less than `keep` of the best way's chance, the
# best over the ways the map knows from where it leads (0: none left
# out). predictor_part 64 the steps weighed so, 65 the ways left out.
# The ways left out by a wave from the ghosts (Model.wave_feared), not by
# the weighing: afraid within `reach` steps (0: the weighing), a place a
# ghost's with `least` of its weight. What 0: the steps so decided, 1:
# those afraid, 2: those with no way left.
@export("ent_predictor_predictor_fear")
def predictor_fear(handle: Int64, reach: Int32, least: Float32) abi("C"):
    var model = model_at(handle)
    model[].fear = Int(reach)
    model[].fear_least = Float64(least)


@export("ent_predictor_predictor_feared")
def predictor_feared(handle: Int64, what: Int32) abi("C") -> Int32:
    var model = model_at(handle)
    if what == 0:
        return Int32(model[].fear_steps)
    if what == 1:
        return Int32(model[].fear_afraid)
    if what == 3:
        return Int32(model[].fear_lost)
    return Int32(model[].fear_must)


# A measure: where ghost `g` is from him, in columns and rows, and
# whether it is out in the maze; with `on` the wave goes out from these
# and not from the weights (3 of predictor_feared: the times a ghost's
# tile had no place on the map).
@export("ent_predictor_predictor_fear_at")
def predictor_fear_at(handle: Int64, g: Int32, dx: Int32, dy: Int32, out_: Int32, on: Int32) abi("C"):
    var model = model_at(handle)
    model[].fear_true = on == 1 or on == 2 or on == 4
    model[].fear_pred = on == 4
    model[].fear_dots = on >= 2
    if g >= 0 and g < 4:
        model[].fear_dx[Int(g)] = Int(dx)
        model[].fear_dy[Int(g)] = Int(dy)
        model[].fear_out[Int(g)] = Int(out_)


@export("ent_predictor_predictor_steer")
def predictor_steer(handle: Int64, keep: Float32, ahead: Int32, headed: Int32) abi("C"):
    var model = model_at(handle)
    model[].headed = (headed & 1) != 0
    model[].timed = (headed & 2) != 0
    model[].sighted = (headed & 4) != 0
    model[].eyes = (headed & 64) != 0
    model[].steady = (headed & 128) != 0
    model[].ext = (headed & 256) != 0
    model[].pending = False
    # (the kinds apart: with the ghosts as they are alone)
    # (the kinds with the true tiles, or with the head's rows a colour)
    var kinds = 4 if ((headed & 12) == 12 or (headed & 72) == 72) else 1
    model[].goes = (headed & 16) != 0
    model[].sure = (headed & 32) != 0
    model[].relocated = 0
    for kind in range(4):
        model[].go_n[kind] = 0
        model[].go_y[kind] = 0
        model[].go_p[kind] = 0.0
        for q in range(3):
            model[].go_c[3 * Int(kind) + q] = 0.0
        model[].go_k[2 * Int(kind)] = 0
        model[].go_k[2 * Int(kind) + 1] = 0
    if kinds != model[].kinds:
        model[].kinds = kinds
        model[].belief = List[Float64]()
        model[].snaps = List[List[Float64]]()
    model[].keep = Float64(keep)
    model[].reach = Int(ahead) if ahead > 0 else 5
    model[].steered = 0
    model[].steer_out = 0
    for i in range(5):
        model[].end_kind[i] = 0
        model[].surv_n[i] = 0
        model[].surv_y[i] = 0
    model[].end_live = 0.0
    model[].end_most = 0.0


# The step of the life and the game's, before predictor_plan (with the
# moves learned: a life's first steps are not the planner's, and he
# counts them too).
@export("ent_predictor_predictor_clock")
def predictor_clock(handle: Int64, steps: Int32, tick: Int32) abi("C"):
    var model = model_at(handle)
    if model[].goes:
        model[].life = Int(steps)
        model[].tick = Int(tick)


# A trace: the ghosts' weight on the place at tile `tile` of his sight
# after the last step planned (-1: no place there).
@export("ent_predictor_predictor_weight")
def predictor_weight(handle: Int64, tile: Int32) abi("C") -> Float64:
    var model = model_at(handle)
    if tile < 0 or Int(tile) >= len(model[].spot1) or model[].spot1[Int(tile)] < 0:
        return -1.0
    return model[].on(model[].belief, model[].spot1[Int(tile)])


# The steps ahead in the program's hands (ahead.ent). predictor_ext: on,
# predictor_plan says -7 where ghosts_step would weigh the four ways, and
# is called again once predictor_lived has said their chances.
# predictor_ahead: what the weighing reads, as ghosts_step left it.
# `nums`: the places, the kinds, his place, the life's step, the steps
# ahead, the game's step; from 6 the place each way of his leads to (his
# own where none is known); from 10 a kind's share of the chance on any
# open way (go_ways' miss); from 14 a kind's share staying by the clock's
# step in 8 (8 a kind); from 46 the kinds' weights (76 a kind); from 350
# go_s (1024). `map`: the ways (four a place), then the places' columns,
# then their rows. `belief`: the ghosts' weights (a place, a way come by,
# a kind).
# What the batches learned of the model, out (`put` 0) or in (1), for a
# file: the Adam step count, then the weights with what Adam gathered (w,
# m, v), the carried state's (rw, rm, rv), the see head's rows and the
# eat term's heads', each list after its length. As f32: what came home
# from the GPU is that. 0 where `kept` has not the room, or what is put
# in is not this model's.
@export("ent_predictor_predictor_kept")
def predictor_kept(
    handle: Int64, put: Int32,
    kn: MutPointer[Int32, _], kcap: Int32, kv: MutPointer[Float32, _],
) abi("C") -> Int32:
    var model = model_at(handle)
    var size = model[].size
    var rsize = len(model[].rw)
    if put == 0:
        var need = 5 + 3 * size + 3 * rsize + len(model[].sw) + len(model[].ew)
        if Int(kcap) < need:
            return 0
        var at = 0
        kv[unsafe_offset=at] = Float32(model[].steps)
        at += 1
        kv[unsafe_offset=at] = Float32(size)
        at += 1
        for i in range(size):
            kv[unsafe_offset=at + i] = Float32(model[].w[i])
            kv[unsafe_offset=at + size + i] = Float32(model[].m[i])
            kv[unsafe_offset=at + 2 * size + i] = Float32(model[].v[i])
        at += 3 * size
        kv[unsafe_offset=at] = Float32(rsize)
        at += 1
        for i in range(rsize):
            kv[unsafe_offset=at + i] = Float32(model[].rw[i])
            kv[unsafe_offset=at + rsize + i] = Float32(model[].rm[i])
            kv[unsafe_offset=at + 2 * rsize + i] = Float32(model[].rv[i])
        at += 3 * rsize
        kv[unsafe_offset=at] = Float32(len(model[].sw))
        at += 1
        for i in range(len(model[].sw)):
            kv[unsafe_offset=at + i] = Float32(model[].sw[i])
        at += len(model[].sw)
        kv[unsafe_offset=at] = Float32(len(model[].ew))
        at += 1
        for i in range(len(model[].ew)):
            kv[unsafe_offset=at + i] = Float32(model[].ew[i])
        at += len(model[].ew)
        kn[] = Int32(at)
        return 1
    var n = Int(kn[])
    if n < 5 or Int(kv[unsafe_offset=1]) != size or n < 3 + 3 * size:
        return 0
    var at = 2
    if Int(kv[unsafe_offset=at + 3 * size]) != rsize:
        return 0
    model[].steps = Int(kv[unsafe_offset=0])
    for i in range(size):
        model[].w[i] = Float64(kv[unsafe_offset=at + i])
        model[].m[i] = Float64(kv[unsafe_offset=at + size + i])
        model[].v[i] = Float64(kv[unsafe_offset=at + 2 * size + i])
    at += 3 * size + 1
    if n < at + 3 * rsize + 2:
        return 0
    for i in range(rsize):
        model[].rw[i] = Float64(kv[unsafe_offset=at + i])
        model[].rm[i] = Float64(kv[unsafe_offset=at + rsize + i])
        model[].rv[i] = Float64(kv[unsafe_offset=at + 2 * rsize + i])
    at += 3 * rsize
    var sn = Int(kv[unsafe_offset=at])
    at += 1
    if n < at + sn + 1:
        return 0
    model[].sw = List[Float64](length=sn, fill=0.0)
    for i in range(sn):
        model[].sw[i] = Float64(kv[unsafe_offset=at + i])
    at += sn
    var en = Int(kv[unsafe_offset=at])
    at += 1
    if n < at + en:
        return 0
    model[].ew = List[Float64](length=en, fill=0.0)
    for i in range(en):
        model[].ew[i] = Float64(kv[unsafe_offset=at + i])
    return 1


@export("ent_predictor_predictor_ext")
def predictor_ext(handle: Int64, on: Int32) abi("C"):
    var model = model_at(handle)
    model[].ext = on != 0
    model[].pending = False


@export("ent_predictor_predictor_ahead")
def predictor_ahead(
    handle: Int64,
    nn: MutPointer[Int32, _], ncap: Int32, nv: MutPointer[Float64, _],
    mn: MutPointer[Int32, _], mcap: Int32, mv: MutPointer[Int32, _],
    bn: MutPointer[Int32, _], bcap: Int32, bv: MutPointer[Float64, _],
) abi("C") -> Int32:
    var model = model_at(handle)
    var n = len(model[].met)
    var kn = model[].kinds
    var here = model[].last_spot
    if (not model[].pending or here < 0 or Int(ncap) < 1374 or Int(mcap) < 6 * n
            or Int(bcap) < 4 * kn * n or len(model[].belief) != 4 * kn * n):
        return 0
    for q in range(1374):
        nv[unsafe_offset=q] = 0.0
    nv[unsafe_offset=0] = Float64(n)
    nv[unsafe_offset=1] = Float64(kn)
    nv[unsafe_offset=2] = Float64(here)
    nv[unsafe_offset=3] = Float64(model[].life)
    nv[unsafe_offset=4] = Float64(model[].reach)
    nv[unsafe_offset=5] = Float64(model[].tick)
    for act in range(4):
        var to = model[].ways[4 * here + act]
        nv[unsafe_offset=6 + act] = Float64(to if to >= 0 else here)
    for kind in range(kn):
        nv[unsafe_offset=10 + kind] = (1.0 + Float64(model[].go_n[kind] - model[].go_y[kind])) / (2.0 + Float64(model[].go_n[kind]))
        for step in range(8):
            nv[unsafe_offset=14 + 8 * kind + step] = model[].stood[16 * kind + 2 * step] / (model[].stood[16 * kind + 2 * step] + model[].stood[16 * kind + 2 * step + 1])
        for q in range(76):
            nv[unsafe_offset=46 + 76 * kind + q] = model[].go_w[76 * kind + q]
    for q in range(1024):
        nv[unsafe_offset=350 + q] = model[].go_s[q]
    nn[] = 1374
    for q in range(4 * n):
        mv[unsafe_offset=q] = Int32(model[].ways[q])
    for i in range(n):
        mv[unsafe_offset=4 * n + i] = Int32(model[].ax[i])
        mv[unsafe_offset=5 * n + i] = Int32(model[].ay[i])
    mn[] = Int32(6 * n)
    for q in range(4 * kn * n):
        bv[unsafe_offset=q] = model[].belief[q]
    bn[] = Int32(4 * kn * n)
    return 1


@export("ent_predictor_predictor_exp")
def predictor_exp(x: Float64) abi("C") -> Float64:
    return exp(x)


@export("ent_predictor_predictor_lived")
def predictor_lived(handle: Int64, right: Float64, down: Float64, left: Float64, up: Float64) abi("C"):
    var model = model_at(handle)
    model[].ext_live[0] = right
    model[].ext_live[1] = down
    model[].ext_live[2] = left
    model[].ext_live[3] = up


@export("ent_predictor_predictor_truth")
def predictor_truth(handle: Int64, tile: Int32, on: Int32) abi("C"):
    var model = model_at(handle)
    var tiles = model[].see_tiles()
    if len(model[].truth) != tiles:
        model[].truth = List[Int](length=tiles, fill=0)
    if tile >= 0 and Int(tile) < tiles:
        model[].truth[Int(tile)] = Int(on)


@export("ent_predictor_predictor_outcome")
def predictor_outcome(handle: Int64, caught: Int32) abi("C"):
    var model = model_at(handle)
    if not model[].haunted or model[].last_way < 0:
        return
    var r = model[].risk1[model[].last_way]
    var bucket = 0 if r < 0.01 else (1 if r < 0.05 else (2 if r < 0.2 else (3 if r < 0.5 else 4)))
    model[].risk_n[bucket] += 1
    if caught != 0:
        for i in range(len(model[].live_q)):
            var was = model[].live_q[i]
            if was >= 0.0:
                var k = 0 if was < 0.2 else (1 if was < 0.5 else (2 if was < 0.8 else (3 if was < 0.95 else 4)))
                model[].surv_n[k] += 1
        model[].live_q.clear()
        model[].risk_y[bucket] += 1
        var least = r
        for act in range(4):
            if model[].open1[act] and model[].risk1[act] < least:
                least = model[].risk1[act]
        if least < 0.5 * r:
            model[].safer_n += 1
        var l = model[].live1[model[].last_way]
        if model[].most1 < 0.0:
            model[].end_kind[0] += 1
        elif l < 0.0:
            model[].end_kind[1] += 1
        else:
            model[].end_live += l
            model[].end_most += model[].most1
            if model[].most1 < 0.5:
                model[].end_kind[2] += 1
            elif l >= model[].most1 - 0.1:
                model[].end_kind[3] += 1
            else:
                model[].end_kind[4] += 1


@export("ent_predictor_predictor_bore")
def predictor_bore(handle: Int64, after: Int32) abi("C"):
    model_at(handle)[].bore = Int(after)


@export("ent_predictor_predictor_idle")
def predictor_idle(handle: Int64, steps: Int32) abi("C"):
    model_at(handle)[].idle = Int(steps)


@export("ent_predictor_predictor_toward")
def predictor_toward(handle: Int64, weight: Float32) abi("C"):
    model_at(handle)[].toward = Float64(weight)


@export("ent_predictor_predictor_shy")
def predictor_shy(handle: Int64, above: Float32) abi("C"):
    var model = model_at(handle)
    model[].shy = Float64(above)
    model[].shied = 0


@export("ent_predictor_predictor_heads")
def predictor_heads(handle: Int64, heads: Int32) abi("C"):
    model_at(handle)[].heads = min(Int(heads), 7) if heads >= 5 else 1


# The planner's aim: mode 0 a goal's latent as before; 1 none, a plan
# gaining what the heads read of its steps (a pellet eaten less `die`
# times being caught, a step later by 0.9) and `ahead` times what they
# say lies ahead of its last guess and `near` times how near the
# nearest pellet is there; 2 the heads of the frame he sees alone, no
# guess made (the action with most ahead).
@export("ent_predictor_predictor_lives")
def predictor_lives(
    handle: Int64, mode: Int32, die: Float32, ahead: Float32, near: Float32
) abi("C"):
    var model = model_at(handle)
    model[].lives = Int(mode)
    model[].die = Float64(die)
    model[].ahead = Float64(ahead)
    model[].nearw = Float64(near)


@export("ent_predictor_predictor_visit")
def predictor_visit(
    handle: Int64, row: Int32, nz: Int32, z: ImmPointer[Float32, _]
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    if row < 0:
        model[].seen = List[Float64]()
        for i in range(len(model[].met)):
            model[].met[i] = False
        for i in range(len(model[].shut)):
            model[].shut[i] = False
        for i in range(len(model[].belief)):
            model[].belief[i] = 0.0
        model[].snaps = List[List[Float64]]()
        model[].life = 0
        if model[].goes:
            model[].go_again(1)
        model[].live_q.clear()
        model[].was_seen = List[Int]()
        model[].was_kind = List[Int]()
        for kind in range(4):
            model[].k_at[kind] = -1
            model[].k_dir[kind] = -1
        model[].head_way = -1
        model[].was_far = List[Int]()
        model[].last_spot = -1
        model[].last_way = -1
        return
    if (Int(row) + 1) * d > Int(nz):
        return
    # (a life is long: the last PLACES of them, which is what the GPU's
    # plan holds)
    if model[].lives > 0 and len(model[].seen) >= PLACES * d:
        for i in range(len(model[].seen) - d):
            model[].seen[i] = model[].seen[i + d]
        for k in range(d):
            model[].seen[len(model[].seen) - d + k] = Float64(
                z[unsafe_offset=Int(row) * d + k])
        return
    for k in range(d):
        model[].seen.append(Float64(z[unsafe_offset=Int(row) * d + k]))


# From one continuous sequence, a step's size in the latent: the mean of
# the squared distances between frames that differ (the unit of
# predictor_avoid's cost when the cost is the latent's), and what counts
# as the same place: within 0.6 of the tenth smallest in a hundred.
@export("ent_predictor_predictor_steps")
def predictor_steps(handle: Int64, nz: Int32, z: ImmPointer[Float32, _]) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    var n = Int(nz) // d
    var sizes = List[Float64]()
    var moved = 0.0
    for i in range(n - 1):
        var s = 0.0
        for k in range(model[].place if model[].place > 0 else d):
            var e = Float64(z[unsafe_offset=(i + 1) * d + k]) - Float64(z[unsafe_offset=i * d + k])
            s += e * e
        if s > 1.0e-9:
            moved += s
            sizes.append(s)
    if len(sizes) == 0:
        return 0.0
    sort(sizes)
    model[].step2 = moved / Float64(len(sizes))
    model[].near2 = 0.36 * sizes[len(sizes) // 10]
    return model[].step2


@export("ent_predictor_predictor_bar")
def predictor_bar(handle: Int64, actions: Int32) abi("C"):
    model_at(handle)[].barred = Int(actions) & 15


@export("ent_predictor_predictor_far")
def predictor_far(handle: Int64, nz: Int32, z: ImmPointer[Float32, _]) abi("C") -> Float64:
    var model = model_at(handle)
    var d = model[].d
    if Int(nz) < 2 * d or not model[].head.ready:
        return -1.0
    var zs = latents(Int32(2 * d), z)
    var e = model[].head.e
    var one = List[Float64](length=e, fill=0.0)
    var other = List[Float64](length=e, fill=0.0)
    model[].head.embed(zs, 0, one)
    model[].head.embed(zs, d, other)
    var s = 1.0e-8
    for k in range(e):
        s += (one[k] - other[k]) * (one[k] - other[k])
    return sqrt(s)


@export("ent_predictor_predictor_ceiling")
def predictor_ceiling(handle: Int64, ceiling: Float32) abi("C"):
    model_at(handle)[].ceiling = Float64(ceiling)


@export("ent_predictor_predictor_loss")
def predictor_loss(
    handle: Int64, length: Int32, draw: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
) abi("C") -> Float64:
    var model = model_at(handle)
    if not fits(model, length, nz, na):
        return -1.0
    var none = List[Float64]()
    return model[].evaluate(
        Int(length), UInt64(draw), latents(nz, z), actions(na, a), False, none
    )


def gradients(
    handle: Int64, length: Int32, draw: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
    learn: Bool,
) -> Float64:
    var model = model_at(handle)
    if not fits(model, length, nz, na) or capacity < nz:
        nout[] = 0
        return -1.0
    var gz = List[Float64](length=Int(nz), fill=0.0)
    var loss = model[].evaluate(
        Int(length), UInt64(draw), latents(nz, z), actions(na, a), True, gz
    )
    for i in range(Int(nz)):
        out_[unsafe_offset=i] = Float32(gz[i])
    nout[] = nz
    if learn:
        model[].adam()
    return loss


@export("ent_predictor_predictor_grads")
def predictor_grads(
    handle: Int64, length: Int32, draw: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C") -> Float64:
    return gradients(handle, length, draw, nz, z, na, a, nout, capacity, out_, False)


@export("ent_predictor_predictor_train")
def predictor_train(
    handle: Int64, length: Int32, draw: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C") -> Float64:
    return gradients(handle, length, draw, nz, z, na, a, nout, capacity, out_, True)


# With a weight above 0, the batches on the GPU (encoder_gpu_step) push
# two frames he moved between at least `margin` (squared) apart in the
# latent; in the loss returned (predictor_part 7: the term before its
# weight). Not in the CPU's batches.
@export("ent_predictor_predictor_apart")
def predictor_apart(handle: Int64, weight: Float32, margin: Float32) abi("C"):
    model_at(handle)[].apart = Float64(weight)
    model_at(handle)[].margin = Float64(margin)


# With a weight above 0, the batches on the GPU learn to read from a
# frame's latent whether its action eats a pellet (the action's bit 16;
# a row of weights an action, the cross-entropy the mean over a batch's
# frames), and the encoder from that. In the loss returned;
# predictor_part 8 the term before its weight, 9 and 10 what it said on
# average of the steps that ate and of those that did not.
@export("ent_predictor_predictor_eat")
def predictor_eat(handle: Int64, weight: Float32) abi("C"):
    model_at(handle)[].eat = Float64(weight)


# With a weight above 0, the batches on the GPU learn to read from a
# frame's latent what is on each tile in his sight (the tile's bit
# `channel` of the record: 1 a pellet; a row of weights a tile, the
# cross-entropy the mean over a batch's frames and the tiles), and the
# encoder from that. In the loss returned; predictor_part 15 the term
# before its weight, 16 and 17 what it said on average of the tiles with
# the bit and of those without, 20 the share of the tiles with it.
@export("ent_predictor_predictor_see")
def predictor_see(handle: Int64, weight: Float32, channel: Int32) abi("C"):
    model_at(handle)[].see = Float64(weight)
    model_at(handle)[].see_channel = Int(channel)


# The see term of the guesses too, at this weight (0: not): the head as
# it is reads the next frame's tiles from the guess of that frame, and
# the predictor learns from what it is off by (and the encoder, through
# what was guessed from); the head itself learns from the frames alone.
# late: only in the batches the encoder does not learn in (learn_map's
# tune with a state), the predictor alone learning from it then.
@export("ent_predictor_predictor_fore")
def predictor_fore(handle: Int64, weight: Float32, late: Int32) abi("C"):
    model_at(handle)[].fore = Float64(weight) if weight > 0.0 else 0.0
    model_at(handle)[].fore_late = late != 0


# The see head with a row a ghost's colour: `chans` the bits a tile of
# his sight has in the records (3; 7 with the colours), `kinds` the rows a
# tile (1; 4, the bits one after the other from predictor_see's channel).
# Before the first batch. predictor_part 730 + 5 kind + j: of the steps
# with predictor_truth told, the kind's ghost in his sight and said on
# its tile, said on another, not said; not in his sight and said, not.
@export("ent_predictor_predictor_colours")
def predictor_colours(handle: Int64, chans: Int32, kinds: Int32, side: Int32) abi("C"):
    model_at(handle)[].see_chans = Int(chans) if chans > 0 else 3
    model_at(handle)[].see_kinds = Int(kinds) if kinds > 0 else 1
    model_at(handle)[].see_side = Int(side) if side > 0 else 0


# A tile with the bit counts `up` times one without in the see term (1
# as it was): for what is on few tiles, which is else never said.
@export("ent_predictor_predictor_see_up")
def predictor_see_up(handle: Int64, up: Float32) abi("C"):
    model_at(handle)[].see_up = Float64(up) if up > 0.0 else 1.0


# Above 0: the latent's first `place` dimensions are the place's and the
# rest what is on it: the apart term measures and moves the first only,
# the see term reads from the rest only, and the planner's distances
# (the head's, made after this, and the places been at) are of the first
# only.
@export("ent_predictor_predictor_split")
def predictor_split(handle: Int64, place: Int32) abi("C"):
    var model = model_at(handle)
    model[].place = Int(place) if place > 0 and Int(place) < model[].d else 0


# Above 0, with predictor_split: the predictor in two parts in the GPU's
# batches (own_mask_kernel), its first `units` hidden units the place's.
@export("ent_predictor_predictor_own")
def predictor_own(handle: Int64, units: Int32) abi("C"):
    var model = model_at(handle)
    model[].own = Int(units) if units > 0 and Int(units) < model[].hid else 0


# A first step the model guesses to end within `within` (squared) of
# where he is, is not planned first (0: any is).
@export("ent_predictor_predictor_still")
def predictor_still(handle: Int64, within: Float32) abi("C"):
    model_at(handle)[].still2 = Float64(within)


@export("ent_predictor_predictor_near")
def predictor_near(handle: Int64, within: Float32) abi("C"):
    model_at(handle)[].near2 = Float64(within)


@export("ent_predictor_predictor_part")
def predictor_part(handle: Int64, part: Int32) abi("C") -> Float64:
    var model = model_at(handle)
    if part == 4:
        return Float64(model[].hits)
    if part == 21:
        return model[].feared
    if part == 22:
        return model[].fore_loss
    if part >= 23 and part < 27:
        return model[].told_loss[Int(part) - 23]
    if part >= 27 and part < 31:
        return model[].told_hi[Int(part) - 27]
    if part >= 31 and part < 35:
        return model[].told_lo[Int(part) - 31]
    if part == 35:
        return model[].told_loss[4]
    if part == 36:
        return model[].told_hi[4]
    if part == 37:
        return model[].told_lo[4]
    if part == 46:
        return Float64(len(model[].met))
    if part == 47:
        var known = 0
        for i in range(len(model[].ways)):
            if model[].ways[i] >= 0:
                known += 1
        return Float64(known)
    if part == 48:
        return Float64(model[].routed)
    if part == 49:
        return Float64(model[].lost)
    if part >= 66 and part < 71:
        return Float64(model[].end_kind[Int(part) - 66])
    if part == 71:
        return model[].end_live
    if part == 72:
        return model[].end_most
    if part == 64:
        return Float64(model[].steered)
    if part == 65:
        return Float64(model[].steer_out)
    if part >= 300 and part < 460:
        return model[].mv_by[Int(part) - 300]
    if part >= 1000 and part < 1640:
        return model[].mv_by[Int(part) - 1000]
    if part >= 520 and part < 532:
        var kind = (Int(part) - 520) // 3
        var j = (Int(part) - 520) % 3
        return Float64(model[].go_n[kind]) if j == 0 else (Float64(model[].go_y[kind]) if j == 1 else model[].go_p[kind])
    if part >= 700 and part < 704:
        return model[].live1[Int(part) - 700]
    if part == 704:
        return model[].most1
    if part == 705:
        return Float64(model[].ghost_bar)
    if part == 706:
        return Float64(model[].barred)
    if part == 707:
        return model[].close1
    if part >= 2000 and part < 3024:
        return model[].go_s[Int(part) - 2000]
    if part >= 710 and part < 718:
        return Float64(model[].go_k[Int(part) - 710])
    if part == 719:
        return Float64(model[].crooked)
    if part == 720:
        return Float64(model[].blind_n)
    if part == 721:
        return Float64(model[].blind_y)
    if part == 722:
        return Float64(model[].blind_z)
    # (from 100000 the see head's rows as they are at home, 99999 how many numbers)
    if part == 99999:
        return Float64(len(model[].sw))
    if part >= 100000 and Int(part) - 100000 < len(model[].sw):
        return model[].sw[Int(part) - 100000]
    if part >= 730 and part < 762:
        return model[].eye_n[Int(part) - 730]
    if part == 718:
        return Float64(model[].mended)
    if part == 709:
        return Float64(model[].go_blind)
    if part == 708:
        return Float64(model[].relocated)
    if part >= 610 and part < 622:
        return model[].go_c[Int(part) - 610]
    if part >= 540 and part < 604:
        return model[].stood[Int(part) - 540]
    if part >= 500 and part < 512:
        var kind = (Int(part) - 500) // 3
        var j = (Int(part) - 500) % 3
        return model[].mv_toward[kind] if j == 0 else (model[].mv_away[kind] if j == 1 else model[].mv_stay[kind])
    if part == 63:
        return Float64(model[].safer_n)
    if part >= 460 and part < 470:
        var i = (Int(part) - 460) // 2
        if (Int(part) - 460) % 2 == 0:
            return Float64(model[].surv_n[i])
        return Float64(model[].surv_y[i])
    if part == 60:
        return model[].mv_toward[0]
    if part == 61:
        return model[].mv_away[0]
    if part == 62:
        return model[].mv_stay[0]
    if part >= 100 and part < 175:
        var i = (Int(part) - 100) // 3
        var j = (Int(part) - 100) % 3
        if j == 0:
            return Float64(model[].cal_n[i])
        if j == 1:
            return Float64(model[].cal_y[i])
        return model[].cal_p[i] / Float64(max(model[].cal_n[i], 1))
    if part >= 200 and part < 210:
        var i = (Int(part) - 200) // 2
        if (Int(part) - 200) % 2 == 0:
            return Float64(model[].risk_n[i])
        return Float64(model[].risk_y[i])
    if part == 52:
        return Float64(model[].opens)
    if part == 53:
        return Float64(model[].unwalled)
    if part == 50:
        return Float64(model[].vetoed)
    if part == 51:
        return Float64(model[].vetoed_tried)
    if part >= 43 and part < 46:
        if part == 43:
            return model[].told_loss[6]
        if part == 44:
            return model[].told_hi[6]
        return model[].told_lo[6]
    if part == 42:
        return Float64(model[].shied)
    if part == 41:
        return Float64(model[].fled) / Float64(max(model[].plans, 1))
    if part == 38:
        return model[].told_loss[5]
    if part == 39:
        return model[].told_hi[5]
    if part == 40:
        return model[].told_lo[5]
    if part == 5:
        return model[].near2
    if part == 6:
        return Float64(model[].stills)
    if part == 7:
        return model[].apart_loss
    if part == 8:
        return model[].eat_loss
    if part == 9:
        return model[].eat_said
    if part == 10:
        return model[].eat_none
    if part == 11:
        return model[].eat_off
    if part == 12:
        return model[].eat_diff
    if part == 13:
        return Float64(model[].eat_frames)
    if part == 14:
        return model[].rec_off
    if part == 15:
        return model[].see_loss
    if part == 16:
        return model[].see_on
    if part == 17:
        return model[].see_none
    if part == 18:
        return model[].see_off
    if part == 19:
        return model[].see_diff
    if part == 20:
        return model[].see_share
    if part < 0 or part > 3:
        return 0.0
    return model[].parts[Int(part)]


@export("ent_predictor_predictor_check")
def predictor_check(
    handle: Int64, length: Int32, draw: Int64,
    nz: Int32, z: ImmPointer[Float32, _], na: Int32, a: ImmPointer[Int32, _],
    probes: Int32,
) abi("C") -> Float64:
    var model = model_at(handle)
    if not fits(model, length, nz, na):
        return -1.0
    var zs = latents(nz, z)
    var acts = actions(na, a)
    var gz = List[Float64](length=Int(nz), fill=0.0)
    var none = List[Float64]()
    # (with a carried state the runs begin from states at random here,
    # so that what comes of them is probed too)
    if model[].st > 0:
        var count = (Int(na) // Int(length)) * model[].st
        var ckey = mix(model[].seed ^ 0xCA44)
        model[].carry = List[Float64](length=count, fill=0.0)
        for i in range(count):
            model[].carry[i] = 0.5 * normal(ckey, UInt64(i))
    _ = model[].evaluate(Int(length), UInt64(draw), zs, acts, True, gz)
    var analytic = model[].grad.copy()
    var analytic_r = model[].rgrad.copy()
    var key = mix(model[].seed ^ 0xC4EC)
    var h = 1.0e-5
    var largest = 0.0
    var apart = 0.0
    for p in range(Int(probes)):
        # Every part of the weights probed: the gates, the embedding,
        # the biases and the matrices, in turn; with a carried state its
        # weights as well, the hidden layer's from it and the GRU's.
        var k: Int
        var which = p % (6 if model[].st > 0 else 4)
        if which >= 4:
            if which == 4:
                k = Int(mix(key ^ UInt64(p)) % UInt64(model[].o_gru))
            else:
                k = model[].o_gru + Int(
                    mix(key ^ UInt64(p)) % UInt64(model[].rsize - model[].o_gru)
                )
            var keep = model[].rw[k]
            model[].rw[k] = keep + h
            var up = model[].evaluate(Int(length), UInt64(draw), zs, acts, False, none)
            model[].rw[k] = keep - h
            var down = model[].evaluate(Int(length), UInt64(draw), zs, acts, False, none)
            model[].rw[k] = keep
            var numeric = (up - down) / (2.0 * h)
            largest = max(largest, abs(analytic_r[k]))
            apart = max(apart, abs(numeric - analytic_r[k]))
            continue
        if which == 0:
            k = model[].o_c + Int(mix(key ^ UInt64(p)) % UInt64(model[].d))
        elif which == 1:
            k = model[].o_e + Int(mix(key ^ UInt64(p)) % UInt64(ACTIONS * model[].emb))
        elif which == 2:
            var layers = ACTIONS if model[].per else 1
            k = model[].o_w2 + Int(mix(key ^ UInt64(p)) % UInt64(layers * model[].d * model[].hid))
        else:
            k = model[].o_w1 + Int(mix(key ^ UInt64(p)) % UInt64(model[].hid * model[].nin))
        var keep = model[].w[k]
        model[].w[k] = keep + h
        var up = model[].evaluate(Int(length), UInt64(draw), zs, acts, False, none)
        model[].w[k] = keep - h
        var down = model[].evaluate(Int(length), UInt64(draw), zs, acts, False, none)
        model[].w[k] = keep
        var numeric = (up - down) / (2.0 * h)
        largest = max(largest, abs(analytic[k]))
        apart = max(apart, abs(numeric - analytic[k]))
    # The gradients evaluate() left are the batch's again.
    model[].carry = List[Float64]()
    _ = model[].evaluate(Int(length), UInt64(draw), zs, acts, True, gz)
    if largest == 0.0:
        return 0.0
    return apart / largest
