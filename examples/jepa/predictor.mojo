# The device predictor (predictor.ent): the world model's gated residual
# predictor and its losses (prediction, SVReg, slowness), their gradients
# by hand, Adam for the predictor's own weights. Everything within in
# Float64, one thread, in a fixed order: the same model, draw and batch
# give the same numbers. Built by build.sh (predictor.build).
from std.math import ceildiv, sqrt, tanh, log, cos
from std.memory import Layout
from std.sys import has_accelerator

from layout import ImmTileTensor, MutTileTensor, TensorLayout, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext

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
    var head: Head  # the distance head, and whether the planner costs by it
    var learnt: Bool
    var barred: Int  # the first actions the planner leaves out, a bit each
    var per: Bool  # an output layer (W2, b2) for each action, else the first for all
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
        self.head = Head()
        self.learnt = False
        self.barred = 0
        self.per = False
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

    # The loss of a batch of `n` latents (runs of `length` frames), z
    # row-major. With `want`, dL/dz into gz and the weights' gradient into
    # self.grad (both from nought).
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

        # Prediction.
        var runs = n // length
        var count = runs * (length - self.hist)
        var lp = 0.0
        for r in range(runs):
            for t in range(self.hist - 1, length - 1):
                var i = r * length + t
                # x: the history, oldest first, then the action's embedding.
                for k in range(self.hist):
                    var src = (i - self.hist + 1 + k) * d
                    for j in range(d):
                        self.x[k * d + j] = z[src + j]
                var act = a[i] & 3
                var weight = self.wall if a[i] >= ACTIONS else 1.0
                for j in range(self.emb):
                    self.x[self.hist * d + j] = self.w[self.o_e + act * self.emb + j]
                for u in range(self.hid):
                    var s = self.w[self.o_b1 + u]
                    var row = self.o_w1 + u * self.nin
                    for j in range(self.nin):
                        s += self.w[row + j] * self.x[j]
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
                    var guess = self.f[k]
                    if self.residual:
                        guess = z[i * d + k] + self.w[self.o_c + k] * self.f[k]
                    var diff = guess - z[(i + 1) * d + k]
                    lp += weight * diff * diff
                    if want:
                        var dz = 2.0 * weight * diff / Float64(count)
                        if not self.stop:
                            gz[(i + 1) * d + k] -= dz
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
                    for k in range(self.hist):
                        var src = (i - self.hist + 1 + k) * d
                        for j in range(d):
                            gz[src + j] += self.dx[k * d + j]
                    for j in range(self.emb):
                        self.grad[self.o_e + act * self.emb + j] += self.dx[
                            self.hist * d + j
                        ]
        lp /= Float64(count)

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
        var gates = 0.0
        for k in range(d):
            gates += self.w[self.o_c + k]
        self.parts[3] = gates / Float64(d)
        return lp + self.lam * sv + self.beta * sl

    # One guess: the next latent from a window of the last `hist`
    # (oldest first, in window[0 .. hist * d]) and an action, into out.
    def guess(mut self, window: List[Float64], at: Int, act: Int, mut out: List[Float64]):
        var d = self.d
        for j in range(self.hist * d):
            self.x[j] = window[at + j]
        for j in range(self.emb):
            self.x[self.hist * d + j] = self.w[self.o_e + act * self.emb + j]
        for u in range(self.hid):
            var s = self.w[self.o_b1 + u]
            var row = self.o_w1 + u * self.nin
            for j in range(self.nin):
                s += self.w[row + j] * self.x[j]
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

    # Every sequence of `horizon` actions from the window, as a tree (a
    # level's windows from the one before), each costed by the squared
    # distance of its guesses to the goal, summed over its steps; or,
    # with the distance head (self.learnt), by the head's distance of
    # each guess to the goal, summed likewise. The first action of the
    # cheapest; ties to the lower number.
    def plan(mut self, window: List[Float64], goal: List[Float64], horizon: Int) -> Int:
        var d = self.d
        var span = self.hist * d
        var by_head = self.learnt and self.head.ready
        var goal_at = List[Float64](length=self.head.e, fill=0.0)
        var next_at = List[Float64](length=self.head.e, fill=0.0)
        if by_head:
            self.head.embed(goal, 0, goal_at)
        var windows = window.copy()
        var costs: List[Float64] = [0.0]
        var firsts: List[Int] = [0]
        var nodes = 1
        var next = List[Float64](length=d, fill=0.0)
        for level in range(horizon):
            var wider = List[Float64](length=nodes * 4 * span, fill=0.0)
            var wider_costs = List[Float64](length=nodes * 4, fill=0.0)
            var wider_firsts = List[Int](length=nodes * 4, fill=0)
            for node in range(nodes):
                for act in range(ACTIONS):
                    var child = node * 4 + act
                    self.guess(windows, node * span, act, next)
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
                    wider_costs[child] = costs[node] + far
                    wider_firsts[child] = act if level == 0 else firsts[node]
            windows = wider^
            costs = wider_costs^
            firsts = wider_firsts^
            nodes *= 4
        var best = -1
        for node in range(nodes):
            if ((self.barred >> firsts[node]) & 1) != 0:
                continue
            if best < 0 or costs[node] < costs[best]:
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
        for t in range(self.hist - 1, n - horizon):
            var target = (t + horizon) * d
            for first in range(ACTIONS):
                for j in range(span):
                    window[j] = z[(t - self.hist + 1) * d + j]
                for k in range(horizon):
                    var act = first if k == 0 else a[t + k] & 3
                    self.guess(window, 0, act, next)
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
    at[b] = rebind[at.ElementType](Int32(t))
    act[b] = rebind[act.ElementType](rebind[Int32](a[t]))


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
    d32: Int32, hist32: Int32, emb32: Int32, hid32: Int32, batch: Int32,
):
    comptime assert z.flat_rank == 1, "rows"
    var d = Int(d32)
    var hist = Int(hist32)
    var emb = Int(emb32)
    var hid = Int(hid32)
    var tid = global_idx.x
    if tid >= Int(batch) * hid:
        return
    var b = tid // hid
    var u = tid % hid
    var t = Int(rebind[Int32](at[b]))
    var action = Int(rebind[Int32](act[b])) & 3
    var nin = hist * d + emb
    var o_e = hid * nin + hid + ACTIONS * d * hid + ACTIONS * d
    var row = u * nin
    var base = (t - hist + 1) * d
    var s = rebind[Float32](w[hid * nin + u])
    for j in range(hist * d):
        s += rebind[Float32](w[row + j]) * rebind[Float32](z[base + j])
    for j in range(emb):
        s += rebind[Float32](w[row + hist * d + j]) * rebind[Float32](
            w[o_e + action * emb + j]
        )
    before[tid] = rebind[before.ElementType](s)
    after[tid] = rebind[after.ElementType](gelu32(s))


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
    var t = Int(rebind[Int32](at[b]))
    var raw = Int(rebind[Int32](act[b]))
    var layer = (raw & 3) * d if per != 0 else 0
    var o_w2 = hid * nin + hid
    var o_b2 = o_w2 + ACTIONS * d * hid
    var o_c = o_b2 + ACTIONS * d + ACTIONS * Int(emb32)
    var s = rebind[Float32](w[o_b2 + layer + k])
    var row = o_w2 + (layer + k) * hid
    for u in range(hid):
        s += rebind[Float32](w[row + u]) * rebind[Float32](after[b * hid + u])
    var guess = s
    if residual != 0:
        guess = rebind[Float32](z[t * d + k]) + rebind[Float32](w[o_c + k]) * s
    var diff = guess - rebind[Float32](z[(t + 1) * d + k])
    var weight: Float32 = 1.0
    if (raw & 4) != 0:
        weight = wall
    f[tid] = rebind[f.ElementType](s)
    dz[tid] = rebind[dz.ElementType](2.0 * weight * diff / Float32(Int(batch)))
    loss[tid] = rebind[loss.ElementType](weight * diff * diff)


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
    var layer = (Int(rebind[Int32](act[b])) & 3) * d if per != 0 else 0
    var o_w2 = hid * nin + hid
    var o_c = o_w2 + ACTIONS * d * hid + ACTIONS * d + ACTIONS * Int(emb32)
    var s: Float32 = 0.0
    for k in range(d):
        var g = rebind[Float32](dz[b * d + k])
        if residual != 0:
            g *= rebind[Float32](w[o_c + k])
        s += rebind[Float32](w[o_w2 + (layer + k) * hid + u]) * g
    dh[tid] = rebind[dh.ElementType](s * gelu_slope32(rebind[Float32](before[tid])))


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
        s += rebind[Float32](w[u * nin + Int(hist32) * Int(d32) + j]) * rebind[Float32](
            dh[b * hid + u]
        )
    dx[tid] = rebind[dx.ElementType](s)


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
                var t = Int(rebind[Int32](at[b]))
                g += rebind[Float32](dh[b * hid + u]) * rebind[Float32](
                    z[(t - hist + 1) * d + j]
                )
        else:
            for b in range(batch):
                var action = Int(rebind[Int32](act[b])) & 3
                g += rebind[Float32](dh[b * hid + u]) * rebind[Float32](
                    w[o_e + action * emb + j - hist * d]
                )
    elif i < o_w2:
        var u = i - o_b1
        for b in range(batch):
            g += rebind[Float32](dh[b * hid + u])
    elif i < o_b2:
        var r = i - o_w2
        var row = r // hid
        var u = r % hid
        var layer = row // d
        var k = row % d
        for b in range(batch):
            var mine = (Int(rebind[Int32](act[b])) & 3) if per != 0 else 0
            if mine == layer:
                var e = rebind[Float32](dz[b * d + k])
                if residual != 0:
                    e *= rebind[Float32](w[o_c + k])
                g += e * rebind[Float32](after[b * hid + u])
    elif i < o_e:
        var r = i - o_b2
        var layer = r // d
        var k = r % d
        for b in range(batch):
            var mine = (Int(rebind[Int32](act[b])) & 3) if per != 0 else 0
            if mine == layer:
                var e = rebind[Float32](dz[b * d + k])
                if residual != 0:
                    e *= rebind[Float32](w[o_c + k])
                g += e
    elif i < o_c:
        var r = i - o_e
        var action = r // emb
        var j = r % emb
        for b in range(batch):
            if (Int(rebind[Int32](act[b])) & 3) == action:
                g += rebind[Float32](dx[b * emb + j])
    else:
        var k = i - o_c
        if residual != 0:
            for b in range(batch):
                g += rebind[Float32](dz[b * d + k]) * rebind[Float32](f[b * d + k])
    grad[i] = rebind[grad.ElementType](g)


# A step of Adam, a weight a thread.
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
    var g = rebind[Float32](grad[i])
    var mi = 0.9 * rebind[Float32](m[i]) + 0.1 * g
    var vi = 0.999 * rebind[Float32](v[i]) + 0.001 * g * g
    m[i] = rebind[m.ElementType](mi)
    v[i] = rebind[v.ElementType](vi)
    w[i] = rebind[w.ElementType](
        rebind[Float32](w[i]) - rate * (mi / c1) / (sqrt(vi / c2) + 1.0e-8)
    )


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
    var size = model.size
    var zf = List[Float32](length=n * d, fill=0.0)
    for i in range(n * d):
        zf[i] = Float32(z[i])
    var af = List[Int32](length=n, fill=0)
    for i in range(n):
        af[i] = Int32(a[i] & 7)
    var wf = List[Float32](length=size, fill=0.0)
    for i in range(size):
        wf[i] = Float32(model.w[i])
    var lf = List[Float32](length=batch * d, fill=0.0)

    var ctx = DeviceContext()
    var lz = row_major(n * d)
    var la = row_major(n)
    var lw = row_major(size)
    var lb = row_major(batch)
    var lh = row_major(batch * hid)
    var lo = row_major(batch * d)
    var le = row_major(batch * emb)
    var bz = ctx.enqueue_create_buffer[.float32](n * d)
    var ba = ctx.enqueue_create_buffer[.int32](n)
    var bw = ctx.enqueue_create_buffer[.float32](size)
    var bg = ctx.enqueue_create_buffer[.float32](size)
    var bm = ctx.enqueue_create_buffer[.float32](size)
    var bv = ctx.enqueue_create_buffer[.float32](size)
    var bat = ctx.enqueue_create_buffer[.int32](batch)
    var bact = ctx.enqueue_create_buffer[.int32](batch)
    var bbefore = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bafter = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bdh = ctx.enqueue_create_buffer[.float32](batch * hid)
    var bf = ctx.enqueue_create_buffer[.float32](batch * d)
    var bdz = ctx.enqueue_create_buffer[.float32](batch * d)
    var bloss = ctx.enqueue_create_buffer[.float32](batch * d)
    var bdx = ctx.enqueue_create_buffer[.float32](batch * emb)
    ctx.enqueue_copy(dst_buf=bz, src_ptr=zf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ba, src_ptr=af.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=bw, src_ptr=wf.unsafe_ptr())
    bm.enqueue_fill(0.0)
    bv.enqueue_fill(0.0)

    comptime draw = draw_kernel[type_of(la)]
    comptime hidden = hidden_kernel[type_of(lz)]
    comptime out = out_kernel[type_of(lz)]
    comptime back = back_kernel[type_of(lw)]
    comptime embed = embed_kernel[type_of(lw)]
    comptime grads = grad_kernel[type_of(lz)]
    comptime adam = adam_kernel[type_of(lw)]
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
        ctx.enqueue_function[hidden](
            TileTensor(bz, lz).as_imm(), TileTensor(bw, lw).as_imm(),
            TileTensor(bat, lb).as_imm(), TileTensor(bact, lb).as_imm(),
            TileTensor(bbefore, lh), TileTensor(bafter, lh),
            d32, h32, e32, hid32, b32,
            grid_dim=ceildiv(batch * hid, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[out](
            TileTensor(bz, lz).as_imm(), TileTensor(bw, lw).as_imm(),
            TileTensor(bat, lb).as_imm(), TileTensor(bact, lb).as_imm(),
            TileTensor(bafter, lh).as_imm(),
            TileTensor(bf, lo), TileTensor(bdz, lo), TileTensor(bloss, lo),
            d32, h32, e32, hid32, b32, per, residual, Float32(model.wall),
            grid_dim=ceildiv(batch * d, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[back](
            TileTensor(bw, lw).as_imm(), TileTensor(bact, lb).as_imm(),
            TileTensor(bbefore, lh).as_imm(), TileTensor(bdz, lo).as_imm(),
            TileTensor(bdh, lh),
            d32, h32, e32, hid32, b32, per, residual,
            grid_dim=ceildiv(batch * hid, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[embed](
            TileTensor(bw, lw).as_imm(), TileTensor(bdh, lh).as_imm(),
            TileTensor(bdx, le),
            d32, h32, e32, hid32, b32,
            grid_dim=ceildiv(batch * emb, GBLOCK), block_dim=GBLOCK,
        )
        ctx.enqueue_function[grads](
            TileTensor(bz, lz).as_imm(), TileTensor(bat, lb).as_imm(),
            TileTensor(bact, lb).as_imm(), TileTensor(bafter, lh).as_imm(),
            TileTensor(bf, lo).as_imm(), TileTensor(bdz, lo).as_imm(),
            TileTensor(bdh, lh).as_imm(), TileTensor(bdx, le).as_imm(),
            TileTensor(bw, lw).as_imm(), TileTensor(bg, lw),
            d32, h32, e32, hid32, b32, per, residual,
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
        )
        var c1 = Float32(1.0 - 0.9 ** (st + 1))
        var c2 = Float32(1.0 - 0.999 ** (st + 1))
        ctx.enqueue_function[adam](
            TileTensor(bg, lw).as_imm(), TileTensor(bw, lw),
            TileTensor(bm, lw), TileTensor(bv, lw),
            Int32(size), Float32(model.rate), c1, c2,
            grid_dim=ceildiv(size, GBLOCK), block_dim=GBLOCK,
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
    ctx.enqueue_copy(dst_ptr=wf.unsafe_ptr(), src_buf=bw)
    # (for the check: the last batch's gradient)
    if len(keep) == size:
        ctx.enqueue_copy(dst_ptr=keep.unsafe_ptr(), src_buf=bg)
    ctx.synchronize()
    for i in range(size):
        model.w[i] = Float64(wf[i])
    return total / Float64(max(counted, 1))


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
    model[].stop = stop != 0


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
    return Int32(model[].plan(window, goal, Int(horizon)))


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
    model[].guess(window, 0, Int(action), next)
    for k in range(d):
        out_[unsafe_offset=k] = Float32(next[k])
    nout[] = Int32(d)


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
    handle: Int64, nz: Int32, z: ImmPointer[Float32, _],
    nout: MutPointer[Int32, _], capacity: Int32, out_: MutPointer[Float32, _],
) abi("C"):
    var model = model_at(handle)
    var d = model[].d
    var n = Int(nz) // d
    if Int(capacity) < n * ACTIONS * d:
        print("predictor: the guesses need room for four latents a frame")
        nout[] = 0
        return
    var zs = latents(nz, z)
    var next = List[Float64](length=d, fill=0.0)
    for t in range(n):
        for act in range(ACTIONS):
            if t >= model[].hist - 1:
                model[].guess(zs, (t - model[].hist + 1) * d, act, next)
            for k in range(d):
                var g = next[k] if t >= model[].hist - 1 else 0.0
                out_[unsafe_offset=(t * ACTIONS + act) * d + k] = Float32(g)
    nout[] = Int32(n * ACTIONS * d)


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


@export("ent_predictor_predictor_part")
def predictor_part(handle: Int64, part: Int32) abi("C") -> Float64:
    var model = model_at(handle)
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
    _ = model[].evaluate(Int(length), UInt64(draw), zs, acts, True, gz)
    var analytic = model[].grad.copy()
    var key = mix(model[].seed ^ 0xC4EC)
    var h = 1.0e-5
    var largest = 0.0
    var apart = 0.0
    for p in range(Int(probes)):
        # Every part of the weights probed: the gates, the embedding,
        # the biases and the matrices, in turn.
        var k: Int
        var which = p % 4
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
    _ = model[].evaluate(Int(length), UInt64(draw), zs, acts, True, gz)
    if largest == 0.0:
        return 0.0
    return apart / largest
