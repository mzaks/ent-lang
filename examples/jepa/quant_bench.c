// The spiking encoder with its weights as small whole numbers: how far
// its 64 numbers move, and the time of a view on one core, summed as
// int8 columns of the neurons that fired and as popcounts over bit planes.
//   clang -O3 -march=native quant_bench.c -o quant_bench -lm
//   ./quant_bench talk/data/encoder.bin pacman.bin [bits out.bin]   (out.bin: the weights as f32 again, model.bin's order)
//
// 2026-12-11, one core of the HX 370, seed 1's model: a latent of length
// 18.6 (its first 16: 6.4) moves by 0.76 (0.08) with weights of 8 bits,
// 1.7 (0.19) of 6, 6.3 (0.65) of 4, 11.3 (1.5) of 3, 103 (32) of 1; a view
// 3.1 microseconds as int8 columns (4.7 in f32, enc_bench.c), 28 as
// popcounts. Played with the weights put back into model.bin, four
// ghosts, pellets a life and mazes of 100 in the first and second
// hundred lives: as trained 121.8 152.4 and 7 17; 8 bits 126.3 142.6 and
// 2 7; 4 bits 62.3 73.0 and none. One seed.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
enum { IN = 847, H = 256, Z = 64, STRIDE = 1103, STEPS = 8, INW = 14, HW = 4 };
static float W[298816], Q[298816];        // as trained; as whole numbers times their row's scale
static float scale_h[H], scale_z[Z];
static int8_t *qin, *qrec, *qout;          // transposed, as in enc_bench.c
static uint64_t (*pin)[8][INW], (*prec)[8][HW], (*pout)[8][HW];   // bit planes of weight + 128, a neuron a row
static void quantize(int bits) {
  int top = (1 << (bits - 1)) - 1; if (bits == 1) top = 1;
  for (int h = 0; h < H; h++) { float *r = W + h * STRIDE, m = 0, mean = 0; for (int i = 0; i < STRIDE; i++) { m = fmaxf(m, fabsf(r[i])); mean += fabsf(r[i]); }
    float s = bits == 1 ? mean / STRIDE : m / top; scale_h[h] = s;
    for (int i = 0; i < STRIDE; i++) { int q = bits == 1 ? (r[i] >= 0 ? 1 : -1) : (int)lrintf(r[i] / s); Q[h * STRIDE + i] = q * s;
      if (i < IN) qin[i * H + h] = q; else qrec[(i - IN) * H + h] = q; } }
  for (int k = 0; k < Z; k++) { float *r = W + H * STRIDE + k * H, m = 0, mean = 0; for (int i = 0; i < H; i++) { m = fmaxf(m, fabsf(r[i])); mean += fabsf(r[i]); }
    float s = bits == 1 ? mean / H : m / top; scale_z[k] = s;
    for (int i = 0; i < H; i++) { int q = bits == 1 ? (r[i] >= 0 ? 1 : -1) : (int)lrintf(r[i] / s); Q[H * STRIDE + k * H + i] = q * s; qout[i * Z + k] = q; } }
  memcpy(Q + H * STRIDE + Z * H, W + H * STRIDE + Z * H, Z * 4);
  memset(pin, 0, sizeof(uint64_t[8][INW]) * H); memset(prec, 0, sizeof(uint64_t[8][HW]) * H); memset(pout, 0, sizeof(uint64_t[8][HW]) * Z);
  for (int h = 0; h < H; h++) for (int b = 0; b < 8; b++) {
    for (int c = 0; c < IN; c++) if ((qin[c * H + h] + 128) >> b & 1) pin[h][b][c >> 6] |= 1ull << (c & 63);
    for (int p = 0; p < H; p++) if ((qrec[p * H + h] + 128) >> b & 1) prec[h][b][p >> 6] |= 1ull << (p & 63); }
  for (int k = 0; k < Z; k++) for (int b = 0; b < 8; b++) for (int p = 0; p < H; p++) if ((qout[p * Z + k] + 128) >> b & 1) pout[k][b][p >> 6] |= 1ull << (p & 63);
}
// way 0: f32 weights w (model.bin's order), rows; 1: int8 columns of what fired; 2: popcounts over the planes
static void encode(const float *w, const uint64_t *bitsin, const int *on, int non, int way, float *z) {
  float v[H] = {0}, y[Z] = {0}, vote[Z] = {0}, drive[H]; int32_t idrive[H]; uint64_t fired[HW] = {0}; int list[H], n_list = 0;
  const float *bias = W + H * STRIDE + Z * H;
  if (way == 0) for (int h = 0; h < H; h++) { float s = 0; for (int i = 0; i < non; i++) s += w[h * STRIDE + on[i]]; drive[h] = s; }
  else if (way == 1) { int16_t a[H] = {0}; for (int i = 0; i < non; i++) { const int8_t *col = qin + on[i] * H; for (int h = 0; h < H; h++) a[h] += col[h]; } for (int h = 0; h < H; h++) idrive[h] = a[h]; }
  else { int n1 = 0; for (int i = 0; i < INW; i++) n1 += __builtin_popcountll(bitsin[i]);
    for (int h = 0; h < H; h++) { int s = 0; for (int b = 0; b < 8; b++) { int c = 0; for (int i = 0; i < INW; i++) c += __builtin_popcountll(bitsin[i] & pin[h][b][i]); s += c << b; } idrive[h] = s - 128 * n1; } }
  for (int st = 0; st < STEPS; st++) {
    float input[H];
    if (way == 0) for (int h = 0; h < H; h++) { float s = drive[h]; for (int i = 0; i < n_list; i++) s += w[h * STRIDE + IN + list[i]]; input[h] = s; }
    else if (way == 1) { int16_t a[H] = {0}; for (int i = 0; i < n_list; i++) { const int8_t *col = qrec + list[i] * H; for (int h = 0; h < H; h++) a[h] += col[h]; }
      for (int h = 0; h < H; h++) input[h] = (float)(idrive[h] + a[h]) * scale_h[h]; }
    else for (int h = 0; h < H; h++) { int s = 0; for (int b = 0; b < 8; b++) { int c = 0; for (int i = 0; i < HW; i++) c += __builtin_popcountll(fired[i] & prec[h][b][i]); s += c << b; }
      input[h] = (float)(idrive[h] + s - 128 * n_list) * scale_h[h]; }
    n_list = 0; memset(fired, 0, sizeof fired);
    for (int h = 0; h < H; h++) { float x = 0.9f * v[h] + input[h]; int f = x >= 1.0f; v[h] = x - (float)f; list[n_list] = h; n_list += f; fired[h >> 6] |= (uint64_t)f << (h & 63); }
    if (way == 0) for (int k = 0; k < Z; k++) { float s = 0; for (int i = 0; i < n_list; i++) s += w[H * STRIDE + k * H + list[i]]; y[k] = 0.9f * y[k] + s + bias[k]; }
    else if (way == 1) { int16_t a[Z] = {0}; for (int i = 0; i < n_list; i++) { const int8_t *col = qout + list[i] * Z; for (int k = 0; k < Z; k++) a[k] += col[k]; }
      for (int k = 0; k < Z; k++) y[k] = 0.9f * y[k] + (float)a[k] * scale_z[k] + bias[k]; }
    else for (int k = 0; k < Z; k++) { int s = 0; for (int b = 0; b < 8; b++) { int c = 0; for (int i = 0; i < HW; i++) c += __builtin_popcountll(fired[i] & pout[k][b][i]); s += c << b; }
      y[k] = 0.9f * y[k] + (float)(s - 128 * n_list) * scale_z[k] + bias[k]; }
    for (int k = 0; k < Z; k++) vote[k] += y[k];
  }
  for (int k = 0; k < Z; k++) z[k] = vote[k] / 8.0f;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb"); fread(W, 4, 298816, f); fclose(f);
  f = fopen(argv[2], "rb"); unsigned head[8]; fread(head, 4, 8, f); int records = head[2], rec = head[6], views = records / 5;
  unsigned char *all = malloc((size_t)records * rec); fread(all, rec, records, f); fclose(f);
  int *on = malloc((size_t)views * 160 * sizeof(int)), *non = malloc(views * sizeof(int)); uint64_t (*bitsin)[INW] = calloc(views, sizeof *bitsin);
  for (int i = 0; i < views; i++) { const unsigned char *s = all + (size_t)(i * 5) * rec + 12; int m = 0;
    for (int c = 0; c < IN; c++) if (s[c >> 3] >> (c & 7) & 1) { on[i * 160 + m++] = c; bitsin[i][c >> 6] |= 1ull << (c & 63); } non[i] = m; }
  qin = aligned_alloc(64, IN * H); qrec = aligned_alloc(64, H * H); qout = aligned_alloc(64, H * Z);
  pin = aligned_alloc(64, sizeof(uint64_t[8][INW]) * H); prec = aligned_alloc(64, sizeof(uint64_t[8][HW]) * H); pout = aligned_alloc(64, sizeof(uint64_t[8][HW]) * Z);
  float (*ref)[Z] = malloc(sizeof(float[Z]) * views); double norm = 0, place = 0;
  for (int i = 0; i < views; i++) { encode(W, 0, on + i * 160, non[i], 0, ref[i]); for (int k = 0; k < Z; k++) { norm += ref[i][k] * ref[i][k]; if (k < 16) place += ref[i][k] * ref[i][k]; } }
  printf("%d views; a latent's length as trained %.3f (its first 16: %.3f)\n", views, sqrt(norm / views), sqrt(place / views));
  int tries[6] = { 8, 6, 5, 4, 3, 1 };
  for (int t = 0; t < 6; t++) { int bits = tries[t]; quantize(bits); double err = 0, e16 = 0; float z[Z];
    for (int i = 0; i < views; i++) { encode(Q, 0, on + i * 160, non[i], 0, z); for (int k = 0; k < Z; k++) { double d = z[k] - ref[i][k]; err += d * d; if (k < 16) e16 += d * d; } }
    printf("weights of %d bits: a latent moves by %.3f (its first 16 by %.3f)\n", bits, sqrt(err / views), sqrt(e16 / views)); }
  quantize(8);
  const char *name[3] = { "f32 rows of what fired (as a check)", "int8 columns of what fired, added", "popcounts over 8 bit planes" };
  for (int way = 0; way < 3; way++) { double best = 1e9, sum = 0, apart = 0; float z[Z];
    for (int rep = 0; rep < 7; rep++) { double t = now(); sum = 0; for (int i = 0; i < views; i++) { encode(Q, bitsin[i], on + i * 160, non[i], way, z); sum += z[i & 63]; } t = now() - t; if (t < best) best = t; }
    float z0[Z]; for (int i = 0; i < 200; i++) { encode(Q, bitsin[i], on + i * 160, non[i], 0, z0); encode(Q, bitsin[i], on + i * 160, non[i], way, z); for (int k = 0; k < Z; k++) apart = fmax(apart, fabs(z[k] - z0[k])); }
    printf("%-38s %7.2f microseconds a view  (from the f32 of the same weights at most %g; check %.4f)\n", name[way], best / views * 1e6, apart, sum); }
  if (argc > 4) { quantize(atoi(argv[3])); f = fopen(argv[4], "wb"); fwrite(Q, 4, 298816, f); fclose(f); }
  return 0;
}
