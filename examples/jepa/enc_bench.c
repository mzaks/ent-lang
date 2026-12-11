// The spiking encoder against the same network without spikes, on one
// core: the time to encode a view (8 steps from rest), each written the
// way that suits it, and each also written densely as the GPU kernel is.
//   clang -O3 -march=native enc_bench.c -o enc_bench -lm
//   ./enc_bench talk/data/encoder.bin talk/data/encoder_ann.bin pacman.bin [view0.txt]
//
// 2026-12-11, one core of the HX 370, 20000 views of the recording, seed
// 1's models: spikes, what fired alone 4.7 microseconds a view (0.31 of
// the neurons fire a step), densely 11.7; levels, what is not nought
// alone 7.5 (0.50 are not), densely 11.7.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
enum { IN = 847, H = 256, Z = 64, STRIDE = 1103, STEPS = 8 };
typedef struct { float *win, *wrec, *out, *bias; } Net; // transposed: a column of the weights a row here
static Net load(const char *path) {
  float *w = malloc(298816 * 4); FILE *f = fopen(path, "rb");
  if (!f || fread(w, 4, 298816, f) != 298816) { fprintf(stderr, "%s?\n", path); exit(1); } fclose(f);
  Net n = { aligned_alloc(64, IN * H * 4), aligned_alloc(64, H * H * 4), aligned_alloc(64, H * Z * 4), malloc(Z * 4) };
  for (int h = 0; h < H; h++) { for (int c = 0; c < IN; c++) n.win[c * H + h] = w[h * STRIDE + c];
    for (int p = 0; p < H; p++) n.wrec[p * H + h] = w[h * STRIDE + IN + p]; }
  for (int k = 0; k < Z; k++) { for (int p = 0; p < H; p++) n.out[p * Z + k] = w[H * STRIDE + k * H + p]; n.bias[k] = w[H * STRIDE + Z * H + k]; }
  free(w); return n;
}
static long sent, could;   // what a neuron passed on that was not nought, of all
// kind 0 spikes, 1 levels; skip: what is nought is left out
static void encode(const Net *n, const int *on, int non, int kind, int skip, float *z) {
  float drive[H] = {0}, v[H] = {0}, f[H] = {0}, input[H], y[Z] = {0}, vote[Z] = {0};
  for (int i = 0; i < non; i++) { const float *col = n->win + on[i] * H; for (int h = 0; h < H; h++) drive[h] += col[h]; }
  int list[H], n_list = 0;   // the neurons that passed something on in the step before
  for (int s = 0; s < STEPS; s++) {
    memcpy(input, drive, sizeof input);
    if (skip) for (int i = 0; i < n_list; i++) {
      int p = list[i]; const float *col = n->wrec + p * H;
      if (kind == 0) for (int h = 0; h < H; h++) input[h] += col[h];
      else { float a = f[p]; for (int h = 0; h < H; h++) input[h] += col[h] * a; }
    } else if (s > 0) for (int p = 0; p < H; p++) {
      float a = f[p]; const float *col = n->wrec + p * H;
      for (int h = 0; h < H; h++) input[h] += col[h] * a;
    }
    for (int h = 0; h < H; h++) {
      float x = 0.9f * v[h] + input[h];
      if (kind == 0) { float fi = x >= 1.0f ? 1.0f : 0.0f; f[h] = fi; v[h] = x - fi; }
      else { f[h] = x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x; v[h] = x; }
    }
    n_list = 0;
    for (int p = 0; p < H; p++) { list[n_list] = p; n_list += f[p] != 0.0f; }   // no branch
    sent += n_list; could += H;
    for (int k = 0; k < Z; k++) y[k] = 0.9f * y[k] + n->bias[k];
    if (skip) for (int i = 0; i < n_list; i++) {
      int p = list[i]; const float *col = n->out + p * Z;
      if (kind == 0) for (int k = 0; k < Z; k++) y[k] += col[k];
      else { float a = f[p]; for (int k = 0; k < Z; k++) y[k] += col[k] * a; }
    } else for (int p = 0; p < H; p++) {
      float a = f[p]; const float *col = n->out + p * Z;
      for (int k = 0; k < Z; k++) y[k] += col[k] * a;
    }
    for (int k = 0; k < Z; k++) vote[k] += y[k];
  }
  for (int k = 0; k < Z; k++) z[k] = vote[k] / 8.0f;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  Net net[2] = { load(argv[1]), load(argv[2]) };
  FILE *f = fopen(argv[3], "rb"); unsigned head[8]; fread(head, 4, 8, f);
  int records = head[2], rec = head[6], views = records / 5;
  unsigned char *all = malloc((size_t)records * rec); fread(all, rec, records, f); fclose(f);
  int *on = malloc((size_t)views * 160 * sizeof(int)), *non = malloc(views * sizeof(int)); long lit = 0;
  for (int i = 0; i < views; i++) { const unsigned char *s = all + (size_t)(i * 5) * rec + 12; int m = 0;
    for (int c = 0; c < IN; c++) if (s[c >> 3] >> (c & 7) & 1) on[i * 160 + m++] = c; non[i] = m; lit += m; }
  printf("%d views of %s, %.1f of 847 inputs on in one\n", views, argv[3], (double)lit / views);
  if (argc > 4) { int v0[IN], m = 0, b; FILE *g = fopen(argv[4], "r"); for (int c = 0; c < IN; c++) { fscanf(g, "%d", &b); if (b) v0[m++] = c; }
    for (int kind = 0; kind < 2; kind++) { float z[Z]; encode(&net[kind], v0, m, kind, 1, z); printf("view0 kind %d:", kind); for (int k = 0; k < 4; k++) printf(" %.6f", z[k]); printf("\n"); } }
  const char *name[4] = { "spikes, what fired alone, added", "spikes, densely (as the GPU kernel)", "levels, what is not nought alone", "levels, densely" };
  { double best = 1e9, sum = 0; for (int rep = 0; rep < 7; rep++) { double t = now(); sum = 0;
      for (int i = 0; i < views; i++) { float drive[H] = {0}; const int *o = on + i * 160;
        for (int j = 0; j < non[i]; j++) { const float *col = net[0].win + o[j] * H; for (int h = 0; h < H; h++) drive[h] += col[h]; } sum += drive[i & 255]; }
      t = now() - t; if (t < best) best = t; }
    printf("%-38s %7.2f microseconds a view  (in each of the four below; check %.3f)\n", "the inputs' part alone", best / views * 1e6, sum); }
  float (*keep)[Z] = malloc(sizeof(float[Z]) * 4);
  for (int way = 0; way < 4; way++) {
    int kind = way / 2, skip = way % 2 == 0; double best = 1e9, sum = 0; float z[Z];
    for (int rep = 0; rep < 7; rep++) { sent = could = 0; double t = now(); sum = 0;
      for (int i = 0; i < views; i++) { encode(&net[kind], on + i * 160, non[i], kind, skip, z); sum += z[i & 63]; }
      t = now() - t; if (t < best) best = t; }
    encode(&net[kind], on, non[0], kind, skip, keep[way]);
    printf("%-38s %7.2f microseconds a view  (passed on, not nought: %.3f; check %.6f)\n", name[way], best / views * 1e6, (double)sent / could, sum);
  }
  double d0 = 0, d1 = 0; for (int k = 0; k < Z; k++) { d0 = fmax(d0, fabs(keep[0][k] - keep[1][k])); d1 = fmax(d1, fabs(keep[2][k] - keep[3][k])); }
  printf("first view, the two ways apart at most: spikes %g, levels %g\n", d0, d1);
  return 0;
}
