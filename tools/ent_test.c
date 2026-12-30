// Linked only by ent test. Each process runs one case. A completion record
// distinguishes success from a premature exit, even one with status zero.

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef ENT_TEST_DEBUG
#include "ent_debug.h"
#else
#include "ent_extern.h"
#define debug_pause(line, column, failed) ((void)0)
#endif

static int checked;

// Each test process has a fixed selector, including during world
// initialization before __test_select runs. Zero means the baseline.
static int32_t active_mutation;
static unsigned char *covered;
static int32_t site_count;
static unsigned char *line_hits;
static int32_t line_count;

__attribute__((constructor)) static void select_mutation(void) {
  const char *id = getenv("ENT_TEST_MUTATION");
  if (id)
    active_mutation = atoi(id);
  const char *lines = getenv("ENT_LINE_COUNT");
  if (lines) {
    line_count = atoi(lines);
    if (line_count <= 0 || !(line_hits = calloc((size_t)line_count, 1)))
      exit(2);
  }
  const char *count = getenv("ENT_TEST_COVERAGE");
  if (count && !active_mutation) {
    site_count = atoi(count);
    if (site_count <= 0 || !(covered = calloc((size_t)site_count, 1)))
      exit(2);
  }
}

// Repeated probes always return the same selector. Recording a hit is
// idempotent and only enabled for the serial mutation baseline.
ENT_SAME_RESULT int32_t ent___test_mutation(int32_t site) {
  if (covered) {
    if (site < 1 || site > site_count)
      exit(2);
    covered[site - 1] = 1;
  }
  return active_mutation;
}

ENT_SAME_RESULT int32_t ent___test_cover(int32_t site) {
  if (site <= 0 || site > line_count)
    exit(2);
  __atomic_store_n(&line_hits[site - 1], 1, __ATOMIC_RELAXED);
  return 0;
}

int32_t ent___test_select(void) {
#ifdef ENT_TEST_DEBUG
  // Leave commands for later isolated test processes in the input pipe.
  setvbuf(stdin, NULL, _IONBF, 0);
  const char *step = getenv("ENT_DEBUG_STEP");
  debug_into = step && !strcmp(step, "into");
#endif
  const char *id = getenv("ENT_TEST_CASE");
  if (!id)
    exit(2);
  return atoi(id);
}

static void record_lines(void) {
  const char *hits = getenv("ENT_LINE_HITS");
  if (line_hits && hits && !getenv("ENT_TEST_CANDIDATE")) {
    FILE *stream = fopen(hits, "a");
    if (!stream)
      exit(2);
    for (int32_t i = 0; i < line_count; ++i)
      if (__atomic_load_n(&line_hits[i], __ATOMIC_RELAXED))
        fprintf(stream, " %" PRId32, i + 1);
    fputc('\n', stream);
    if (fclose(stream))
      exit(2);
  }
}

static FILE *open_result(void) {
  const char *path = getenv("ENT_TEST_RESULT");
  FILE *out = path ? fopen(path, "w") : NULL;
  if (!out)
    exit(2);
  return out;
}

// The program under test stops itself (ent_stop in devices/memory.c: an
// `assert` of a system, no room for another row, ...): why, so that the
// runner knows the same stop again when it looks for simpler inputs.
extern void (*ent_on_stop)(const char *message);

static void record_stop(const char *message) {
  record_lines();
  FILE *out = open_result();
  fprintf(out, "stop\n%s\n", message);
  if (fclose(out))
    exit(2);
#ifdef ENT_TEST_DEBUG
  debug_broken();
#endif
}

__attribute__((constructor)) static void hear_of_stops(void) {
  ent_on_stop = record_stop;
}

static void record(int32_t line, int32_t column, const char *detail, ...) {
  record_lines();
  FILE *out = open_result();
  fprintf(out, "%d %d\n", line, column);
  if (covered && !line && checked) {
    fputs("coverage", out);
    for (int32_t i = 0; i < site_count; i++)
      if (covered[i])
        fprintf(out, " %" PRId32, i + 1);
    fputc('\n', out);
  }
  if (detail) {
    va_list args;
    va_start(args, detail);
    vfprintf(out, detail, args);
    va_end(args);
  }
  if (fclose(out))
    exit(2);
  if (line)
    debug_pause(line, column, NULL);
  if (line || !checked)
    exit(1);
}

// Each case has a separate SplitMix64 stream. Drawing another value in
// one case never changes the stream for a later case.
static uint64_t state, trial;
static FILE *inputs, *candidate;

static uint64_t draw(void) {
  uint64_t x = (state += UINT64_C(0x9e3779b97f4a7c15));
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}

static void start_inputs(void) {
  if (inputs)
    return;
  const char *path = getenv("ENT_TEST_INPUTS");
  const char *seed = getenv("ENT_TEST_SEED");
  const char *number = getenv("ENT_TEST_TRIAL");
  if (!path || !seed || !number || !(inputs = fopen(path, "w")))
    exit(2);
  const char *replay = getenv("ENT_TEST_CANDIDATE");
  if (replay && !(candidate = fopen(replay, "r")))
    exit(2);
  trial = strtoull(number, NULL, 10);
  state = trial;
  state = draw() ^ strtoull(seed, NULL, 10);
}

static void input(const char *format, ...) {
  va_list args;
  va_start(args, format);
  int result = vfprintf(inputs, format, args);
  va_end(args);
  if (result < 0 || fflush(inputs))
    exit(2);
}

// A smaller population can omit draws. Skip the corresponding entries
// rather than passing a deleted member's input to the next generator.
static void seek_draw(int32_t line, int32_t column) {
  int32_t row, col;
  while (fscanf(candidate, "%" SCNd32 ":%" SCNd32, &row, &col) == 2) {
    if (row == line && col == column)
      return;
    if (fscanf(candidate, "%*s") == EOF)
      break;
  }
  exit(2);
}

bool ent___test_any_bool(int32_t line, int32_t column) {
  start_inputs();
  bool value = trial == 1 ? false : trial == 2 ? true : (draw() & 1);
  if (candidate) {
    seek_draw(line, column);
    int bit;
    if (fscanf(candidate, "%d", &bit) != 1)
      exit(2);
    value = bit != 0;
  }
  input("bool %s 0 1 %d:%d\n", value ? "true" : "false", line, column);
  return value;
}

int64_t ent___test_any_i64(int64_t lo, int64_t hi, int32_t line, int32_t column) {
  start_inputs();
  if (lo > hi)
    record(line, column, "generator lower bound exceeds upper bound");
  int64_t value;
  // Earlier draws may have changed these bounds. Keep dependent draws
  // legal and report the value actually used, including any clamping.
  if (candidate) {
    seek_draw(line, column);
    if (fscanf(candidate, "%" SCNd64, &value) != 1)
      exit(2);
    value = value < lo ? lo : value > hi ? hi : value;
  } else if (trial == 1)
    value = lo;
  else if (trial == 2)
    value = hi;
  else if (trial == 3 && lo <= 0 && hi >= 0)
    value = 0;
  else {
    // A wrapped width of zero means every 64-bit pattern is valid.
    uint64_t width = (uint64_t)hi - (uint64_t)lo + 1;
    uint64_t x = draw();
    if (width) {
      while (x < -width % width)
        x = draw();
      x %= width;
    }
    value = (int64_t)((uint64_t)lo + x);
  }
  input("int %" PRId64 " %" PRId64 " %" PRId64 " %d:%d\n",
        value, lo, hi, line, column);
  return value;
}

int32_t ent___test_any_i32(int32_t lo, int32_t hi, int32_t line, int32_t column) {
  return (int32_t)ent___test_any_i64(lo, hi, line, column);
}

static double real_input(double lo, double hi, int32_t line, int32_t column) {
  start_inputs();
  if (!isfinite(lo) || !isfinite(hi) || lo > hi)
    record(line, column, "generator bounds must be finite and ordered");
  if (candidate) {
    seek_draw(line, column);
    double value;
    if (fscanf(candidate, "%lf", &value) != 1 || !isfinite(value))
      exit(2);
    return value < lo ? lo : value > hi ? hi : value;
  }
  if (trial == 1 || lo == hi)
    return lo;
  if (trial == 2)
    return hi;
  if (trial == 3 && lo <= 0 && hi >= 0)
    return 0;
  double t = (draw() >> 11) * 0x1p-53;
  // Avoid overflow for intervals spanning both extremes of f64.
  double x = lo < 0 && hi > 0 ? (1 - t) * lo + t * hi : lo + (hi - lo) * t;
  return x < lo ? lo : x > hi ? hi : x;
}

double ent___test_any_f64(double lo, double hi, int32_t line, int32_t column) {
  double x = real_input(lo, hi, line, column);
  input("f64 %.17g %.17g %.17g %d:%d\n", x, lo, hi, line, column);
  return x;
}

float ent___test_any_f32(float lo, float hi, int32_t line, int32_t column) {
  float x = (float)real_input(lo, hi, line, column);
  input("f32 %.9g %.9g %.9g %d:%d\n", x, lo, hi, line, column);
  return x;
}

void ent___test_assert(int32_t line, int32_t column, bool ok) {
  checked = 1;
  if (ok)
    debug_pause(line, column, "Passed check");
  else
    record(line, column, NULL);
}

void ent___test_found(int32_t line, int32_t column, bool ok) {
  checked = 1;
  if (ok)
    debug_pause(line, column, "Passed check");
  else
    record(line, column, "required entity field was unavailable");
}

// Comparison codes emitted by Parser::parseAssert.
static const char *const prefix[] = {"", "!= ", "< ", "<= ", "> ", ">= "};

void ent___test_integer(int32_t line, int32_t column, bool ok, int64_t actual,
                        int64_t expected, int32_t kind, int32_t comparison) {
  checked = 1;
  if (ok) {
    debug_pause(line, column, "Passed check");
    return;
  }
  if (kind == 2)
    record(line, column, "actual: %s\nexpected: %s%s",
           actual ? "true" : "false", prefix[comparison],
           expected ? "true" : "false");
  else if (kind == 1)
    record(line, column, "actual: %" PRIu64 "\nexpected: %s%" PRIu64,
           (uint64_t)actual, prefix[comparison], (uint64_t)expected);
  else
    record(line, column, "actual: %" PRId64 "\nexpected: %s%" PRId64,
           actual, prefix[comparison], expected);
}

void ent___test_float(int32_t line, int32_t column, bool ok, double actual,
                      double expected, int32_t comparison) {
  checked = 1;
  if (ok)
    debug_pause(line, column, "Passed check");
  else
    record(line, column, "actual: %.17g\nexpected: %s%.17g", actual,
           prefix[comparison], expected);
}

void ent___test_near(int32_t line, int32_t column, double actual,
                     double expected, double tolerance) {
  checked = 1;
  if (!isfinite(tolerance) || tolerance < 0)
    record(line, column, "expected a finite nonnegative tolerance, got %.17g",
           tolerance);
  double difference = fabs(actual - expected);
  if (!(difference <= tolerance))
    record(line, column, "actual: %.17g\nexpected: %.17g\ndifference: %.17g"
                         "\ntolerance: %.17g",
           actual, expected, difference, tolerance);
  else
    debug_pause(line, column, "Passed check");
}

void ent___test_finish(void) { record(0, checked, NULL); }
