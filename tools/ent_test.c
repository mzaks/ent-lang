// Linked only by ent test. Each process runs one case. A completion record
// distinguishes success from a premature exit, even one with status zero.
#include "ent_extern.h"

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static int checked;

int32_t ent___test_select(void) {
  const char *id = getenv("ENT_TEST_CASE");
  if (!id)
    exit(2);
  return atoi(id);
}

static void record(int32_t line, int32_t column, const char *detail, ...) {
  const char *path = getenv("ENT_TEST_RESULT");
  FILE *out = path ? fopen(path, "w") : NULL;
  if (!out)
    exit(2);
  fprintf(out, "%d %d\n", line, column);
  if (detail) {
    va_list args;
    va_start(args, detail);
    vfprintf(out, detail, args);
    va_end(args);
  }
  if (fclose(out))
    exit(2);
  if (line || !checked)
    exit(1);
}

void ent___test_assert(int32_t line, int32_t column, bool ok) {
  checked = 1;
  if (!ok)
    record(line, column, NULL);
}

void ent___test_found(int32_t line, int32_t column, bool ok) {
  checked = 1;
  if (!ok)
    record(line, column, "required entity field was unavailable");
}

// Comparison codes emitted by Parser::parseAssert.
static const char *const prefix[] = {"", "!= ", "< ", "<= ", "> ", ">= "};

void ent___test_integer(int32_t line, int32_t column, bool ok, int64_t actual,
                        int64_t expected, int32_t kind, int32_t comparison) {
  checked = 1;
  if (ok)
    return;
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
  if (!ok)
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
}

void ent___test_finish(void) { record(0, checked, NULL); }
