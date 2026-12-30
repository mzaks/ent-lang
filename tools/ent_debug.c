// Linked only by ent run --debug. The test runner includes the same inspector.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#define ENT_PROGRAM_DEBUG
#include "ent_debug.h"

extern void (*ent_on_stop)(const char *message);

// (ent_stop has said why.)
static void debug_on_stop(const char *message) {
  (void)message;
  debug_broken();
}

__attribute__((constructor)) static void debug_hear_of_stops(void) {
  ent_on_stop = debug_on_stop;
}
