// A relation's table put in order by devices/edges.c round after round, as
// the generated sort does it, where the table has little room and where it
// has plenty (see test/Integration/edges_room.test). The order is held
// against a sort of all edges, every round; what is counted is how many
// changes were mended in place and how often the runs were given room.
#include "../../../devices/edges.c"
#include <stddef.h>
#include <stdio.h>

enum { KEYS = 500, EDGES = 2000, MOST = 4000, CHANGED = 5 };

typedef struct {
  int64_t count, mends[7];
  uint32_t sorted[KEYS + 1], ends[KEYS], source[MOST], target[MOST];
  uint8_t dead[MOST];
} World;

typedef struct {
  uint32_t source, target;
} Edge;

static World w;
static Edge want[MOST], next[MOST];

// Every live edge by its source, those of one source as they were.
static void sort_anew(void) {
  int64_t n = 0;
  for (uint32_t k = 0; k < KEYS; k++) {
    w.sorted[k] = n;
    for (int64_t i = 0; i < w.count; i++)
      if (!w.dead[i] && w.source[i] == k)
        next[n++] = (Edge){w.source[i], w.target[i]};
  }
  w.sorted[KEYS] = n;
  for (int64_t i = 0; i < n; i++) {
    w.source[i] = next[i].source;
    w.target[i] = next[i].target;
    w.dead[i] = 0;
  }
  w.count = n;
}

static void run(const char *name, int64_t capacity, int rounds) {
  memset(&w, 0, sizeof w);
  int64_t spec[SPEC_FIELD0] = {0};
  spec[SPEC_KEYS] = KEYS;
  spec[SPEC_CAPACITY] = capacity;
  spec[SPEC_OFFSET_BYTES] = spec[SPEC_ID_BYTES] = 4;
  spec[SPEC_KEY_MASK] = 0xffffffff;
  spec[SPEC_COUNT] = offsetof(World, count);
  spec[SPEC_SORTED] = offsetof(World, sorted);
  spec[SPEC_ENDS] = offsetof(World, ends);
  spec[SPEC_SOURCE] = offsetof(World, source);
  spec[SPEC_TARGET] = offsetof(World, target);
  spec[SPEC_DEAD] = offsetof(World, dead);
  spec[SPEC_MENDS] = offsetof(World, mends);
  uint32_t random = 7, number = 0;
  int mended = 0, given = 0, wrong = 0;
  int64_t had = 0;
  for (int round = 0; round < rounds; round++) {
    int changes = round ? CHANGED : EDGES;
    for (int c = 0; c < changes; c++) {
      random = random * 1103515245 + 12345;
      if (round) { // One edge goes, of the table and of the list.
        int64_t gone = (random >> 8) % had, at = -1;
        for (int64_t i = 0; i < w.count; i++)
          if (!w.dead[i] && w.target[i] == want[gone].target)
            at = i;
        w.dead[at] = 1;
        memmove(want + gone, want + gone + 1, (--had - gone) * sizeof(Edge));
      }
      Edge e = {(random >> 16) % KEYS, number++};
      w.source[w.count] = e.source;
      w.target[w.count] = e.target;
      w.dead[w.count++] = 0;
      want[had++] = e;
      if (w.count == capacity) {
        // (Full: as the generated connect does.)
        ent_edges_squeeze((char *)&w, spec);
      }
    }
    if (ent_edges_mend((char *)&w, spec)) {
      sort_anew();
      ent_edges_spread((char *)&w, spec);
      given += w.mends[MENDS_HELD] == 1;
    } else
      mended++;
    for (uint32_t k = 0; k < KEYS; k++) {
      uint32_t at = w.sorted[k];
      for (int64_t i = 0; i < had; i++)
        if (want[i].source == k)
          wrong += at >= w.ends[k] || w.target[at++] != want[i].target;
      wrong += at != w.ends[k];
    }
  }
  printf("%s: %d rounds, mended %d, room given %d, wrong %d\n", name, rounds,
         mended, given, wrong);
}

int main(void) {
  run("nearly full", EDGES + 12, 1000);
  run("some room", EDGES + EDGES / 10, 1000);
  run("plenty", 2 * EDGES, 1000);
  return 0;
}
