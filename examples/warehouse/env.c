// The warehouse of hall.ent (by env.ent) as a library for a host
// (hall_env.py): worlds
// made of a seed, stepped one at a time or many at once on threads, a
// robot's fields as arrays to read and, of `order`, to write.
//
//   tools/ent build --shared examples/warehouse/env.ent -o libhall.so
//
// (Next to env.ent and of its name, this file is built with it.)
#include "ent_world.h"

#include <pthread.h>
#include <stdatomic.h>

// A hall of so many robots (1 to 131,072); ring and patience as hall.ent
// has them where they are 0 or less.
void *hall_create(int32_t robots, int64_t seed, int32_t ring,
                  int32_t patience) {
  ent_world *w = ent_world_create();
  if (!w)
    return 0;
  ent_hall_world_init(w);
  if (robots < 1)
    robots = 1;
  if (robots > ENT_hall_Robot_archetype_CAPACITY)
    robots = ENT_hall_Robot_archetype_CAPACITY;
  *ent_hall_Hall_robots(w) = robots;
  *ent_hall_Hall_seed(w) = seed;
  if (ring > 0)
    *ent_hall_Hall_ring(w) = ring;
  if (patience > 0)
    *ent_hall_Hall_patience(w) = patience;
  ent_hall_make(w);
  return w;
}

void hall_destroy(void *w) { ent_world_destroy((ent_world *)w); }

void hall_step(void *w, int32_t frames) {
  for (int32_t i = 0; i < frames; ++i)
    ent_hall_frame((ent_world *)w);
}

// Many worlds, each so many frames on, on so many threads: a world is
// one thread's for all its frames, and says what it says alone.
typedef struct {
  void **worlds;
  int32_t count, frames;
  atomic_int next;
} hall_many;

static void *hall_worker(void *given) {
  hall_many *many = given;
  for (;;) {
    int i = atomic_fetch_add(&many->next, 1);
    if (i >= many->count)
      return 0;
    hall_step(many->worlds[i], many->frames);
  }
}

void hall_step_many(void **worlds, int32_t count, int32_t frames,
                    int32_t threads) {
  hall_many many = {worlds, count, frames, 0};
  if (threads > count)
    threads = count;
  if (threads > 256)
    threads = 256;
  pthread_t ids[256];
  int started = 0;
  for (int t = 1; t < threads; ++t)
    if (pthread_create(&ids[started], 0, hall_worker, &many) == 0)
      ++started;
  hall_worker(&many);
  for (int t = 0; t < started; ++t)
    pthread_join(ids[t], 0);
}

// A field of the robots, a row a robot in the order of their numbers:
// 0 x, 1 y, 2 tx, 3 ty, 4 task, 5 wait, 6 battery, 7 jobs, 8 idle,
// 9 heading, 10 order.
int32_t *hall_column(void *world, int32_t which) {
  ent_world *w = world;
  switch (which) {
  case 0: return ent_hall_Robot_archetype_hall_Robot_x(w);
  case 1: return ent_hall_Robot_archetype_hall_Robot_y(w);
  case 2: return ent_hall_Robot_archetype_hall_Robot_tx(w);
  case 3: return ent_hall_Robot_archetype_hall_Robot_ty(w);
  case 4: return ent_hall_Robot_archetype_hall_Robot_task(w);
  case 5: return ent_hall_Robot_archetype_hall_Robot_wait(w);
  case 6: return ent_hall_Robot_archetype_hall_Robot_battery(w);
  case 7: return ent_hall_Robot_archetype_hall_Robot_jobs(w);
  case 8: return ent_hall_Robot_archetype_hall_Robot_idle(w);
  case 9: return ent_hall_Robot_archetype_hall_Robot_heading(w);
  case 10: return ent_hall_Robot_archetype_hall_Robot_order(w);
  }
  return 0;
}

// A number of the world: 0 robots, 1 aisles, 2 rows, 3 the frame,
// 4 fetched, 5 brought, 6 charged, 7 moves, 8 broke down, 9 stuck now,
// 10 the first frame any was stuck (-1: none), 11 ring, 12 patience,
// 13 seed.
int64_t hall_number(void *world, int32_t which) {
  ent_world *w = world;
  switch (which) {
  case 0: return ent_hall_Robot_archetype_count(w);
  case 1: return *ent_hall_Hall_aisles(w);
  case 2: return *ent_hall_Hall_rows(w);
  case 3: return *ent_hall_Clock_tick(w);
  case 4: return *ent_hall_Tally_picked(w);
  case 5: return *ent_hall_Tally_brought(w);
  case 6: return *ent_hall_Tally_charged(w);
  case 7: return *ent_hall_Tally_moves(w);
  case 8: return *ent_hall_Tally_broke(w);
  case 9: return *ent_hall_Frame_stuck(w);
  case 10: return *ent_hall_Frame_since(w);
  case 11: return *ent_hall_Hall_ring(w);
  case 12: return *ent_hall_Hall_patience(w);
  case 13: return *ent_hall_Hall_seed(w);
  }
  return 0;
}

uint64_t hall_hash(void *w) { return *ent_hall_Frame_hash((ent_world *)w); }
uint64_t hall_digest(void *w) { return *ent_hall_Frame_digest((ent_world *)w); }

// The world to a file and back (as warehouse.ent's keep= and from=: a
// file of the one is the other's).
bool hall_save(void *w, const char *path) {
  return ent_world_save((ent_world *)w, path);
}
bool hall_load(void *w, const char *path) {
  return ent_world_load((ent_world *)w, path);
}
