// Eight worlds of worlds_at_once.ent, each of a seed of its own: stepped
// one after another, then eight more of the same seeds each on a thread
// of the host's, at the same time. A world's checksum is its seed's
// either way.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
void *robots_create(int64_t seed);
void robots_step(void *, int);
uint64_t robots_check(void *);
void robots_destroy(void *);
enum { WORLDS = 8, STEPS = 40 };
static void *run(void *world) {
  // (A step at a time, as a host that looks at each does.)
  for (int i = 0; i < STEPS; ++i)
    robots_step(world, 1);
  return 0;
}
int main(void) {
  uint64_t alone[WORLDS], together[WORLDS];
  void *worlds[WORLDS];
  for (int i = 0; i < WORLDS; ++i) {
    worlds[i] = robots_create(i + 1);
    run(worlds[i]);
    alone[i] = robots_check(worlds[i]);
    robots_destroy(worlds[i]);
  }
  pthread_t threads[WORLDS];
  for (int i = 0; i < WORLDS; ++i)
    worlds[i] = robots_create(i + 1);
  for (int i = 0; i < WORLDS; ++i)
    pthread_create(&threads[i], 0, run, worlds[i]);
  for (int i = 0; i < WORLDS; ++i)
    pthread_join(threads[i], 0);
  int same = 0, apart = 0;
  for (int i = 0; i < WORLDS; ++i) {
    together[i] = robots_check(worlds[i]);
    robots_destroy(worlds[i]);
    same += together[i] == alone[i];
    apart += i > 0 && alone[i] != alone[0];
  }
  printf("seed 1: %016llx\n", (unsigned long long)alone[0]);
  printf("at the same time: %d of %d the same\n", same, WORLDS);
  printf("other seeds: %d of %d others\n", apart, WORLDS - 1);
  return same != WORLDS;
}
