// The world of worlds_at_once.ent for a host: made of a seed, stepped,
// and its checksum.
#include "ent_world.h"
void *robots_create(int64_t seed) {
  ent_world *w = ent_world_create();
  if (!w)
    return 0;
  ent_world_init(w);
  *ent_Sim_seed(w) = seed;
  ent_create(w);
  return w;
}
void robots_step(void *w, int n) {
  for (int i = 0; i < n; ++i)
    ent_step((ent_world *)w);
}
uint64_t robots_check(void *w) {
  ent_checksum((ent_world *)w);
  return *ent_Sim_check((ent_world *)w);
}
void robots_destroy(void *w) { ent_world_destroy((ent_world *)w); }
