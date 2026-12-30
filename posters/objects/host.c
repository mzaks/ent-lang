// What the page (objects.js) may call. ent_world.h is made from pool.ent
// for each build.
#include "ent_world.h"

void *pool_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_begin(w);
  return w;
}
void pool_frame(void *w) { ent_frame(w); }
void pool_free(void *w) { ent_world_destroy(w); }

// From the next frame on, animal `who` swims or not, and flies or not.
void pool_wish(void *w, int who, int swims, int flies) {
  *ent_Wish_who(w) = who;
  *ent_Wish_swims(w) = swims != 0;
  *ent_Wish_flies(w) = flies != 0;
}

float *pool_x(void *w) { return ent_Card_archetype_Card_x(w); }
float *pool_left(void *w) { return ent_Card_archetype_Card_left(w); }
bool *pool_swims(void *w) { return ent_Card_archetype_Card_swims(w); }
bool *pool_flies(void *w) { return ent_Card_archetype_Card_flies(w); }
