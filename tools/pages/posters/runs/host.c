// What a host such as Python may call. ent_world.h is made from rain.ent
// for each build.
#include "ent_world.h"

void *rain_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_world_init(w); // what `world { .. }` says
  return w;
}
void rain_step(void *w) { ent_step(w); }
void rain_free(void *w) { ent_world_destroy(w); }

float *rain_height(void *w) { return ent_Drop_Speed_Drop_y(w); }
long long rain_print(void *w) { ent_look(w); return *ent_Sky_print(w); }
