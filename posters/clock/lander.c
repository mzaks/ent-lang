// What the host may call. ent_world.h is made from lander.ent for each
// build, and this file is built with it, being next to it and of its name.
#include "ent_world.h"

#define SHIP(field) ent_Ship_archetype_Ship_##field

void *lander_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_world_init(w); // what `world { .. }` says
  return w;
}
void lander_step(void *w) { ent_step(w); }
void lander_free(void *w) { ent_world_destroy(w); }

float *lander_height(void *w) { return SHIP(height)(w); }
float *lander_speed(void *w) { return SHIP(speed)(w); }
float *lander_engine(void *w) { return SHIP(engine)(w); }

bool lander_save(void *w, const char *path) { return ent_world_save(w, path); }
bool lander_load(void *w, const char *path) { return ent_world_load(w, path); }
