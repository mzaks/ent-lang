// What the page may call (back.js). The compiler makes ent_world.h of
// moths.ent. Both are built for the web:
//
//   tools/ent build --shared --web moths.ent page.c -o moths.mjs
#include "ent_world.h"

void *moths_new(void) {
  ent_world *w = ent_world_create();
  if (!w) return w;
  ent_world_init(w);
  return w;
}
void moths_done(void *w) { ent_world_destroy(w); }
void moths_step(void *w) { ent_step(w); }
void moths_lamp(void *w, float x, float y) { *ent_Lamp_x(w) = x; *ent_Lamp_y(w) = y; }
float moths_lamp_x(void *w) { return *ent_Lamp_x(w); }
float moths_lamp_y(void *w) { return *ent_Lamp_y(w); }
int32_t moths_tick(void *w) { return *ent_Night_tick(w); }
int32_t moths_sum(void *w, int32_t half) { return (int32_t)(*ent_Night_sum(w) >> (half ? 32 : 0)); }
float *moths_x(void *w) { return ent_Moth_archetype_Moth_x(w); }
float *moths_y(void *w) { return ent_Moth_archetype_Moth_y(w); }

// The world of a tick, in a file of its own.
static const char *file(int32_t tick) {
  static char name[32];
  snprintf(name, sizeof name, "%d.sav", tick);
  return name;
}
bool moths_save(void *w) { return ent_world_save(w, file(moths_tick(w))); }
bool moths_load(void *w, int32_t tick) { return ent_world_load(w, file(tick)); }
void moths_forget(int32_t tick) { remove(file(tick)); }
