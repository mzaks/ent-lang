// What the page (language.js) may call. ent_world.h is made from fors.ent
// for each build.
#include "ent_world.h"

static int32_t plants[8][5];

void ent_show_plant(int32_t nr, int32_t height, bool weed, bool dry, bool seen) {
  int32_t *p = plants[nr & 7];
  p[0] = nr, p[1] = height, p[2] = weed, p[3] = dry, p[4] = seen;
}
void *garden_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_world_init(w);
  return w;
}
int32_t *garden_plants(void) { return &plants[0][0]; }
// Eight plants as they are; a plant grown first, where `nr` is one.
void garden_look(void *w, int nr) { *ent_Ask_grow(w) = nr; ent_look(w); }
void garden_ask(void *w, int form) { *ent_Ask_form(w) = form; ent_ask(w); }
