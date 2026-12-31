// What the page (slice.js) may call. ent_world.h is made from view.ent for
// each build.
#include "ent_extern.h"
#include "ent_world.h"

enum { SIDE = 2048 };
static const int32_t *picture;

void ent_show_picture(int32_t count, const int32_t *rgba) {
  (void)count;
  picture = rgba;
}
void *slice_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_flood_world_init(w);
  return w;
}
const void *slice_picture(void *w) { ent_picture(w); return picture; }
void slice_budget(void *w, int places) { *ent_flood_Budget_places(w) = places; }
void slice_ask(void *w, int x, int y) { *ent_flood_Ask_place(w) = y * SIDE + x; }
void slice_frame(void *w) { ent_turn(w); }
float slice_ball(void *w) { return *ent_flood_Ball_x(w); }
int slice_next(void *w) { return *ent_flood_Search_next(w); }
int slice_farthest(void *w) { return *ent_flood_Search_farthest(w); }
