// What the page (wrong.js) may call, and what post.ent asks of it.
// ent_world.h is made from post.ent for each build.
#include "ent_world.h"

typedef struct { float kind, x, y, nr; } shown;
static shown things[128];
static int count;
static bool up = true;

bool ent_line_is_up(void) { return up; }
void ent_show_thing(int32_t kind, float x, float y, int32_t nr) {
  if (count < 128) things[count++] = (shown){kind, x, y, nr};
}

void *post_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_world_init(w);
  return w;
}
// One tick; gives how many things there are.
int post_tick(void *w) { count = 0; ent_tick(w); return count; }
float *post_shown(void) { return &things[0].kind; }
void post_letters(void *w, int many) { *ent_Ask_letters(w) = many; }
void post_tear(void *w, int nr) { *ent_Ask_tear(w) = nr; }
void post_build(void *w) { *ent_Ask_build(w) = true; }
void post_line(int is_up) { up = is_up != 0; }
int post_arrived(void *w) { return *ent_Count_arrived(w); }
int post_came_back(void *w) { return *ent_Count_came_back(w); }
