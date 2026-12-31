// What the page (game.js) may call. ent_world.h is made from page.ent for
// each build.
#include "ent_extern.h"
#include "ent_world.h"

static float rows[64][4];
static int32_t count;

void ent_show_scene(int32_t n, const ent_Kind *kind, const float *x,
                    const float *y, const float *nectar) {
  count = n;
  for (int32_t i = 0; i < n; ++i) {
    rows[i][0] = (float)kind[i];
    rows[i][1] = x[i];
    rows[i][2] = y[i];
    rows[i][3] = nectar[i];
  }
}
void *game_new(void) { return ent_world_create(); }
void game_start(void *w, int replay, int seed) {
  *ent_bee_Replay_on(w) = replay;
  *ent_bee_Day_seed(w) = (uint64_t)seed;
  ent_bee_start(w);
  ent_scene(w);
}
void game_turn(void *w, float x, float y) {
  *ent_bee_Hand_x(w) = x;
  *ent_bee_Hand_y(w) = y;
  ent_bee_tick(w);
  ent_scene(w);
}
int game_count(void) { return count; }
float *game_rows(void) { return &rows[0][0]; }
int game_tick(void *w) { return *ent_bee_Day_tick(w); }
float game_honey(void *w) { return *ent_bee_Hive_honey(w); }
float game_x(void *w) { return *ent_bee_Bee_x(w); }
float game_y(void *w) { return *ent_bee_Bee_y(w); }
float game_load(void *w) { return *ent_bee_Bee_load(w); }
int game_dizzy(void *w) { return *ent_bee_Bee_dizzy(w); }
