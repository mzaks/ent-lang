// What a host (dice.js, try.py) may call. ent_world.h is made from
// dice.ent for each build.
#include "ent_world.h"

#define PLAYER(field) ent_Player_Shared_Own_##field

void *dice_new(int players) {
  ent_world *w = ent_world_create();
  if (!w) return 0;
  *ent_Table_players(w) = players;
  ent_seat(w);
  return w;
}
void dice_round(void *w) { ent_round(w); }
void dice_free(void *w) { ent_world_destroy(w); }

int *dice_place(void *w) { return PLAYER(Player_place)(w); }
bool *dice_more(void *w) { return PLAYER(Player_more)(w); }
int *dice_shared(void *w) { return PLAYER(Shared_face)(w); }
int *dice_own(void *w) { return PLAYER(Own_face)(w); }
int *dice_shared_points(void *w) { return PLAYER(Shared_points)(w); }
int *dice_own_points(void *w) { return PLAYER(Own_points)(w); }
