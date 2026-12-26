// A C host's world has them as soon as it is made, before `world` runs.
#include "ent_world.h"
#include <stdio.h>
#include <string.h>
int main(void) {
  ent_world *w = ent_world_create();
  printf("made: %g %g %d %lld %d %.*s %lld\n", *ent_Set_a(w), *ent_Set_b(w),
         *ent_Set_c(w), (long long)*ent_Set_d(w), (int)*ent_Set_e(w),
         (int)ent_Set_g(w)->length, ent_Set_g(w)->bytes,
         (long long)*ent_Score_value(w));
  printf("also: %u %u %g %g %d %g\n", (unsigned)*ent_Set_h(w),
         (unsigned)*ent_Set_i(w), *ent_Set_j(w), *ent_View_zoom(w),
         *ent_Set_plain(w), *ent_loud_Loud_volume(w));
  ent_world_destroy(w);
  return 0;
}
