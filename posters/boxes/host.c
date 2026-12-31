// What the page (boxes.js) may call, and where `show` puts the boxes.
// ent_world.h is made from pane.ent for each build.
#include "ent_world.h"

typedef struct { float is, x, y, w, h, seen_y, seen_h, depth, nr, moved, over; } shown;
static shown boxes[64];
static int count;

void ent_show_box(int32_t is, float x, float y, float w, float h, float seen_y,
                  float seen_h, int32_t depth, int32_t nr, bool moved, bool over) {
  if (count < 64)
    boxes[count++] = (shown){is, x, y, w, h, seen_y, seen_h, depth, nr, moved, over};
}

void *boxes_new(void) {
  ent_world *w = ent_world_create();
  if (w) ent_world_init(w);
  return w;
}
// One frame; gives how many boxes there are.
int boxes_frame(void *w) { count = 0; ent_frame(w); return count; }
float *boxes_shown(void) { return &boxes[0].is; }
void boxes_width(void *w, float width) { *ent_Ask_width(w) = width; }
void boxes_more(void *w, int more) { *ent_Ask_more(w) = more; }
void boxes_below(void *w, int below) { *ent_Ask_below(w) = below != 0; }
void boxes_pointer(void *w, float x, float y, int down) {
  *ent_layout_Pointer_x(w) = x;
  *ent_layout_Pointer_y(w) = y;
  *ent_layout_Pointer_down(w) = down != 0;
}
