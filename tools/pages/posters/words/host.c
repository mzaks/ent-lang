// What the page (words.js) may call. ent_world.h is made from type.ent
// for each build.
#include "ent_world.h"
#include <string.h>

void *words_new(void) { return ent_world_create(); }

// Where the page puts the bytes that were typed, 62 at most.
char *words_typed(void *w) { return ent_Typed_value(w)->bytes; }
void words_take(void *w, int length) {
  ent_text62 *t = ent_Typed_value(w);
  t->length = (uint16_t)length;
  memset(t->bytes + length, 0, sizeof t->bytes - length);
  ent_took(w);
}

char *words_tight(void *w) { return ent_Tight_value(w)->bytes; }
int words_tight_length(void *w) { return *ent_Look_tight(w); }
int words_at(void *w) { return *ent_Look_at(w); }
bool words_same(void *w) { return *ent_Look_loose_same(w); }
