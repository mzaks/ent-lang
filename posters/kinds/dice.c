#include "ent_extern.h"
static int32_t last = 7;
int32_t ent_dice_roll(int32_t sides) { last = last * 31 % 101; return last % sides + 1; }
