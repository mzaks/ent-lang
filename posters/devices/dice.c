// The device's C. ent_extern.h is made from dice.ent for each build: it
// declares ent_dice_throw_die, and nothing of the world.
#include "ent_extern.h"
#include <sys/random.h>
#include <unistd.h>

int32_t ent_dice_throw_die(void) {
  unsigned char byte = 255;
  while (byte >= 252) // (so that 1 to 6 are equally likely)
    if (getentropy(&byte, 1)) return 0;
  return byte % 6 + 1;
}
