#include "flecs.h"
#include <cstdio>
struct Position { double x; };
struct Speed { double dx; };

int main() {
  flecs::world world;
  for (int i = 0; i < 1000; i++)
    world.entity().set<Position>({double(i)}).set<Speed>({0.5});

  world.system<Position, const Speed>()
      .each([](Position &p, const Speed &s) { p.x += s.dx; });

  for (int step = 0; step < 60; step++) world.progress();

  double total = 0;
  world.each([&](const Position &p) { total += p.x; });
  printf("%g\n", total);
}
