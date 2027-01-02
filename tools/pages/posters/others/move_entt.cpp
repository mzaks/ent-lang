#include "entt.hpp"
#include <cstdio>
struct Position { double x; };
struct Speed { double dx; };

int main() {
  entt::registry world;
  for (int i = 0; i < 1000; i++) {
    const auto e = world.create();
    world.emplace<Position>(e, double(i));
    world.emplace<Speed>(e, 0.5);
  }

  for (int step = 0; step < 60; step++)
    world.view<Position, const Speed>().each(
        [](Position &p, const Speed &s) { p.x += s.dx; });

  double total = 0;
  world.view<const Position>().each([&](const Position &p) { total += p.x; });
  printf("%g\n", total);
}
