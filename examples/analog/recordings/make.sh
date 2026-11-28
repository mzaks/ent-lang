#!/bin/bash
# The recordings replay.ent lists: each a game of Pac-Man steered by the
# maze's RRAM cells, run by check/game.py (10 to 20 minutes each, here
# five at once, a core and 1.5 GB each) and kept here by `record=`.
#
#   examples/analog/recordings/make.sh
#
# (The numbers a title or `about` gives are the run's own, which the
# line under them in the list says: they are the same on every run.)
set -euo pipefail
cd "$(dirname "$0")/../../.."
game() {
  python3 -u examples/analog/check/game.py maze=pacman "tag=_$1" "record=$1" "${@:2}" \
    >"build/analog/run/record_$1.log" 2>&1 || { echo "$1 failed: build/analog/run/record_$1.log"; }
}
mkdir -p build/analog/run
game 1_alone "title=1 No ghosts, every cell the same" \
  "about=The plain case. All 244 dots are fed pulses; each wave rewrites the cells, and he follows them. A program that searched the maze would make the same move nearly every time." &
game 2_alone_10 sigma=0.10 "title=2 No ghosts, cells 10% apart" \
  "about=Real memristors are not alike. Here every cell's conductance, thresholds and speed are drawn at random, 10% about the value meant (one standard deviation). The route changes; the steering holds." &
game 3_alone_20 sigma=0.20 "title=3 No ghosts, cells 20% apart" \
  "about=Twice the spread. Now and then a pair is written the wrong way and he takes a step aside, or no pair says a way and he waits one wave. The next wave puts it right." &
game 4_two_slow ghosts=2 pace=2 fear=0 fright=0 "title=4 Two slow ghosts, as walls" \
  "about=Two ghosts at half his pace. A ghost's tile and those next to it are cut out of the circuit for the wave (the red tiles), so the wave of spikes goes round them and the cells lead him round too. He knows nothing else of ghosts." &
game 5_four_walls ghosts=4 fear=0 fright=0 "title=5 Four ghosts at his pace, as walls" \
  "about=The arcade's four ghosts with its rules, as fast as he is. Going round them is not enough: the cells still lead to the nearest dot, also when that is into a trap." &
wait
game 6_four_fear ghosts=4 "title=6 Four ghosts, the fear layer, power pellets" \
  "about=A second circuit of the same kind, where the ghosts' tiles fire. How late its wave reaches his tile says how near a ghost is; when one is within about six tiles he goes where that wave came later (AFRAID). Press F to see this layer. Power pellets frighten the ghosts (blue) and he eats them." &
game 7_four_fear_5 ghosts=4 sigma=0.05 "title=7 The same, cells 5% apart" \
  "about=Game 6 with every cell of both layers a little different. One other turn early on and the whole chase goes another way: how many dots he gets is mostly the chase's luck, not the cells'." &
game 8_four_fear_10 ghosts=4 sigma=0.10 seed=2 "title=8 The same, cells 10% apart" \
  "about=Game 6 with 10% spread, another draw of the cells. Fleeing still takes him further from the nearest ghost every time he is afraid." &
game 9_four_fear_20 ghosts=4 sigma=0.20 "title=9 The same, cells 20% apart" \
  "about=Game 6 with 20% spread. The timing of the fear wave holds (about 150 microseconds a tile), so he still knows how near a ghost is." &
wait
ls -la examples/analog/recordings/*.txt
