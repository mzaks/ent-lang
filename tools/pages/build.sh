#!/bin/bash
# The examples that have a window, as web pages (ent build --web), and
# a page that lists them: what GitHub Pages shows of ent-lang.
#
#   tools/pages/build.sh out        then: python3 -m http.server -d out
#
# Needs what `ent build --web` needs: Emscripten (build/emsdk) and raylib
# built for the web (build/raylib/src). Each demo is a folder of its own
# in `out` (index.html, .js, .wasm, and .data where it has files); the
# page that lists them is tools/pages/index.html, with the pictures in
# tools/pages/shots.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:?"the folder to write the site to"}
mkdir -p "$out"
out=$(cd "$out" && pwd)

# folder  source  build flags (the folders of its modules; capacities;
# the keys a phone is given, where a demo is played or steered with keys)
demos=(
  "pacman|examples/pacman.ent|--touch-keys arrows,Enter"
  "snake|examples/snake.ent|--touch-keys arrows,Space"
  "towers|examples/towers.ent|--touch-keys Space"
  "swarm|examples/swarm/swarm.ent|-I examples --touch-keys wasd,Enter,B"
  # (Room for the grids and searches of 8 vehicles, where the program
  # has it for 96: a web page's memory is at most 4 GB.)
  "parking|examples/parking/show.ent|--capacity Cells=5120000 --capacity Field=5120000 --capacity Nodes=4800000 --capacity Heap=4800000 --capacity Best=23040000 --capacity Way=4096 --capacity Ahead=512 --touch-keys arrows,Space:brake,A:park,R:again,P:prev,N:next,V:view,H:trailer,B:assist,Shift:slow,1,2,3,4,5"
  "traffic|examples/traffic/show.ent|--touch-keys Space:hold,Up:faster,Down:slower,B:brake,1,2,3"
  "junctions|examples/traffic/junctions.ent|--touch-keys arrows,Space:hold,P:polite+,O:polite-,Q:NS+,A:NS-,W:EW+,S:EW-,1,2,3,4,5,6,7"
  "orrery|examples/orrery.ent|--touch-keys Space:hold"
  "bounce|examples/bounce.ent|--touch-keys Space:hold"
  "layout|examples/layout_demo.ent|--touch-keys Space:stack,Enter:card,I:inspect,O:hide,Z:zoom"
  # (Recorded games, the recordings in the page: examples/analog/recordings.)
  "rram-pacman|examples/analog/replay.ent|--touch-keys Space:stop,Up:faster,Down:slower,R:again,F:fear"
  # (Recorded runs of Doom, the game played again from them, with the
  # shareware WAD in the page: examples/analog/doom_recordings.)
  "rram-doom|examples/analog/doom_replay.ent|-I examples/doom --touch-keys Space:stop,Up:faster,Down:slower,R:again,1,2,3,4,5,6,7"
  "clay-sidebar|examples/clay/sidebar.ent|"
  "clay-transitions|examples/clay/transitions.ent|"
  "clay-video|examples/clay/video_demo.ent|"
)

cd "$root"
# (The Doom page's WAD: examples/doom/reference/fetch.sh gets it.)
cp build/doom/wad/doom1.wad examples/analog/doom_recordings/doom1.wad
for demo in "${demos[@]}"; do
  [[ "$demo" == \#* ]] && continue
  IFS='|' read -r name source flags <<<"$demo"
  echo "$name: $source"
  mkdir -p "$out/$name"
  # shellcheck disable=SC2086
  tools/ent build --web --no-index-remarks $flags "$source" \
    -o "$out/$name/index.html" >"$out/$name.log" 2>&1 ||
    { cat "$out/$name.log"; exit 1; }
  rm "$out/$name.log"
done
# (The dish playing Pong: a page of its own over a library built with
# --shared --web, not a window.)
echo "dish-pong: examples/cl_bridge/web"
examples/cl_bridge/web/build.sh "$out/dish-pong" >/dev/null
# (And Pac-Man steered by the dish: the game a page of its own, the dish
# its module beside it, loaded by the pilot before the game starts.)
echo "dish-pacman: examples/cl_bridge/pacman/pacman_dish.ent"
mkdir -p "$out/dish-pacman"
tools/ent build --web --no-index-remarks --touch-keys arrows,Enter \
  examples/cl_bridge/pacman/pacman_dish.ent -o "$out/dish-pacman/index.html" \
  >"$out/dish-pacman.log" 2>&1 || { cat "$out/dish-pacman.log"; exit 1; }
rm "$out/dish-pacman.log"
cp "$out/dish-pong/dish.mjs" "$out/dish-pong/dish.wasm" "$out/dish-pacman/"
# (The warehouse: a page that tells of it, tools/pages/warehouse, with
# the hall in a window beside it, given its seed by the page's address,
# and the film examples/warehouse/film.py makes, which is no part of the
# repository: build/warehouse/venv/bin/python examples/warehouse/film.py
# build/warehouse/film/warehouse.mp4.)
echo "warehouse: examples/warehouse/show.ent"
mkdir -p "$out/warehouse/hall"
tools/ent build --web --no-index-remarks \
  --touch-keys "Space:hold,Up:faster,Down:slower,Right:frame,J:waiting,F:all" \
  examples/warehouse/show.ent -o "$out/warehouse/hall/index.html" \
  >"$out/warehouse.log" 2>&1 || { cat "$out/warehouse.log"; exit 1; }
rm "$out/warehouse.log"
cp "$here"/warehouse/index.html "$here"/warehouse/*.webp "$out/warehouse/"
if [ -f build/warehouse/film/warehouse.mp4 ]; then
  cp build/warehouse/film/warehouse.mp4 "$out/warehouse/"
else
  echo "warehouse: no film (build/warehouse/film/warehouse.mp4), the page's video is empty"
fi
cp "$here/index.html" "$out/index.html"
# (The one-page designs: a poster each, whose parts open a closer look.)
mkdir -p "$out/posters"
cp -r "$here"/posters/. "$out/posters/"
python3 tools/ent doc --html "$out/api.html"
mkdir -p "$out/shots"
cp "$here"/shots/*.webp "$out/shots/"
# (No Jekyll: GitHub Pages serves the files as they are.)
touch "$out/.nojekyll"
echo "written: $out"
