# Giving programs to others

`ent build` makes a program for this machine's system. This page is about taking
it elsewhere: its files, other computers, Windows and web pages.

| To make | Build with |
|---|---|
| a program for other computers with this system | `ent build --portable` |
| the same with its pictures, sounds and fonts inside | `ent build --portable --embed` |
| a program for Windows, on Linux | `ent build --windows` |
| a web page | `ent build --web -o name.html` |

## Where files are found

A font, a picture or a sound file is named by its path from where the
program was started, or else from the folder its source is in or that
of a module it imports (`ent run`), or the program itself (`ent
build`): a program and a module find the files next to them wherever
the program is run from (`devices/ent_files.h`). A built program also
knows the folders it was built from and looks there last, so it runs
on the machine it was built on as it is. `ent build --portable` leaves
them out, for a program to give to others (they are this machine's).

## Files that go with a program

The files a program
needs are declared where they are used (`asset face = "name.ttf"`, or
`asset walk = "walk/*.png"` for a list of all there are; checked when
it is built): `ent build` copies them to where it writes the
program, and `ent build --embed` puts them into the program itself,
which is then one file to take along.

## Windows

`ent build --windows` makes
the program for 64-bit Windows on Linux, an `.exe`, with llvm-mingw's
clang (`x86_64-w64-mingw32-clang` on the PATH) and raylib built for
Windows; with `--parallel --threads=openmp` it needs llvm-mingw's
`libomp.dll` next to it. `ent run --windows` starts it with Wine.

## Web pages

`ent build --web -o
name.html` makes a web page of the program: `name.html`, `.js` and
`.wasm`, WebAssembly on one thread, its window the page's canvas and
its files in the page, to open through a web server (any that serves
files: `python3 -m http.server`). It needs Emscripten (`emcc` on the
PATH, or the Emscripten SDK in `build/emsdk`) and raylib built for
the web (`make PLATFORM=PLATFORM_WEB` in raylib's `src`, at
`build/raylib/src` or `ENT_RAYLIB_WEB`); `-o name.js` gives a program
for Node.js. The words the program is started with (the console's
`argument`) are on a page those of its address, the parts of the
query between `&`: `name.html?robots=1000&seed=7`. Its frames are the browser's (60 a second, or as
`Window.fps` says). Its keys are the program's: F1 to F10 do
not reload, find or go to the address bar, nor / and ' find in
Firefox (F11, F12 and keys with Ctrl, Alt or Cmd stay the
browser's), and in the browser's full screen Chrome gives it Escape
too (held, Escape leaves). A web page has at most 4 GB, the world in it:
`--capacity Name=N` gives a component or buffer another capacity
without changing the program (as `capacity Name N` after it would),
and a world over 3 GB is not built for the web. The window fills the
browser's tab; on a phone or a tablet `--touch-keys arrows,Enter,A:park`
(`arrows` or `wasd` for a pad of four, Up, Down, Left, Right, Enter,
Space, Escape, Tab, Shift, Backspace, A to Z, 0 to 9; after a colon
what the key's button says) draws keys under it that press the
program's own. A font file is checked before it is used (its
tables are all there and add up to their sums): a damaged one is no
font, and said so.
