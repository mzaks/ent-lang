# A folder of pictures, however many

A picture viewer that needs as much memory for a million pictures as for
ten thousand. All pictures lie side by side, as one picture nobody has room
for; the wheel goes from all of them to the pixels of one.

```
tools/ent run examples/pictures/make_pictures.ent -- folder=many count=10000
tools/ent build --parallel examples/pictures/show.ent -o show
./show folder=many
```

It takes any folder of `.jpg`, `.png`, `.bmp`, `.tga` and `.gif` files. The
wheel goes nearer and farther, the mouse moves the pictures, two clicks go
to one, the arrows to the next, `F` to all of them, `Tab` hides the panel.
Nothing is written to the folder: what is worked out goes to `kept`.

`M` takes the picture the mouse is on, and `M` again on another one lets the
two swap places. `1` to `4` switch a picture's tags. `Z` goes a step back,
`Y` on again.

## Room for how much

Every step from the folder to the screen has room for so much and no more,
and a rule for what does not fit.

| Step | Room for | What does not fit |
|---|---|---|
| the folder | its path | |
| its names | those on the screen, 1,024 | stay in a list on disk |
| a picture | one that is open, 100 megapixels | is shown as one that cannot be read |
| tiles of 256 by 256 pixels | 1,024 | are read or worked out again |
| the levels of less detail | one tile a level, while they are made | go to disk |
| the screen | its pixels | is not looked at |
| what was changed | the last 1,000 actions, one by one | is merged, and goes to disk |

A tile is as big on every level of detail: at level 0 it is one picture, at
level 3 a picture is 8 by 8 tiles, at level -3 a tile has 8 by 8 pictures.
So the screen shows some hundreds of tiles, whether they are of one picture
or of all. Where all 1,024 are taken, the one looked at longest ago makes
room.

## What was changed

An action goes into a log, and what the folder looks like is what the log
comes to (`changes.ent`). The log has room for so much as well. When it is
full, all but the last 1,000 actions are merged and written to disk as a
chapter, by a rule for each kind of entry:

| Entry | Merged |
|---|---|
| a place shows a picture | the last one counts |
| a picture's tags are switched | those switched twice cancel out |

The rule is a promise: doing one entry and then the other leaves what doing
the merged one does. `changes_test.ent` asks that of actions picked at
random. What was moved and moved back leaves nothing at all.

What merging gives up is the way there: `Z` goes back action by action for
the last 1,000, and before that a chapter at a time. What was undone can be
done again until something else is changed or the viewer ends.

## What it took

On a Ryzen AI 9 HX 370, one thread, on 28 December 2026, a screen of 1280
by 800. The million pictures are of 96 by 96 pixels, the ten thousand of
640 by 480, the sixteen of 10,000 by 10,000.

| | Peak memory | Whole run | Each |
|---|---|---|---|
| 10,000: 400 looks at places picked at random | 284 MiB | 10.8 s | 27 ms a look |
| 1,000,000: the same | 284 MiB | 10.9 s | 27 ms a look |
| 1,000,000: the levels of less detail, once | 32 MiB | 331 s | 0.33 ms a picture |
| 1,000,000: all of them, after that | 32 MiB | 1 s, 4 s the first time | |
| 16 of 100 megapixels: all of them | 822 MiB | 8.6 s | 0.5 s a picture |
| 1,000,000: as many actions picked at random | 19 MiB | 5.6 s | 4 µs an action |

The whole run is from the program's start to its end, the folder listed
too. A look is a jump to another place and another distance, and is over
when every tile of it is there; in the window most of them are there
already. The pictures of the two folders are not as big, so it is the
memory that can be compared, not the time.

256 of the 284 MiB are the tiles. In those 400 looks a tile made room for
another more than 4,500 times, and the last look was the same, bit for bit,
as one without the others before it.

## What it pays with

- **Time.** To see all pictures from far away each has to be read once.
  That goes on while nothing else is to do, and can be seen as it fills; a
  run that is stopped goes on where it was.
- **Disk.** The levels of less detail of a million pictures are 83,569
  files.
- **A picture is opened whole.** `stb_image` unpacks all of it at once,
  and it is then in the program a second time: about 700 MB for one of
  100 megapixels, while the window waits half a second. A decoder that
  gives a few rows at a time would need neither.
- A picture changed while the viewer runs is not noticed until the next
  start.
- **The changes are of this very folder.** They say which place shows which
  picture by number. Where a file is added, taken away or saved anew it is
  another folder to the viewer, which starts without them; they are there
  again when the folder is as it was.
- One viewer at a time changes a folder. A second one shows it.

## The files

`gallery.ent` is all of it but the window: `show.ent` is the viewer,
`look.ent` one look without a window, for the test
(`test/Integration/pictures.test`) and the measurements. `changes.ent` and
`changes.c` are the log, its chapters and what they come to. `listing.ent` and
`listing.c` sort the names, four megabytes of them at a time.
