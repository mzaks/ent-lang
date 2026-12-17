#!/usr/bin/env python3
"""The warehouse as a short film: the hall drawn from the library's own
arrays (hall_env.py), frame by frame, with what is being shown written
under it, and given to ffmpeg.

  film.py [out.mp4] [only=scene] [fps=30]

Needs numpy, Pillow and ffmpeg (build/warehouse/venv has the first two
after `pip install pillow`). Every picture is a frame of a run named
by its seed: nothing is staged, and the numbers written are the
README's. `only=` makes one scene (title, same, rate, stuck, back, ring,
limit, policy, table, scale, end), for trying.
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hall_env
import policy as policies

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
BACK, BAR, SHELF = (0x10, 0x12, 0x15), (0x16, 0x19, 0x1d), (0x23, 0x27, 0x2d)
TO_SHELF, LOADED, TO_CHARGER = (0x5a, 0xa2, 0xee), (0xf2, 0xa3, 0x3c), (0x4c, 0xc7, 0x6a)
STUCK = (0xe0, 0x38, 0x3c)
WHITE, GREY, DIM = (255, 255, 255), (0x8a, 0x90, 0x99), (0x6a, 0x70, 0x79)
PATIENCE = 1000


def font(size, bold=False):
    for path in ("/usr/share/fonts/noto/NotoSans-%s.ttf" % ("Bold" if bold else "Regular"),
                 "/usr/share/fonts/liberation/LiberationSans-%s.ttf" % ("Bold" if bold else "Regular"),
                 "/usr/share/fonts/TTF/DejaVuSans%s.ttf" % ("-Bold" if bold else "")):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONTS = {}


def text(draw, at, words, size=20, color=WHITE, bold=False, anchor="la"):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = font(size, bold)
    draw.text(at, words, fill=color, font=FONTS[key], anchor=anchor)


class Seen:
    """What of a hall a picture needs, kept apart from the hall: so a
    frame can be drawn again later (going back)."""

    def __init__(self, hall):
        self.x, self.y = hall.x.copy(), hall.y.copy()
        self.task, self.wait, self.idle = hall.task.copy(), hall.wait.copy(), hall.idle.copy()
        self.tick, self.brought = hall.tick, hall.brought
        self.stuck, self.since = hall.stuck, hall.since
        self.aisles, self.rows, self.hash = hall.aisles, hall.rows, hall.hash


def colors(seen):
    own = np.where(seen.task[:, None] == hall_env.FETCH, TO_SHELF,
                   np.where(seen.task[:, None] == hall_env.BRING, LOADED,
                            TO_CHARGER)).astype(np.float32)
    part = np.clip(0.25 + 0.75 * seen.idle / PATIENCE, 0, 1)[:, None]
    red = own + (np.array(STUCK, np.float32) - own) * part
    held = own + (np.array(BACK, np.float32) - own) * 0.45
    out = np.where(seen.idle[:, None] >= PATIENCE, np.array(STUCK, np.float32),
                   np.where(seen.idle[:, None] > 8, red,
                            np.where(seen.wait[:, None] > 0, held, own)))
    return out.astype(np.uint8)


def floor(canvas, seen, box, scale, ox=0.0, oy=0.0, mark=None):
    """The hall on the canvas (an array) in the box (x, y, w, h), `scale`
    points a tile, the tile (ox, oy) at its top left."""
    bx, by, bw, bh = box
    part = canvas[by:by + bh, bx:bx + bw]
    for a in range(seen.aisles - 1):
        x0 = int(((a * 3 + 1) - ox) * scale)
        x1 = int(((a * 3 + 3) - ox) * scale)
        y0 = int((2 - oy) * scale)
        y1 = int((seen.rows - 2 - oy) * scale)
        if x1 > 0 and x0 < bw and y1 > 0 and y0 < bh:
            part[max(y0, 0):min(y1, bh), max(x0, 0):min(x1, bw)] = SHELF
    if scale >= 3:
        for a in range(seen.aisles):
            x0 = int((a * 3 - ox) * scale)
            row, color = (0, (0x4a, 0x3a, 0x1c)) if a % 2 else (seen.rows - 1, (0x1c, 0x4a, 0x2a))
            if a % 2 == 0 and a == 0:
                continue
            y0 = int((row - oy) * scale)
            if 0 <= x0 < bw - scale and 0 <= y0 < bh - scale:
                part[y0:y0 + int(scale), x0:x0 + int(scale)] = color
    size = max(int(round(scale * 0.8)), 2)
    pad = (scale - size) / 2
    px = ((seen.x - ox) * scale + pad).astype(int)
    py = ((seen.y - oy) * scale + pad).astype(int)
    ok = (px >= 0) & (px < bw - size) & (py >= 0) & (py < bh - size)
    color = colors(seen)
    for dy in range(size):
        for dx in range(size):
            part[py[ok] + dy, px[ok] + dx] = color[ok]
    if mark is not None and ok[mark]:
        x, y = px[mark], py[mark]
        for d in range(-3, size + 3):
            for e in (-3, -2, size + 1, size + 2):
                for yy, xx in ((y + e, x + d), (y + d, x + e)):
                    if 0 <= yy < bh and 0 <= xx < bw:
                        part[yy, xx] = WHITE


class Game:
    """A hall and what gives its orders (nothing: the seed's choice)."""

    def __init__(self, seed, ring=0, policy=None, robots=1000):
        self.hall = hall_env.Hall(robots=robots, seed=seed, ring=ring)
        self.policy = policy

    def step(self, frames):
        for _ in range(frames):
            if self.policy and self.hall.tick % 8 == 0:
                self.hall.order[:] = self.policy(self.hall)
            self.hall.step(1)

    def to(self, frame):
        if not self.policy:
            self.hall.step(frame - self.hall.tick)
        else:
            self.step(frame - self.hall.tick)

    def seen(self):
        return Seen(self.hall)


class Film:
    def __init__(self, path, fps):
        self.fps = fps
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
             "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        self.count = 0

    def canvas(self):
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:] = BACK
        return canvas

    def put(self, canvas, write=None, times=1):
        image = Image.fromarray(canvas)
        if write:
            write(ImageDraw.Draw(image))
        data = image.tobytes()
        for _ in range(times):
            self.pipe.stdin.write(data)
            self.count += 1

    def seconds(self, s):
        return int(round(s * self.fps))

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait()


FULL = (38, 96, 1204, 416)     # the whole hall of 1,000 robots, 4 points a tile


def bar(draw, seen, more=""):
    stuck = "nobody stuck" if seen.since < 0 else f"{seen.stuck} robots stuck"
    text(draw, (38, 14), f"frame {seen.tick:,}", 22)
    text(draw, (240, 14), f"{seen.brought:,} loads brought", 22)
    text(draw, (520, 14), stuck, 22, STUCK if seen.since >= 0 else WHITE)
    if more:
        text(draw, (W - 38, 18), more, 16, GREY, anchor="ra")


def caption(draw, big, small="", third=""):
    text(draw, (W // 2, 560), big, 30, WHITE, True, "ma")
    if small:
        text(draw, (W // 2, 608), small, 20, GREY, anchor="ma")
    if third:
        text(draw, (W // 2, 640), third, 20, GREY, anchor="ma")


def legend(draw, y=526):
    x = 38
    for color, words in ((TO_SHELF, "to a shelf"), (LOADED, "loaded, to a station"),
                         (TO_CHARGER, "to a charger"), (STUCK, "waiting too long")):
        draw.rectangle((x, y + 5, x + 10, y + 15), fill=color)
        text(draw, (x + 18, y), words, 15, GREY)
        x += 40 + int(draw.textlength(words, font=FONTS[(15, False)]))


def card(film, lines, seconds):
    """Words alone: (size, color, bold, text) from the middle down."""
    canvas = film.canvas()

    def write(draw):
        y = H // 2 - sum(size + 18 for size, *_ in lines) // 2
        for size, color, bold, words in lines:
            text(draw, (W // 2, y), words, size, color, bold, "ma")
            y += size + 18
    film.put(canvas, write, film.seconds(seconds))


# The scenes.

def title(film):
    card(film, [(46, WHITE, True, "A warehouse that runs the same way every time"),
                (24, GREY, False, "1,000 robots, one seed, one result:"),
                (24, GREY, False, "on a laptop, on servers, on GPUs")], 4)


def same(film):
    game = Game(1)
    for i in range(film.seconds(16)):
        game.step(3)
        seen = game.seen()
        canvas = film.canvas()
        floor(canvas, seen, FULL, 4)

        def write(draw, seen=seen, i=i):
            bar(draw, seen, f"seed 1    hash of this frame {seen.hash:016x}")
            legend(draw)
            if i < film.seconds(8):
                caption(draw, "Robots fetch from shelves, bring to stations, and charge",
                        "One-way aisles, a station at the north end of every other aisle,",
                        "chargers at the south end. Every tile holds one robot.")
            else:
                caption(draw, "Every frame has a hash of all its robots",
                        "The same seed gives the same hash at every frame,",
                        "however many threads run it and whatever the processor.")
        film.put(canvas, write)
    rows = [("Laptop, Ryzen AI 9 HX 370, one thread", "20.5 s"),
            ("Laptop, all threads", "7.8 s"),
            ("Server, AMD EPYC 9R14, 64 cores", "6.6 s"),
            ("Server, ARM Graviton4, 64 cores", "3.8 s"),
            ("Laptop GPU, NVIDIA RTX 4050", "0.71 s"),
            ("Server GPU, NVIDIA A10G", "0.75 s")]
    for shown in range(len(rows) + 1):
        canvas = film.canvas()

        def write(draw, shown=shown):
            text(draw, (W // 2, 70), "100,000 robots for 1,000 frames", 34, WHITE, True, "ma")
            text(draw, (W // 2, 122), "the digest of all its frames' hashes", 20, GREY, anchor="ma")
            for k, (where, took) in enumerate(rows[:shown]):
                y = 190 + k * 52
                text(draw, (170, y), where, 22)
                text(draw, (720, y), "7852331915912355428", 22, TO_CHARGER)
                text(draw, (1110, y), took, 22, GREY, anchor="ra")
            if shown == len(rows):
                caption(draw, "Two instruction sets, four processors, two GPUs: one digest")
        film.put(canvas, write, film.seconds(4.5 if shown == len(rows) else 0.9))


def rate(film):
    counts = [10, 13, 26, 29, 42, 24, 44, 28, 47, 35]
    for part in range(2):
        canvas = film.canvas()

        def write(draw, part=part):
            text(draw, (W // 2, 60), "A million runs, each its own seed", 34, WHITE, True, "ma")
            text(draw, (W // 2, 112), "1,000 robots for 20,000 frames each, on one rented ARM server:"
                 " 5 hours 27 minutes, about $16", 20, GREY, anchor="ma")
            text(draw, (W // 2, 190), "298", 110, STUCK, True, "ma")
            text(draw, (W // 2, 330), "end with robots stuck: one run in 3,356", 28, anchor="ma")
            if part:
                text(draw, (W // 2, 400), "when the first robot got stuck, by frame", 18, GREY, anchor="ma")
                for k, count in enumerate(counts):
                    x = 340 + k * 60
                    draw.rectangle((x, 560 - count * 2.6, x + 44, 560), fill=STUCK)
                    text(draw, (x + 22, 566), f"{k * 2}k", 14, GREY, anchor="ma")
                    text(draw, (x + 22, 560 - count * 2.6 - 20), str(count), 14, GREY, anchor="ma")
                text(draw, (W // 2, 620), "Each of them is replayed on the laptop by its seed:"
                     " same frames, same hashes.", 22, anchor="ma")
        film.put(canvas, write, film.seconds(3.5 if part == 0 else 6))


def stuck(film, kept):
    """Seed 1287 from frame 11,000 on; keeps what was seen, for going
    back."""
    game = Game(1287, ring=44)
    game.to(11000)
    for i in range(film.seconds(18)):
        game.step(5)
        seen = game.seen()
        kept.append(seen)
        canvas = film.canvas()
        floor(canvas, seen, FULL, 4)

        def write(draw, seen=seen):
            bar(draw, seen, "seed 1287, rings of up to 44 robots go round")
            legend(draw)
            if seen.tick < 11768:
                caption(draw, "One of the 298: seed 1287, on the laptop",
                        "11,000 frames in, everything moves.")
            elif seen.tick < 12551:
                caption(draw, "Something stops in the north lanes",
                        "Loaded robots queue up behind it, aisle after aisle.")
            else:
                caption(draw, "Robots that have waited 1,000 frames count as stuck",
                        "By frame 20,000 it is 877 of the 1,000.")
        film.put(canvas, write)


def back(film, kept):
    """What was seen, backwards, to the frame before the ring closed."""
    last = max(k for k, seen in enumerate(kept) if seen.tick <= 11765)
    for seen in kept[len(kept) - 1:last:-6] + [kept[last]]:
        canvas = film.canvas()
        floor(canvas, seen, FULL, 4)

        def write(draw, seen=seen):
            bar(draw, seen, "seed 1287, going back")
            legend(draw)
            caption(draw, "Going back",
                    "Any frame is the nearest saved world and the frames from there,",
                    "the same ones again: a search by halving finds where it began.")
        film.put(canvas, write)
    film.put(canvas, write, film.seconds(1.5))


def ring(film):
    """The ring closing, close up: frames 11,740 to 11,800 one by one."""
    game = Game(1287, ring=44)
    game.to(11736)
    box = (0, 96, 1280, 416)
    for i in range(70):
        game.step(1)
        seen = game.seen()
        canvas = film.canvas()
        floor(canvas, seen, box, 16, 108, 0, mark=443)

        def write(draw, seen=seen):
            bar(draw, seen, "seed 1287, the north lanes between the aisles at x=135 and x=162")
            if seen.tick < 11768:
                caption(draw, "The two north lanes, close up",
                        "Frame by frame. Robot 443 is marked.")
            else:
                caption(draw, "Frame 11,768: robot 443 closes a ring of 56 robots",
                        "Each waits for the tile of the next. Rings of up to 44 are found and turned;",
                        "this one is longer, so it stands, and the hall fills up behind it.")
        film.put(canvas, write, 12 if seen.tick == 11768 else (3 if seen.tick < 11768 else 6))


def pair(film, upper, lower, upper_words, lower_words, head, sub, start, frames, pace,
         hashes=False):
    upper.to(start)
    lower.to(start)
    box_a, box_b = (188, 70, 903, 312), (188, 398, 903, 312)
    for i in range(frames):
        upper.step(pace)
        lower.step(pace)
        a, b = upper.seen(), lower.seen()
        canvas = film.canvas()
        floor(canvas, a, box_a, 3)
        floor(canvas, b, box_b, 3)

        def write(draw, a=a, b=b):
            text(draw, (W // 2, 10), head, 24, WHITE, True, "ma")
            text(draw, (W // 2, 42), sub, 16, GREY, anchor="ma")
            for seen, words, y in ((a, upper_words, 80), (b, lower_words, 408)):
                text(draw, (20, y), words[0], 18, WHITE, True)
                text(draw, (20, y + 28), words[1], 14, GREY)
                text(draw, (20, y + 70), f"frame {seen.tick:,}", 15, GREY)
                text(draw, (20, y + 94), f"{seen.brought:,} brought", 15, GREY)
                if seen.since >= 0:
                    text(draw, (20, y + 118), f"{seen.stuck} stuck", 15, STUCK)
            if hashes:
                same_hash = a.hash == b.hash
                text(draw, (1105, 360), "same hash" if same_hash else "hashes differ",
                     16, TO_CHARGER if same_hash else STUCK)
        film.put(canvas, write)


def limit(film):
    pair(film, Game(1287, ring=44), Game(1287, ring=64),
         ("limit 44", "rings up to 44 turn"), ("limit 64", "rings up to 64 turn"),
         "The same seed, one setting changed",
         "identical for 11,771 frames; then the ring of 56 turns in one hall and stands in the other",
         11700, film.seconds(15), 5, hashes=True)
    rows = [("40", "1,288", "one in 78"), ("44", "21", "one in 4,762"),
            ("48", "21", "the same runs as 44"), ("52", "21", "the same runs as 44"),
            ("64", "1", "one in 100,000")]
    canvas = film.canvas()

    def write(draw):
        text(draw, (W // 2, 70), "How long a ring may be, on 100,000 seeds each", 32, WHITE, True, "ma")
        text(draw, (330, 160), "rings of up to", 18, GREY)
        text(draw, (600, 160), "runs that end stuck", 18, GREY)
        for k, (a, b, c) in enumerate(rows):
            y = 205 + k * 50
            text(draw, (330, y), a, 24)
            text(draw, (600, y), b, 24, STUCK)
            text(draw, (790, y), c, 20, GREY)
        caption(draw, "The failure rate falls in steps: rings come in few lengths",
                "Four rented machines, one limit each, two hours.")
    film.put(canvas, write, film.seconds(7))


def policy(film):
    weights = hall_env.Scored(policies.read_weights(os.path.join(HERE, "weights.txt")))
    pair(film, Game(1287, ring=44), Game(1287, ring=44, policy=weights),
         ("the seed's choice", "a station by chance"), ("a learned policy", "four weights, from Python"),
         "Which station a robot brings its load to is a decision",
         "the same seed and limit; below, a policy written in Python gives the orders every 8 frames",
         11400, film.seconds(18), 6)


def table(film):
    rows = [("the seed's choice", "21", "not counted"), ("least loaded station", "12", "68,700"),
            ("a network trained by PPO", "1", "69,870"), ("four weights found by search", "0", "69,878")]
    canvas = film.canvas()

    def write(draw):
        text(draw, (W // 2, 60), "Four policies on the same 100,000 seeds", 32, WHITE, True, "ma")
        text(draw, (680, 150), "runs that end stuck", 18, GREY, anchor="ma")
        text(draw, (960, 150), "loads brought a run", 18, GREY, anchor="ma")
        for k, (a, b, c) in enumerate(rows):
            y = 195 + k * 56
            text(draw, (240, y), a, 24)
            text(draw, (680, y), b, 26, STUCK if b != "0" else TO_CHARGER, True, "ma")
            text(draw, (960, y), c, 24, GREY if c[0] == "n" else WHITE, anchor="ma")
        text(draw, (W // 2, 450), "The simple rule frees every known jam and makes 12 of its own.",
             22, anchor="ma")
        text(draw, (W // 2, 486), "Only running all of them, the same way every time, shows it.",
             22, anchor="ma")
        caption(draw, "A policy is tested on the failures, not on the average",
                "300,000 games on one server in 3 hours 21 minutes; the policies train on 64 halls at once.")
    film.put(canvas, write, film.seconds(9))


def scale(film):
    rows = [(1, 14.7), (2, 29.4), (4, 58.7)]
    canvas = film.canvas()

    def write(draw):
        text(draw, (W // 2, 70), "Twice the machines, twice the halls", 34, WHITE, True, "ma")
        for k, (machines, speed) in enumerate(rows):
            y = 190 + k * 80
            text(draw, (250, y + 8), f"{machines} machine" + ("s" if machines > 1 else ""), 24)
            draw.rectangle((460, y, 460 + speed * 9, y + 44), fill=TO_SHELF)
            text(draw, (460 + speed * 9 + 16, y + 8), f"{speed} runs a second", 22, GREY)
        caption(draw, "Every run is its own: nothing goes between the machines",
                "and every one of their 28,000 runs says what the ARM server said for that seed.")
    film.put(canvas, write, film.seconds(6))


def end(film):
    card(film, [(40, WHITE, True, "One simulation. The same result everywhere."),
                (24, GREY, False, "Found among a million runs, replayed on a laptop,"),
                (24, GREY, False, "stepped back to the frame it began, and fixed by a policy."),
                (22, TO_SHELF, False, "ent-lang    mzaks.github.io/ent-lang")], 6)


def main():
    out = "warehouse.mp4"
    only, fps = None, 30
    for a in sys.argv[1:]:
        if a.startswith("only="):
            only = a[5:]
        elif a.startswith("fps="):
            fps = int(a[4:])
        else:
            out = a
    text(ImageDraw.Draw(Image.new("RGB", (8, 8))), (0, 0), "", 15)   # (the legend's font)
    film = Film(out, fps)
    kept = []
    scenes = [("title", title), ("same", same), ("rate", rate),
              ("stuck", lambda f: stuck(f, kept)), ("back", lambda f: back(f, kept)),
              ("ring", ring), ("limit", limit), ("policy", policy), ("table", table),
              ("scale", scale), ("end", end)]
    for name, scene in scenes:
        if only and name != only and not (only == "back" and name == "stuck"):
            continue
        before = film.count
        scene(film)
        print(f"{name}: {(film.count - before) / fps:.1f} s", flush=True)
    film.close()
    print(f"{out}: {film.count / fps:.0f} s, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
