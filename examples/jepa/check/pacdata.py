"""Reads pacman.bin (examples/jepa/explore.ent) and checks it against
itself, without the maze: every step that follows from the one before
moved him by its action, or not at all where his sight showed a wall that
way; the middle of his sight is never a wall; what he sees of pellets and
ghosts is what the record says is there; a pellet he steps on is gone
after; an episode starts after a catch, a cleared maze or a cut (the
limit) and nowhere else.

    python3 examples/jepa/check/pacdata.py pacman.bin [show]

With `show`, the first record's sight is drawn too. Plain Python, no
numpy. Prints a line of counts and "ok", or the first thing wrong.
"""
import struct
import sys

DX = [1, 0, -1, 0]
DY = [0, 1, 0, -1]


def bits(data, offset, count):
    return [(data[offset + i // 8] >> (i % 8)) & 1 for i in range(count)]


def read(path):
    data = open(path, "rb").read()
    if data[:4] != b"PACJ":
        sys.exit("not a PACJ file")
    version, records, radius, channels, sight_bytes, record_bytes, flags = \
        struct.unpack_from("<7I", data, 4)
    side = 2 * radius + 1
    out = []
    for n in range(records):
        at = 32 + n * record_bytes
        r = data[at:at + record_bytes]
        out.append({
            "action": r[0], "flags": r[1], "col": r[2], "row": r[3],
            "ghosts": [(r[4 + 2 * k], r[5 + 2 * k]) for k in range(4)],
            "sight": bits(r, 12, side * side * channels),
            "pellets": bits(r, 12 + sight_bytes, 868),
        })
    return out, radius, channels, flags


def fail(n, what):
    sys.exit("record %d: %s" % (n, what))


def main():
    recs, radius, channels, flags = read(sys.argv[1])
    side = 2 * radius + 1
    mid = radius * side + radius

    def seen(rec, dx, dy, ch):
        return rec["sight"][((radius + dy) * side + radius + dx) * channels + ch]

    if not recs[0]["flags"] & 1:
        fail(0, "the first record does not start an episode")
    moves = blocked = 0
    for n, rec in enumerate(recs):
        if seen(rec, 0, 0, 0):
            fail(n, "he stands in a wall")
        # What he sees of pellets and ghosts is what is there.
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                row = rec["row"] + dy
                col = (rec["col"] + dx) % 28
                if 0 <= row <= 30:
                    if seen(rec, dx, dy, 1) != rec["pellets"][row * 28 + col]:
                        fail(n, "a pellet seen at %d,%d is not the record's" % (dx, dy))
                    ghost = any(g == (col, row) for g in rec["ghosts"])
                    if seen(rec, dx, dy, 2) != ghost:
                        fail(n, "a ghost seen at %d,%d is not the record's" % (dx, dy))
                elif not seen(rec, dx, dy, 0):
                    fail(n, "off the maze is not a wall")
        if n + 1 == len(recs):
            break
        nxt = recs[n + 1]
        ended = rec["flags"] & (16 | 32 | 64)
        if bool(nxt["flags"] & 1) != bool(ended):
            fail(n + 1, "starts an episode %s a catch, a clear or a cut" %
                 ("without" if not ended else "only after"))
        if ended:
            continue
        a = rec["action"]
        wall = seen(rec, DX[a], DY[a], 0)
        if bool(rec["flags"] & 2) != bool(wall):
            fail(n, "blocked is not what his sight says of the way")
        want = (rec["col"], rec["row"]) if wall else \
            ((rec["col"] + DX[a]) % 28, rec["row"] + DY[a])
        if (nxt["col"], nxt["row"]) != want:
            fail(n + 1, "is not where the action took him")
        ate = rec["flags"] & (4 | 8)
        had = rec["pellets"][want[1] * 28 + want[0]]
        if bool(ate) != bool(had and not wall):
            fail(n, "ate is not whether a pellet lay where he went")
        if nxt["pellets"][want[1] * 28 + want[0]]:
            fail(n + 1, "the pellet he ate is still there")
        moves += 0 if wall else 1
        blocked += 1 if wall else 0

    if len(sys.argv) > 2 and sys.argv[2] == "show":
        rec = recs[0]
        for dy in range(-radius, radius + 1):
            line = ""
            for dx in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    line += "C"
                elif seen(rec, dx, dy, 2):
                    line += "G"
                elif seen(rec, dx, dy, 0):
                    line += "#"
                elif seen(rec, dx, dy, 1):
                    line += "."
                else:
                    line += " "
            print(line)
    starts = sum(1 for r in recs if r["flags"] & 1)
    print("%d records, %d episodes, %d moves, %d blocked: ok" %
          (len(recs), starts, moves, blocked))


main()
