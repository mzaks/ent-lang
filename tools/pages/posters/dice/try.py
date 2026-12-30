"""What one more throw, or another order, changes:

    ent build --shared dice.ent host.c -o libdice.so
    ent build --shared --parallel dice.ent host.c -o libdice_all.so
    python3 try.py
"""
import ctypes, sys
import numpy as np

def table(name):
    lib = ctypes.CDLL(name)
    lib.dice_new.restype = ctypes.c_void_p
    for f in ("place", "more", "shared", "own", "shared_points", "own_points"):
        g = getattr(lib, "dice_" + f)
        g.argtypes = [ctypes.c_void_p]
        g.restype = ctypes.POINTER(ctypes.c_bool if f == "more" else ctypes.c_int)
    lib.dice_round.argtypes = lib.dice_free.argtypes = [ctypes.c_void_p]
    return lib

def play(lib, players=1000, rounds=100, back=False, more=False):
    w = lib.dice_new(players)
    a = lambda f: np.ctypeslib.as_array(getattr(lib, "dice_" + f)(w), shape=(players,))
    if back: a("place")[:] = a("place")[::-1].copy()
    faces = []
    for r in range(rounds):
        a("more")[players // 2] = more and r == 10
        lib.dice_round(w)
        faces.append((a("shared").copy(), a("own").copy()))
    lib.dice_free(w)
    return np.array(faces)  # round, kind, player

if __name__ == "__main__":
    lib = table("./libdice.so")
    plain = play(lib)
    for what, other in (("one more throw", play(lib, more=True)), ("the other way round", play(lib, back=True)),
                        ("all cores", play(table("./libdice_all.so")))):
        changed = (plain != other).sum(axis=(0, 2))
        print(f"{what}: of 100000 throws {changed[0]} changed with one die for all, {changed[1]} with dice of their own")
