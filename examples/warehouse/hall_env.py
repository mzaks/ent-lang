"""The warehouse of hall.ent as an environment for Python.

    import hall_env

    hall = hall_env.Hall(robots=1000, seed=1)
    for _ in range(2000):
        hall.order[:] = hall_env.least_loaded(hall)   # a policy
        hall.step(8)
    print(hall.brought, hall.digest)

A `Hall` is one world of the library (env.ent with env.c, built with
`tools/ent build --shared`; `build_library()` does it, to
build/warehouse/libhall.so in the repository, and a `Hall` made with no
library there builds it first). Its robots' fields are numpy arrays that
are the world's own memory, a row a robot: `x`, `y`, `tx`, `ty` (where it
is and where it is going), `task` (FETCH, BRING, CHARGE), `wait`,
`battery`, `jobs`, `idle` (frames it has wanted a tile and not gone),
`heading`: to read. `order` is to write: which of the stations near its
shelf a robot brings what it fetched to (0 to 3, from the west:
`candidates` says which aisles those are), read by the robot in the
frame it has loaded; -1 leaves it to the seed, as the program without a
host has it.

A hall is its seed and the orders it was given: the same of both, the
same hash every frame (`digest`), on any machine the program says the
same on. `save` and `load` are the world's file, the same one
warehouse.ent keeps (`keep=`) and goes on from (`from=`).

`Halls` is many of them, stepped at once on threads of the library's
(`step`), each world one thread's; what each says is what it says alone.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_LIBRARY = ROOT / "build" / "warehouse" / "libhall.so"

FETCH, BRING, CHARGE = 0, 1, 2
COLUMNS = ("x", "y", "tx", "ty", "task", "wait", "battery", "jobs", "idle",
           "heading", "order")
NUMBERS = ("robots", "aisles", "rows", "tick", "fetched", "brought",
           "charged", "moves", "broke", "stuck", "since", "ring", "patience",
           "seed")


def build_library(library: Path = DEFAULT_LIBRARY) -> Path:
    """Builds the library with tools/ent."""
    library = Path(library)
    library.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "tools" / "ent"), "build", "--shared",
                    str(HERE / "env.ent"), "-o", str(library)], check=True)
    return library


_loaded: dict[str, ctypes.CDLL] = {}


def load_library(library=None) -> ctypes.CDLL:
    path = Path(library or os.environ.get("ENT_HALL_LIBRARY")
                or DEFAULT_LIBRARY)
    if str(path) in _loaded:
        return _loaded[str(path)]
    if not path.exists():
        if path != DEFAULT_LIBRARY:
            raise FileNotFoundError(path)
        build_library(path)
    lib = ctypes.CDLL(str(path))
    lib.hall_create.restype = ctypes.c_void_p
    lib.hall_create.argtypes = [ctypes.c_int32, ctypes.c_int64,
                                ctypes.c_int32, ctypes.c_int32]
    lib.hall_destroy.argtypes = [ctypes.c_void_p]
    lib.hall_step.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.hall_step_many.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.c_int32, ctypes.c_int32,
                                   ctypes.c_int32]
    lib.hall_column.restype = ctypes.POINTER(ctypes.c_int32)
    lib.hall_column.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.hall_number.restype = ctypes.c_int64
    lib.hall_number.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    for name in ("hall_hash", "hall_digest"):
        getattr(lib, name).restype = ctypes.c_uint64
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    for name in ("hall_save", "hall_load"):
        getattr(lib, name).restype = ctypes.c_bool
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _loaded[str(path)] = lib
    return lib


class Hall:
    """One warehouse: `robots` of them (ten to an aisle), the errands and
    breakdowns of `seed`; `ring` and `patience` as warehouse.ent has
    them (0: 64 and 1000)."""

    def __init__(self, robots=1000, seed=1, ring=0, patience=0, library=None):
        self._lib = load_library(library)
        self._world = self._lib.hall_create(robots, seed, ring, patience)
        if not self._world:
            raise MemoryError("no room for a world")
        count = self._lib.hall_number(self._world, 0)
        for which, name in enumerate(COLUMNS):
            column = np.ctypeslib.as_array(
                self._lib.hall_column(self._world, which), shape=(count,))
            if name != "order":
                column.flags.writeable = False
            setattr(self, name, column)

    def close(self):
        if self.__dict__.get("_world"):
            for name in COLUMNS:
                setattr(self, name, None)
            self._lib.hall_destroy(self._world)
            self._world = None

    def __del__(self):
        self.close()

    def __getattr__(self, name):
        # (The world's numbers by name: hall.tick, hall.brought, ...)
        if name in NUMBERS and self.__dict__.get("_world"):
            return self._lib.hall_number(self._world, NUMBERS.index(name))
        raise AttributeError(name)

    @property
    def width(self):
        """Tiles across: an aisle at every third."""
        return 3 * (self.aisles - 1) + 1

    @property
    def hash(self):
        return self._lib.hall_hash(self._world)

    @property
    def digest(self):
        """Of every frame's hash so far."""
        return self._lib.hall_digest(self._world)

    def step(self, frames=1):
        """So many frames on; how many loads were brought in them."""
        before = self.brought
        self._lib.hall_step(self._world, frames)
        return self.brought - before

    def save(self, path) -> bool:
        return self._lib.hall_save(self._world, os.fsencode(path))

    def load(self, path) -> bool:
        return self._lib.hall_load(self._world, os.fsencode(path))


class Halls:
    """Many halls stepped at once: of the seeds given, or `count` of them
    from `seed` on; what else a `Hall` takes goes to each."""

    def __init__(self, count=None, seed=1, seeds=None, threads=None, **each):
        seeds = list(seeds) if seeds is not None else [seed + i for i in range(count)]
        self.halls = [Hall(seed=s, **each) for s in seeds]
        self.threads = threads or max((os.cpu_count() or 2) - 1, 1)
        self._lib = self.halls[0]._lib
        self._worlds = (ctypes.c_void_p * len(self.halls))(
            *[hall._world for hall in self.halls])

    def __len__(self):
        return len(self.halls)

    def __iter__(self):
        return iter(self.halls)

    def __getitem__(self, i):
        return self.halls[i]

    def step(self, frames=1):
        """Every hall so many frames on; what each brought in them."""
        before = np.array([hall.brought for hall in self.halls])
        self._lib.hall_step_many(self._worlds, len(self.halls), frames,
                                 self.threads)
        return np.array([hall.brought for hall in self.halls]) - before

    def close(self):
        for hall in self.halls:
            hall.close()


# What a policy has to go by.

def candidates(hall: Hall) -> np.ndarray:
    """For every robot the aisles of the four stations it may be ordered
    to from the shelf it is fetching from, by `order` 0 to 3 (hall.ent's
    `choice`: from an even aisle the four nearest, from an odd one the
    one to the west, its own, the one to the east, and the first
    again)."""
    aisle = (hall.tx // 3)[:, None]
    which = np.arange(4)[None, :]
    to = np.where(aisle % 2 == 0, aisle - 3 + 2 * which,
                  aisle - 2 + 2 * (which % 3))
    return np.clip(to, 1, hall.aisles - 2)


def loads(hall: Hall) -> np.ndarray:
    """For every aisle how many robots are on their way to its station
    with a load."""
    bound = hall.tx[hall.task == BRING] // 3
    return np.bincount(bound, minlength=hall.aisles)


def waits(hall: Hall) -> np.ndarray:
    """For every aisle how many of those are waiting for a tile."""
    bound = hall.tx[(hall.task == BRING) & (hall.idle > 0)] // 3
    return np.bincount(bound, minlength=hall.aisles)


# Policies: each gives every robot's order.

def seeded(hall: Hall) -> np.ndarray:
    """The seed's choice, as with no host."""
    return np.full(len(hall.order), -1, dtype=np.int32)


def least_loaded(hall: Hall) -> np.ndarray:
    """The station with the fewest robots on their way to it; of several,
    the nearest, then the one to the west."""
    return Scored((-0.01, -1.0, 0.0, 0.0))(hall)


class Scored:
    """The station of the highest score, a weighted sum of what is known
    of each: how many aisles away it is, how many robots are on their way
    to it, how many of those are waiting, and whether it is to the east
    (1) or the west (-1) of the shelf. `weights`: those four."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=np.float64)

    def __call__(self, hall: Hall) -> np.ndarray:
        to = candidates(hall)
        aisle = (hall.tx // 3)[:, None]
        w = self.weights
        score = (w[0] * np.abs(to - aisle) + w[1] * loads(hall)[to]
                 + w[2] * waits(hall)[to] + w[3] * np.sign(to - aisle))
        # (The first of the best: from the west.)
        return np.argmax(score, axis=1).astype(np.int32)


def run(hall: Hall, policy, frames, every=8):
    """A hall `frames` on under a policy that gives its orders anew every
    `every` frames; how many loads were brought."""
    brought = 0
    for _ in range(0, frames, every):
        hall.order[:] = policy(hall)
        brought += hall.step(every)
    return brought


if __name__ == "__main__":
    print(build_library())
