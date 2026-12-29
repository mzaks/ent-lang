"""Lands a thousand ships. Python holds the clock: python3 fly.py"""
import ctypes
import numpy as np

lib = ctypes.CDLL("./liblander.so")
lib.lander_new.restype = ctypes.c_void_p
lib.lander_step.argtypes = [ctypes.c_void_p]


def field(name):
    """A field of all ships: the world's own memory as a numpy array."""
    get = getattr(lib, "lander_" + name)
    get.argtypes, get.restype = [ctypes.c_void_p], ctypes.POINTER(ctypes.c_float)
    return np.ctypeslib.as_array(get(world), shape=(1000,))


world = lib.lander_new()
height, speed, engine = field("height"), field("speed"), field("engine")

ticks = 0
while height.max() > 0:
    # Brake where the ship could only just stop in time (4 - 1.6 = 2.4).
    engine[:] = speed < -np.sqrt(2 * 2.2 * height)
    lib.lander_step(world)
    ticks += 1

print(f"{ticks} ticks, all down, the hardest at {-speed.min():.1f} m/s")
