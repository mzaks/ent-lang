"""A thousand steps of rain, told from Python: python3 rain.py"""
import ctypes
import numpy as np

lib = ctypes.CDLL("./librain.so")
lib.rain_new.restype = ctypes.c_void_p
lib.rain_step.argtypes = lib.rain_print.argtypes = lib.rain_height.argtypes = [ctypes.c_void_p]
lib.rain_print.restype = ctypes.c_longlong
lib.rain_height.restype = ctypes.POINTER(ctypes.c_float)

world = lib.rain_new()
height = np.ctypeslib.as_array(lib.rain_height(world), shape=(1000000,))
for step in range(1000):
    lib.rain_step(world)
print(f"the drops are at {height.mean():.1f} on average, fingerprint {lib.rain_print(world)}")
