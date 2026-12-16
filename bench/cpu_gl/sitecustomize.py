"""CPU rendering for MuJoCo (software OpenGL, no GPU), used by the jobs that only simulate and draw frames.

bench/cpu_gl.sh puts this folder on PYTHONPATH, so Python runs it at startup. It loads Mesa's OSMesa
library from its own folder (OSMESA_LIB, installed by cpu_gl.sh) before anything imports MuJoCo.
PyOpenGL then opens "libOSMesa.so.N" by name and gets the copy already loaded, while the rest of Mesa's
libraries stay out of the search path the other packages (PyTorch, h5py) use.
"""
import ctypes
import os

if os.environ.get("MUJOCO_GL") == "osmesa" and os.environ.get("OSMESA_LIB"):
    ctypes.CDLL(os.environ["OSMESA_LIB"], mode=ctypes.RTLD_GLOBAL)
