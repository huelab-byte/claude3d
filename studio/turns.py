"""Turns: who may work on something right now.

Two commands on the same film would destroy each other's pictures, and two films drawn at the same time are both slow. A turn is a small file that
is held open and locked; Windows lets go of it by itself when the program ends, also when it crashes or the PC is switched off, so nothing is ever
left locked.

    with turns.only(work / ".busy", "This film"):  ...              somebody else has it: say so and stop
    with turns.queue(ROOT / "cache" / "drawing.busy"): ...          somebody else has it: wait for our turn
"""
import contextlib
import os
import pathlib
import sys
import time


def free_gb():
    """Memory that programs can still get, in GB (what Windows calls commit; a Blender takes 3 to 7)."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("phys", "phys_free", "page", "page_free", "virt", "virt_free", "ext")]
        q = Status(size=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q))
        return q.page_free / 2 ** 30
    except (AttributeError, OSError):
        return 16.0


_worn = set()


def patience(say=print, low=2.0, minutes=10):
    """Waits while other programs leave hardly any memory (once ten minutes, not before every picture again).
    A picture that is drawn then can come out wrong without any error: black clothes, grass in the sky."""
    for i in range(0 if low in _worn else minutes * 20):
        if free_gb() > low:
            return
        if i == 0:
            say("hardly any memory left on this PC, waiting for other programs")
        time.sleep(3)
    _worn.add(low)


def hands(most=3, each=7.0):
    """How many Blenders may work side by side now. The PC is shared with other programs, they keep 4 GB."""
    return max(1, min(most, int((free_gb() - 4) // each)))


def _grab(path):
    """The locked file, or None when somebody else holds it."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def _drop(f, path):
    f.close()
    with contextlib.suppress(OSError):
        pathlib.Path(path).unlink()


@contextlib.contextmanager
def only(path, what):
    f = _grab(path)
    if f is None:
        sys.exit(f"{what} is being worked on in another window right now. Wait until that is done (or stop it there), then try again.")
    try:
        yield
    finally:
        _drop(f, path)


@contextlib.contextmanager
def queue(path, what="film is being drawn", wait=True):
    f, told = _grab(path), False
    while f is None and wait:
        if not told:
            print(f"Another {what} right now. This one starts by itself when that is done.", flush=True)
            told = True
        time.sleep(3)
        f = _grab(path)
    try:
        yield f is not None
    finally:
        if f is not None:
            _drop(f, path)
