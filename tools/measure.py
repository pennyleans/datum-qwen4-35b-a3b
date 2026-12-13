"""Run one command and record process wall seconds, GPU busy seconds and sample count."""

import os
import subprocess
import sys
import time


def gpu_counter():
    """Return a PDH query and a function that reads cumulative engine ticks."""
    import ctypes as c
    from ctypes import wintypes as w

    class Raw(c.Structure):
        _fields_ = [("status", w.DWORD), ("stamp", w.FILETIME), ("first", c.c_longlong),
                    ("second", c.c_longlong), ("count", w.DWORD)]

    class Item(c.Structure):
        _fields_ = [("name", c.c_wchar_p), ("raw", Raw)]

    pdh = c.WinDLL("pdh")
    query, counter = w.HANDLE(), w.HANDLE()
    if pdh.PdhOpenQueryW(None, 0, c.byref(query)):
        raise OSError("PDH query unavailable")
    try:
        if pdh.PdhAddEnglishCounterW(query, r"\GPU Engine(*)\Running Time", 0, c.byref(counter)):
            raise OSError("GPU counter unavailable")
        read = pdh.PdhGetRawCounterArrayW
    except (AttributeError, OSError):
        pdh.PdhCloseQuery(query)
        raise

    def sample(prefix):
        if pdh.PdhCollectQueryData(query):
            raise OSError("PDH collection failed")
        # The engine list can grow between the size query and the read.
        for _ in range(4):
            size, count = w.DWORD(), w.DWORD()
            status = read(counter, c.byref(size), c.byref(count), None)
            if not size.value:
                if status:
                    raise OSError("GPU engine list unavailable")
                return {}
            buf = c.create_string_buffer(size.value)
            if not read(counter, c.byref(size), c.byref(count), buf):
                items = c.cast(buf, c.POINTER(Item))
                return {x.name: x.raw.first for x in items[:count.value]
                        if x.name and x.name.startswith(prefix) and x.raw.status in (0, 1)
                        and x.raw.first >= 0}
        raise OSError("GPU engine list changed")

    return sample, lambda: pdh.PdhCloseQuery(query)


def measure(command):
    sample = close = None
    if os.name == "nt":
        try:
            sample, close = gpu_counter()
        except (AttributeError, ImportError, OSError):
            pass
    peaks = {}
    samples = 0
    try:
        start = time.perf_counter()
        with subprocess.Popen(command) as child:
            prefix = "pid_%d_" % child.pid
            while sample and child.poll() is None:
                tick = time.perf_counter()
                try:
                    for name, value in sample(prefix).items():
                        peaks[name] = max(peaks.get(name, 0), value)
                    samples += 1
                except (AttributeError, OSError):
                    peaks.clear()
                    break
                try:
                    child.wait(timeout=max(0, tick + 0.1 - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    pass
            rc = child.wait()
            wall = time.perf_counter() - start
    finally:
        if close:
            close()
    # PDH ticks are 100 ns. Engines may overlap and the last sample may miss work.
    busy = "%.7f" % (sum(peaks.values()) / 1e7) if peaks else "null"
    return rc, "%.6f %s %d\n" % (wall, busy, samples)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: measure.py PATH COMMAND [ARG ...]")
    with open(sys.argv[1], "w", encoding="ascii", newline="\n") as out:
        code, line = measure(sys.argv[2:])
        out.write(line)
    sys.exit(128 - code if code < 0 and os.name == "posix" else code)
