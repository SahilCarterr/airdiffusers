"""Best-effort reuse of file-backed transformer pages between H3 sampling steps."""

import ctypes
import math
import mmap
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

_BLOCK = 4 << 20


def _stride(size):
    # Leave room for streaming the rest of the model. Never pin or reserve pages.
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            if available >= size or available < 3 << 30:
                return 0
            # Refresh two blocks per stride, up to 5/6 of available memory.
            return max(3, math.ceil(2 * size / (available * 5 / 6)))
    return 0


def _refresh(path, trace, stop):
    # mincore may report every page as present for files owned by another user.
    with open(path, "rb") as file, open(os.devnull, "wb") as sink:
        fd = file.fileno()
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            return
        stride = _stride(info.st_size)
        if not stride:
            return
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        mincore = ctypes.CDLL(None).mincore
        mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        mincore.restype = ctypes.c_int
        pages = bytearray(_BLOCK // mmap.PAGESIZE)
        vector = (ctypes.c_ubyte * len(pages)).from_buffer(pages)
        # This private mapping is only for residency queries. sendfile marks
        # cached blocks recently used without copying them into Python RAM.
        with mmap.mmap(fd, 0, access=mmap.ACCESS_COPY) as mapping:
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            while not stop.is_set():
                for offset in range(0, info.st_size - _BLOCK + 1, _BLOCK):
                    if stop.is_set():
                        return
                    if offset // _BLOCK % stride >= 2:
                        continue
                    if mincore(address + offset, _BLOCK, vector):
                        return
                    if 0 not in pages:
                        os.sendfile(sink.fileno(), fd, offset, _BLOCK)
                if b"sample completed in" in trace.read():
                    return
                stop.wait(3)


def _worker(path, log, stop):
    try:
        # Don't compete with single-pass text encoding or VAE decoding.
        if not Path(log).is_file():
            return
        with open(log, "rb") as trace:
            while not stop.wait(1):
                progress = trace.read()
                if b"sample completed in" in progress:
                    return
                if b"sampling started:" in progress:
                    _refresh(path, trace, stop)
                    return
    except (AttributeError, OSError, ValueError, OverflowError):
        # Unsupported filesystem, syscall or restricted runtime. The engine
        # independently reads all weights and needs no cache management.
        return


@contextmanager
def reuse_pages(path, log, enabled):
    if not enabled or sys.platform != "linux":
        yield
        return
    stop = threading.Event()
    thread = threading.Thread(target=_worker, args=(path, log, stop), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
