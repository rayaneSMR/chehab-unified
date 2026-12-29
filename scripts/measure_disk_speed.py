"""How fast can data that left the RAM come back from the disk? For the memory plans on a CPU (Lattigo): their formula uses 3 GB per
second, which was assumed (BACKENDS of RL/fhe_rl/memory_planner.py).

    python3 scripts/measure_disk_speed.py --out results.csv /tmp /scratch/$USER

For each folder, one file of random data is written there, then pieces of it, as large as keys and ciphertexts, are read in a random
order, then written. The cache of the system is avoided (O_DIRECT): it is RAM too, and a program with a memory limit cannot count on it.
/dev/shm, if given, is the RAM itself: the best that could be reached. The files are deleted at the end.

The result of each folder is a line: time of a transfer = delay + size / speed. Only the standard library, Python 3.8 or more, Linux."""
import argparse
import csv
import mmap
import os
import random
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MB = 2 ** 20
DIRECT = getattr(os, "O_DIRECT", 0)


def kind_of(folder: Path) -> str:
    """The type of file system and its device."""
    best = ("", "?", "?")
    try:
        for line in open("/proc/mounts"):
            device, where, kind = line.split()[:3]
            if (str(folder) + "/").startswith(where.rstrip("/") + "/") and len(where) >= len(best[0]):
                best = where, kind, device
    except OSError:
        pass
    return f"{best[1]} on {best[2]}"


def open_file(path: Path, flags: int) -> tuple:
    """(descriptor, whether the cache is avoided)."""
    if DIRECT:
        try:
            return os.open(path, flags | DIRECT, 0o600), True
        except OSError:                          # tmpfs does not know it
            pass
    return os.open(path, flags, 0o600), False


def buffer(size: int) -> mmap.mmap:
    return mmap.mmap(-1, size)                   # aligned on a page, as O_DIRECT asks


def prepare(path: Path, size: int) -> float:
    """Writes the file, in pieces of 16 MB of random data (a disk could compress zeros). MB per second."""
    piece, start = buffer(16 * MB), None
    fd, _ = open_file(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    total = 0.0
    try:
        for _ in range(size // len(piece)):
            piece[:] = os.urandom(len(piece))
            start = time.perf_counter()
            if os.write(fd, piece) != len(piece):
                raise OSError("the file could not be written whole")
            total += time.perf_counter() - start
        start = time.perf_counter()
        os.fsync(fd)
        total += time.perf_counter() - start
    finally:
        os.close(fd)
    return size / MB / total


def transfers(path: Path, file_size: int, size: int, count: int, threads: int, write: bool, rng) -> list:
    """Seconds of each transfer of ``size`` bytes, at random places. With several threads: of each group of ``threads``, by transfer."""
    fd, direct = open_file(path, os.O_WRONLY if write else os.O_RDONLY)
    pieces = [buffer(size) for _ in range(threads)]
    if write:
        for piece in pieces:
            piece[:] = os.urandom(size)
    places = [rng.randrange((file_size - size) // 4096 + 1) * 4096 for _ in range(count * threads)]

    def one(piece, place):
        done = os.pwrite(fd, piece, place) if write else os.preadv(fd, [piece], place)
        if done != size:
            raise OSError(f"{done} bytes instead of {size}")
    found = []
    try:
        with ThreadPoolExecutor(threads) as pool:
            for i in range(count):
                if not direct and not write and hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)          # the next best: ask to forget the file
                here = places[i * threads:(i + 1) * threads]
                start = time.perf_counter()
                if threads == 1:
                    one(pieces[0], here[0])
                else:
                    list(pool.map(one, pieces, here))
                if write:
                    os.fsync(fd)
                found.append((time.perf_counter() - start) / threads)
    finally:
        os.close(fd)
    return found


def line(points: list) -> tuple:
    """(delay in ms, speed in GB/s) of time = delay + size / speed: least squares of the relative errors."""
    w = [1 / t ** 2 for _, t in points]
    sw, sx, sy = sum(w), sum(a * x for a, (x, _) in zip(w, points)), sum(a * t for a, (_, t) in zip(w, points))
    sxx, sxy = sum(a * x * x for a, (x, _) in zip(w, points)), sum(a * x * t for a, (x, t) in zip(w, points))
    slope = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    delay = (sy - slope * sx) / sw
    if delay < 0 or slope <= 0:                  # the times do not follow such a line: no delay
        slope, delay = sxy / sxx, 0.0
    return delay * 1e3, 1 / slope / 1e9


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--file-gb", type=float, default=8.0)
    p.add_argument("--sizes", default="0.5,1,2,4,8,16,32,64,128", help="MB of a transfer")
    p.add_argument("--count", type=int, default=40, help="transfers of each size, fewer for the largest ones")
    a = p.parse_args()
    if not DIRECT:
        print("WARNING: this system has no O_DIRECT: the cache can be measured instead of the disk")
    sizes, rng, rows = [int(float(s) * MB) // 4096 * 4096 for s in a.sizes.split(",")], random.Random(0), []
    largest, wanted = max(sizes), int(a.file_gb * 1024 * MB)
    summary = []
    for folder in a.folders:
        folder = folder.resolve()
        path = folder / f"disk_speed_{os.getpid()}.bin"
        if not folder.is_dir() or not os.access(folder, os.W_OK):
            print(f"\n{folder}: not a folder where this job can write")
            continue
        free = shutil.disk_usage(folder).free
        file_size = min(wanted, int(0.4 * free)) // (16 * MB) * (16 * MB)       # never more than 40% of the free space
        if file_size < min(wanted, 4 * largest):
            print(f"\n{folder}: {free / 1e9:.0f} GB free, too little")
            continue
        try:
            speed = prepare(path, file_size)
            fd, direct = open_file(path, os.O_RDONLY)
            os.close(fd)
            ram = kind_of(folder).split()[0] in ("tmpfs", "ramfs")
            state = "THIS IS RAM, NOT A DISK" if ram else f"cache avoided: {'yes' if direct else 'NO'}"
            print(f"\n{folder} | {kind_of(folder)} | {free / 1e9:.0f} GB free | file of {file_size / 1024 / MB:.1f} GB | {state} | writing it: {speed / 1000:.2f} GB/s", flush=True)
            print(f"{'MB':>7s} {'read ms':>9s} {'90%':>8s} {'GB/s':>6s} | {'4 at once GB/s':>14s} | {'write ms':>9s} {'GB/s':>6s}")
            points = {}
            for size in sizes:
                count, shown = max(8, min(a.count, int(4096 * MB / size))), {}
                for name, threads, write in (("read", 1, False), ("read4", 4, False), ("write", 1, True)):
                    t = sorted(transfers(path, file_size, size, count, threads, write, rng))
                    shown[name] = statistics.median(t), t[int(0.9 * (len(t) - 1))]
                    points.setdefault(name, []).append((size, shown[name][0]))
                    rows.append([folder, kind_of(folder), int(direct), name, size / MB, count, shown[name][0] * 1e3, shown[name][1] * 1e3, size / shown[name][0] / 1e9])
                print(f"{size / MB:7.1f} {shown['read'][0] * 1e3:9.3f} {shown['read'][1] * 1e3:8.3f} {size / shown['read'][0] / 1e9:6.2f} | {size / shown['read4'][0] / 1e9:14.2f} | "
                      f"{shown['write'][0] * 1e3:9.3f} {size / shown['write'][0] / 1e9:6.2f}", flush=True)
            summary.append((folder, *(x for name in ("read", "read4", "write") for x in line(points[name])), "RAM, not a disk" if ram else "" if direct else "the cache could not be avoided"))
        except OSError as e:
            print(f"\n{folder}: {e}")
        finally:
            path.unlink(missing_ok=True)
    print("\nRESULT  time of a transfer = delay + size / speed (the present formula: no delay, 3 GB/s)")
    for folder, rd, rs, _, rs4, wd, ws, remark in summary:
        print(f"{str(folder):28s} read: {rd:.3f} ms + size / {rs:.2f} GB/s (4 at once: {rs4:.2f}) | write: {wd:.3f} ms + size / {ws:.2f} GB/s{f' | {remark}' if remark else ''}")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file_system", "cache_avoided", "transfer", "mb", "count", "median_ms", "p90_ms", "gb_s"])
        w.writerows(rows)
    print(f"written: {a.out}")


if __name__ == "__main__":
    sys.exit(main())
