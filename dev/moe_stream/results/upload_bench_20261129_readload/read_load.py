"""A read load like the streamed run's: 32 threads, O_DIRECT, 128 KiB at random places of the stripe's files, for N s."""
import mmap, os, random, sys, threading, time
from pathlib import Path
secs, n_threads = float(sys.argv[1]), int(sys.argv[2])
parts = [p for p in sorted(Path("/mnt/stream/mimo-v2.6-pro-rl").glob("*.gguf")) if p.stat().st_size > 2**30]
fds = [(os.open(p, os.O_RDONLY | os.O_DIRECT), p.stat().st_size) for p in parts]
CH = 128 * 1024
done = [0] * n_threads
stop = time.time() + secs
def work(i):
    rng = random.Random(i)
    buf = mmap.mmap(-1, CH)
    while time.time() < stop:
        fd, size = rng.choice(fds)
        off = rng.randrange(0, size // CH - 1) * CH
        done[i] += os.preadv(fd, [buf], off)
ts = [threading.Thread(target=work, args=(i,)) for i in range(n_threads)]
t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
print(f"read load: {sum(done) / 1e9 / (time.time() - t0):.2f} GB/s on {n_threads} threads")
