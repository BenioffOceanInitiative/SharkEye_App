"""Measure SharkEye's memory while it processes video (macOS).

Runs the real GUI offscreen through ``headless_review_harness.py`` and samples the
process every second: resident size (psutil) and the macOS *physical footprint*
(``top -stats mem``), which — unlike RSS — includes the Metal buffers PyTorch MPS
allocates. A ``footprint(1)`` category breakdown is dumped at every new peak and
once on the idle Review screen. See docs/MEMORY_PROFILE.md for the numbers this
produced and what they mean.

Usage:
    python src/profile_memory.py --video clip.mp4 [--video more.mp4] --out /tmp/memprofile
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))


def top_footprint_mb(pid):
    out = subprocess.run(["top", "-l", "1", "-pid", str(pid), "-stats", "mem"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    m = re.search(r"^\s*([\d.]+)([KMG])", out[-1]) if out else None
    if not m:
        return -1
    return round(float(m.group(1)) / {"K": 1024, "M": 1, "G": 1 / 1024}[m.group(2)])


def dump_footprint(pid, path):
    with open(path, "w") as f:
        f.write(subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", action="append", required=True)
    ap.add_argument("--out", required=True, help="directory for mem.csv, harness.log, footprint_*.txt")
    ap.add_argument("--timeout", type=int, default=1500, help="harness timeout (s)")
    ap.add_argument("--idle", type=int, default=30, help="seconds to keep sampling on the Review screen")
    ap.add_argument("--harness-arg", action="append", default=[],
                    help="extra argument passed to headless_review_harness.py (repeatable)")
    args = ap.parse_args()
    if sys.platform != "darwin":
        sys.exit("profile_memory.py relies on macOS `top` and `footprint`.")
    os.makedirs(args.out, exist_ok=True)

    cmd = [sys.executable, os.path.join(HERE, "headless_review_harness.py"),
           "--shots", os.path.join(args.out, "shots"), "--timeout", str(args.timeout),
           "--shot-interval", "20"] + args.harness_arg
    for v in args.video:
        cmd += ["--video", os.path.abspath(v)]
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUNBUFFERED="1")
    t0 = time.time()
    log_path = os.path.join(args.out, "harness.log")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, cwd=os.path.dirname(HERE))
    ended = threading.Event()

    def pump():
        for line in proc.stdout:
            log.write(f"{time.time() - t0:8.1f}  {line}")
            log.flush()
            if "[end]" in line:
                ended.set()
    threading.Thread(target=pump, daemon=True).start()

    ps = psutil.Process(proc.pid)
    rows = []
    with open(os.path.join(args.out, "mem.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "rss_mb", "footprint_mb", "threads"])
        peak, last_dump, end_at = (0.0, 0), -99.0, None
        while proc.poll() is None:
            t = round(time.time() - t0, 1)
            try:
                rss = round(ps.memory_info().rss / 2**20)
                fp = top_footprint_mb(proc.pid)
                threads = ps.num_threads()
            except psutil.Error:
                break
            w.writerow([t, rss, fp, threads]); f.flush()
            rows.append((t, rss, fp))
            if fp > peak[1] and t - last_dump > 5:
                dump_footprint(proc.pid, os.path.join(args.out, f"footprint_{int(t):04d}s_{fp}MB.txt"))
                last_dump = t
            if fp > peak[1]:
                peak = (t, fp)
            if ended.is_set() and end_at is None:
                end_at = t
            if end_at is not None and t - end_at >= args.idle:
                # The harness idles on the Review screen after [end]; capture that state and stop.
                dump_footprint(proc.pid, os.path.join(args.out, "footprint_review_idle.txt"))
                proc.kill()
                break
            time.sleep(1)
    proc.wait()

    if not rows:
        sys.exit("no samples recorded; see " + log_path)
    print(f"peak physical footprint: {peak[1]} MB at t={peak[0]}s")
    print(f"review screen idle:      {rows[-1][2]} MB")
    print("t(s)   rss_mb  footprint_mb")
    for t, rss, fp in rows[::max(1, len(rows) // 20)]:
        print(f"{t:6.1f} {rss:7d} {fp:10d}")
    print(f"details: {args.out}/mem.csv, harness.log, footprint_*.txt")


if __name__ == "__main__":
    main()
