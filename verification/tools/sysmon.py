#!/usr/bin/env python3
"""Whole-machine sampler: every 2 s append CPU% (all cores), busy cores, used memory."""
import psutil, time, sys
out = sys.argv[1]
psutil.cpu_percent(None)
with open(out, "a", buffering=1) as f:
    f.write("unix,cpu_percent,busy_cores,mem_used_MiB,mem_total_MiB\n")
    while True:
        time.sleep(2)
        c = psutil.cpu_percent(None); m = psutil.virtual_memory()
        f.write(f"{time.time():.1f},{c:.1f},{c/100*psutil.cpu_count():.2f},{(m.total-m.available)/2**20:.0f},{m.total/2**20:.0f}\n")
