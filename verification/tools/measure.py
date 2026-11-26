#!/usr/bin/env python3
"""Resource meter: run a command, record wall time, CPU time (user+sys over the
whole process tree), average cores used, peak concurrent cores, peak total RSS of
the process tree, and peak single-process RSS.  Appends one JSON line to the
ledger.  Usage:
  python3 measure.py --label NAME [--agent WHO] [--ledger PATH] -- cmd args...
"""
import argparse, json, os, resource, subprocess, sys, threading, time
import psutil

p = argparse.ArgumentParser()
p.add_argument("--label", required=True)
p.add_argument("--agent", default="main")
p.add_argument("--ledger", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger.jsonl"))
p.add_argument("--interval", type=float, default=0.1)
p.add_argument("cmd", nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
if not cmd:
    sys.exit("no command given")

r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
t0 = time.time()
proc = subprocess.Popen(cmd)
peak_tree_rss = 0
peak_tree_pss = 0
peak_cores = 0.0
peak_procs = 0
stop = False
last_cpu = {}
last_t = time.time()

def sampler():
    global peak_tree_rss, peak_tree_pss, peak_cores, peak_procs, last_t
    try:
        root = psutil.Process(proc.pid)
    except psutil.Error:
        return
    while not stop:
        try:
            procs = [root] + root.children(recursive=True)
        except psutil.Error:
            break
        rss = 0; pss = 0; cpu_now = {}
        for q in procs:
            try:
                with q.oneshot():
                    rss += q.memory_info().rss
                    try:
                        pss += q.memory_full_info().pss
                    except Exception:
                        pass
                    ct = q.cpu_times()
                    cpu_now[q.pid] = ct.user + ct.system
            except psutil.Error:
                pass
        now = time.time()
        dt = now - last_t
        if dt > 0 and last_cpu:
            used = sum(max(0.0, v - last_cpu.get(pid, v)) for pid, v in cpu_now.items())
            peak_cores = max(peak_cores, used / dt)
        last_cpu.clear(); last_cpu.update(cpu_now); last_t = now
        peak_tree_rss = max(peak_tree_rss, rss)
        peak_tree_pss = max(peak_tree_pss, pss)
        peak_procs = max(peak_procs, len(procs))
        time.sleep(a.interval)

th = threading.Thread(target=sampler, daemon=True); th.start()
rc = proc.wait()
stop = True; th.join(timeout=2)
t1 = time.time()
r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
user = r1.ru_utime - r0.ru_utime; sys_ = r1.ru_stime - r0.ru_stime
wall = t1 - t0
rec = {
    "label": a.label, "agent": a.agent, "cmd": " ".join(cmd)[:300], "cwd": os.getcwd(),
    "start_unix": round(t0, 3), "exit_code": rc,
    "wall_s": round(wall, 3), "user_cpu_s": round(user, 3), "sys_cpu_s": round(sys_, 3),
    "cpu_s": round(user + sys_, 3),
    "avg_cores": round((user + sys_) / wall, 3) if wall > 0 else None,
    "peak_cores_sampled": round(min(peak_cores, os.cpu_count()), 3),
    "peak_tree_rss_MiB": round(peak_tree_rss / 2**20, 1),
    "peak_tree_pss_MiB": round(peak_tree_pss / 2**20, 1),
    "max_single_proc_rss_MiB": round(r1.ru_maxrss / 1024, 1),
    "peak_processes": peak_procs, "machine_cores": os.cpu_count(),
}
with open(a.ledger, "a") as f:
    f.write(json.dumps(rec) + "\n")
print("[measure] " + json.dumps(rec), file=sys.stderr)
sys.exit(rc)
