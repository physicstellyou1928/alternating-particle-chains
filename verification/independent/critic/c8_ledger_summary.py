"""Critic: read-only per-agent summary of the shared resource ledger (never modifies it)."""
import json, collections, sys
path = sys.argv[1]
agg = collections.defaultdict(lambda: dict(n=0, wall=0.0, cpu=0.0, peak_rss=0.0, peak_cores=0.0))
for line in open(path):
    try:
        r = json.loads(line)
    except Exception:
        continue
    a = agg[r.get("agent", "?")]
    a["n"] += 1; a["wall"] += (r.get("wall_s") or 0); a["cpu"] += (r.get("cpu_s") or 0)
    a["peak_rss"] = max(a["peak_rss"], (r.get("peak_tree_rss_MiB") or 0))
    a["peak_cores"] = max(a["peak_cores"], (r.get("peak_cores_sampled") or 0))
tot = dict(n=0, wall=0.0, cpu=0.0)
print(f"{'agent':20s} {'runs':>4s} {'wall_s':>9s} {'cpu_s':>9s} {'avg_cores':>9s} {'peak_cores':>10s} {'peak_RSS_MiB':>12s}")
for k, a in sorted(agg.items()):
    print(f"{k:20s} {a['n']:4d} {a['wall']:9.1f} {a['cpu']:9.1f} {a['cpu']/max(a['wall'],1e-9):9.2f} {a['peak_cores']:10.2f} {a['peak_rss']:12.1f}")
    tot["n"] += a["n"]; tot["wall"] += a["wall"]; tot["cpu"] += a["cpu"]
print(f"{'TOTAL':20s} {tot['n']:4d} {tot['wall']:9.1f} {tot['cpu']:9.1f}")
