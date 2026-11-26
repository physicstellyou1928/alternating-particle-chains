#!/usr/bin/env python3
"""Read-only summary of this agent's entries in the shared resource ledger."""
import json, sys
path = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', 'results', 'ledger.jsonl')
agent = sys.argv[1] if len(sys.argv) > 1 else 'audit_riesz'
rows = []
with open(path) as fh:
    for line in fh:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get('agent') == agent:
            rows.append(r)
tw = sum(r.get('wall_s', 0) for r in rows); tc = sum(r.get('cpu_s', 0) for r in rows)
print(f"{len(rows)} metered runs for agent {agent}: total wall {tw:.1f} s, total CPU {tc:.1f} s, "
      f"max peak cores {max(r.get('peak_cores_sampled', 0) for r in rows):.2f}, "
      f"max peak tree RSS {max(r.get('peak_tree_rss_MiB', 0) for r in rows):.1f} MiB")
for r in rows:
    print(f"  {r['wall_s']:8.1f}s wall {r['cpu_s']:8.1f}s cpu  avg {r['avg_cores']:.2f} cores  peakRSS {r['peak_tree_rss_MiB']:6.1f} MiB  exit {r['exit_code']}  {r['label']}")
