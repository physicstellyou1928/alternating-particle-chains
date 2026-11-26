"""Compile final tables from crit.json, thresh*.json, land_*.json, defects*.json and the
resource ledger entries of this agent."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
L = lambda f: json.load(open(os.path.join(D, f))) if os.path.exists(os.path.join(D, f)) else {}
crit = L('crit.json'); th = L('thresh.json'); th.update(L('thresh_big.json'))
bd = float(crit['b_d']); bs = float(crit['b_s'])
print(f'b_s = {crit["b_s"]}\nb_d = {crit["b_d"]}\n')
print('| N | b_loc(N) Hessian | b*(N) bisection | b_ins(N) coincident insertion | b*-b_ins | b_d-b* | N(b_d-b*) |')
print('|---|---|---|---|---|---|---|')
for N in sorted(th, key=int):
    r = th[N]
    print(f"| {N} | {float(r['b_loc_hessian']):.9f} | {r['b_star']:.11f} | {r['b_ins_coincident']:.11f} | {r['b_star_minus_b_ins']:+.1e} | {bd-r['b_star']:.6f} | {int(N)*(bd-r['b_star']):.4f} |")
print()
land = L('land_small.json'); land.update(L('land_mid.json')); land.update(L('land_big.json'))
sel = [0.1, 0.3, 0.5, 0.7, 1.0, 1.08, 1.2, 1.45, 1.75, 2.05, 2.25, 2.3, 2.45, 2.47, 2.5, 3.1, 4.0, 5.0]
Ns = sorted(set(v['N'] for v in land.values()))
print('| b | ' + ' | '.join(f'N={N}' for N in Ns) + ' |')
print('|---|' + '---|' * len(Ns))
for b in sel:
    row = []
    for N in Ns:
        r = land.get(f'{N}_{b}')
        if r is None:
            row.append('')
        else:
            z = r['best']['n_zero_gaps']
            row.append(f"{r['delta']:+.4e}" + (f" (M={r['M_ins']})" if r['delta'] < -1e-12 else ''))
    print(f'| {b} | ' + ' | '.join(row) + ' |')
print()
de = L('defects.json'); de.update(L('defects256.json'))
print('| N | b | best non-U local min found - E(U) | coincident 1-pair insertion - E(U) | separated non-U minima |')
print('|---|---|---|---|---|')
for k, r in sorted(de.items(), key=lambda kv: (kv[1]['N'], kv[1]['b'])):
    print(f"| {r['N']} | {r['b']} | {r['best_nonU_delta']:+.4e} | {r['E_ins_best_minus_EU']:+.4e} | {r['best_separated_nonU_delta']} |")
# resources of this agent
led = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', 'results', 'ledger.jsonl')
rows = [json.loads(l) for l in open(led) if l.strip()]
mine = [r for r in rows if r.get('agent') == 'landscape']
print(f'\nResource ledger entries for agent=landscape: {len(mine)}')
tw = sum(r['wall_s'] for r in mine); tc = sum(r['cpu_s'] for r in mine)
pk = max(r.get('peak_tree_rss_MiB', 0) for r in mine)
print(f'total wall {tw:.1f} s, total CPU {tc:.1f} s, max peak RSS {pk:.1f} MiB, max sampled cores {max(r.get("peak_cores_sampled",0) for r in mine)}')
for r in mine:
    print(f"  {r['label'][:95]:95s} wall={r['wall_s']:8.1f}s cpu={r['cpu_s']:8.1f}s avg_cores={r['avg_cores']} peakRSS={r.get('peak_tree_rss_MiB')}MiB")
