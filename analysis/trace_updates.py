"""Per-round sizes of the strong and weak devices' updates, and the cosine between them (strong + 2 weak at 12 steps; and two equal devices)."""
import json, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, torch, sim; torch.set_num_threads(1)
out = {}
for name, devs in (('strong + 2 weak', [sim.STRONG, sim.WEAK, sim.WEAK]), ('two equal', [sim.STRONG, sim.STRONG])):
    tr = []; sim.simulate(devs, 1, rule='add' if 'weak' in name else 'average', trace=tr); out[name] = tr
    a = np.array(tr); k = len(devs)
    for lo, hi in ((0, 4), (4, 20), (20, 40)):
        seg = a[lo:hi]; print(f'{name:16} rounds {lo + 1}-{hi}: sizes ' + ', '.join(f'{seg[:, i].mean():.3f}' for i in range(k)) + '; cosine to strong ' + ', '.join(f'{seg[:, k + i].mean():.2f}' for i in range(k - 1)), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments', 'results', '2026-12-22-sim', 'trace.json'), 'w'))
