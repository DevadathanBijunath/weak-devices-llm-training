"""Fast checks of the simulator's coordinator logic with a tiny model (about a minute on a laptop CPU). Run: python tests/test_sim.py"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import numpy as np, torch, sim
torch.set_num_threads(1)
STEPS = 300
def run(devs, **kw): return sim.score(sim.simulate(devs, 1, steps=STEPS, rule='average', size='tiny', **kw)[STEPS], 'tiny')
HONEST = [sim.STRONG] + [sim.WEAK] * 3

def test_repeatable():
    a = sim.simulate(HONEST, 1, steps=100, size='tiny', rule='average'); b = sim.simulate(HONEST, 1, steps=100, size='tiny', rule='average')
    assert np.array_equal(a[100], b[100]), 'same seed must give the same model'

def test_check_stops_bad_devices():
    honest = run(HONEST)
    for bad in (sim.BADN, sim.BADF):   # a broken device (random, 10x long) and a cheating one (reversed, 4x long)
        devs = [sim.STRONG] + [sim.WEAK] * 2 + [bad]
        saved = run(devs, check=True)
        if bad['bad'] == 'flip': hurt = run(devs); assert saved < hurt, f"cheat: the check should help ({saved:.3f} vs {hurt:.3f})"
        assert saved < honest + 0.05, f"{bad['bad']}: with the check, close to an honest network ({saved:.3f} vs {honest:.3f})"

def test_check_keeps_honest_devices():
    assert run(HONEST, check=True) < run(HONEST) + 0.03, 'the check should cost little when everyone is honest'

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'): t = time.time(); fn(); print(f'ok  {name} ({time.time() - t:.0f} s)')
