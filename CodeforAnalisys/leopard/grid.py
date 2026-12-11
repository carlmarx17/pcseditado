"""Robust max mirror growth on a (k, theta) grid: several Muller seeds per point, keep the best
non-propagating root. Ions bi-Maxwellian (mode 0) or from a distribution file (--distr)."""
import sys, argparse; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import lp, numpy as np
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser()
for n in ("bpar","A","bpe","Ae"): ap.add_argument("--"+n, type=float)
ap.add_argument("--distr"); ap.add_argument("--ks", default="0.08,0.12,0.16,0.2,0.25,0.3,0.35,0.444")
ap.add_argument("--thetas", default="45,55,65,75,85"); ap.add_argument("--seeds", default="0.002,0.008,0.02,0.05,0.09")
a = ap.parse_args()
ions = dict(beta_par=a.bpar, beta_perp=a.A*a.bpar); el = dict(beta_par=a.bpe, beta_perp=a.Ae*a.bpe)
ks = [float(x) for x in a.ks.split(",")]; ths = [float(x) for x in a.thetas.split(",")]
seeds = [float(x) for x in a.seeds.split(",")]
def point(kt):
    k, th = kt; best = None
    for g in seeds:
        try:
            out,_ = lp.run(k, k*1.001, 3, th, (1e-4, g), (0.0, 0.0), ions=ions, electrons=el, distr=a.distr, timeout=240)
        except Exception:
            continue
        if len(out) and abs(out[0,1]) < 1e-3 and out[0,2] > 1e-4 and (best is None or out[0,2] > best):
            best = out[0,2]
    return kt, best
grid = [(k, th) for th in ths for k in ks]
res = {}
with ThreadPoolExecutor(7) as ex:
    for kt, g in ex.map(point, grid): res[kt] = g
print("theta\\k " + " ".join(f"{k:7.3f}" for k in ks))
for th in ths:
    print(f"{th:7.1f} " + " ".join(f"{res[(k,th)]:7.4f}" if res[(k,th)] else "   stab" for k in ks))
bb = max(((v,kt) for kt,v in res.items() if v), default=None); print("MAX", bb)
