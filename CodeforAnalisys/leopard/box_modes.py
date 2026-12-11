"""Mirror growth at the wavevectors that fit in the 20 d_i x 20 d_i box, bi-Maxwellian ions.

Usage: python box_modes.py BETA_PAR_I A_I BETA_PAR_E A_E TAG [GAMMA_GUESS]
For each box mode (n_par, m_perp) it follows the non-propagating root along the mode's angle
from k = 0.1 to the box wavenumber, and also reports the largest gamma on that angle.
Run it with the measured (beta_par_i, A_i, beta_par_e, A_e) at several times to follow the
mirror drive along a run's history.
"""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import lp, numpy as np
from concurrent.futures import ThreadPoolExecutor
bpar, A, bpe, Ae = (float(x) for x in sys.argv[1:5]); tag = sys.argv[5]
g0 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.03
k1 = 2*np.pi/20.0
ions = dict(beta_par=bpar, beta_perp=A*bpar); el = dict(beta_par=bpe, beta_perp=Ae*bpe)
modes = [(n, m) for n in (1, 2) for m in (1, 2, 3, 4, 5)]
def one(nm):
    n, m = nm; th = np.degrees(np.arctan2(m, n)); kb = k1*np.hypot(n, m)
    ks = np.linspace(0.1, kb, 40)
    out,_ = lp.run(0.1, kb, 40, th, (1e-4, g0), (1e-5, g0/6), ions=ions, electrons=el)
    # continuum max along this angle (non-propagating only) + value at the box k
    np_ok = out[np.abs(out[:,1]) < 1e-3] if len(out) else out
    gb = out[-1] if len(out) == 40 else None
    gm = np_ok[np.argmax(np_ok[:,2])] if len(np_ok) else None
    return nm, th, kb, gb, gm
with ThreadPoolExecutor(7) as ex:
    for (n,m), th, kb, gb, gm in ex.map(one, modes):
        s = f"(n_par={n}, m_perp={m}) theta={th:5.1f} k={kb:.3f}: "
        s += (f"omega_r={gb[1]:+.4f} gamma={gb[2]:+.4f}" if gb is not None else "branch lost")
        s += (f" | max on this angle gamma={gm[2]:+.4f} at k={gm[0]:.3f}" if gm is not None else "")
        print(s)
