"""Check LEOPARD against linear_theory.py: parallel ion-cyclotron mode, bi-Maxwellian ions,
beta_par_i = 5, A_i = 2. Expected at k d_i = 0.314: gamma = 0.1236, omega_r = 0.430."""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import lp, numpy as np
# bi-Maxwellian IC at near-parallel propagation; ours: gamma=0.1236, omega_r=0.430 at k=0.314
out, p = lp.run(0.20, 0.70, 26, 0.5, (0.33, 0.10), (0.02, 0.005),
                ions=dict(beta_par=5.0, beta_perp=10.0), electrons=dict(beta_par=1.0, beta_perp=1.0))
for r in out: print(f"{r[0]:.3f} {r[1]:+.4f} {r[2]:+.5f}")
print(p.stderr[-500:])
