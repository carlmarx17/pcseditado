/* hybrid_ic1d_kernel.c - ion push and moment collection of hybrid_ic1d.py.
 *
 * Every field is a truncated Fourier series of theta = 2 pi x, x = z/L:
 *     f(theta) = a[0] + sum_{m=1..nm} a[m] cos(m theta) + b[m] sin(m theta),
 * stored as a[0..nm] followed by b[0..nm]. The ions are collected on the same
 * harmonics, so gathering and depositing are adjoint operations: the work E
 * does on the ions is exactly the work the field equations lose. There is no
 * grid, hence no grid heating and no aliasing.
 *
 * Units: Omega_ci = v_A = d_i = B0 = n0 = 1, B0 along z, charge/mass = 1.
 */
#include <math.h>
#include <string.h>

#define NB 512      /* ions per block: every work array stays in the L1 cache */
#define MAX_MODES 64

enum { EX, EY, EZ, BX, BY, NFIELD };

/* cos and sin of 2 pi x by quarter-turn reduction (absolute error < 1e-13). */
static void cos_sin_turns(const double *x, double *c, double *s, int n)
{
  for (int i = 0; i < n; i++) {
    double t = x[i] - floor(x[i] + 0.5);
    double q = floor(4.0 * t + 0.5);
    double y = 6.283185307179586477 * (t - 0.25 * q), y2 = y * y;
    double sy = y * (1.0 + y2 * (-1.0 / 6 + y2 * (1.0 / 120 + y2 * (-1.0 / 5040
                + y2 * (1.0 / 362880 + y2 * (-1.0 / 39916800
                + y2 * (1.0 / 6227020800.0)))))));
    double cy = 1.0 + y2 * (-0.5 + y2 * (1.0 / 24 + y2 * (-1.0 / 720
                + y2 * (1.0 / 40320 + y2 * (-1.0 / 3628800
                + y2 * (1.0 / 479001600.0 + y2 * (-1.0 / 87178291200.0)))))));
    /* cos and sin of q quarter turns, q = -2..2 */
    double cq = 1.0 - fabs(q), sq = q * (2.0 - fabs(q));
    c[i] = cy * cq - sy * sq;
    s[i] = sy * cq + cy * sq;
  }
}

/* Advance the ions by dt in the given fields (half drift, Boris kick, half
 * drift) and return the harmonics of (1, vx, vy, vz) at the new positions.
 * With update = 0 the ions are left where they were: a predictor step only
 * needs the moments. dt = 0 collects the moments of the current state. */
void push_and_collect(long n, double *x, double *vx, double *vy, double *vz,
                      int nm, const double *field, double dt, double length,
                      int update, double *moments)
{
  const int nc = 2 * (nm + 1);
  const double hd = 0.5 * dt / length, hk = 0.5 * dt;
  double total[4 * 2 * (MAX_MODES + 1)] = {0.0};

#pragma omp parallel
  {
    double part[4 * 2 * (MAX_MODES + 1)] = {0.0};
#pragma omp for schedule(static)
    for (long first = 0; first < n; first += NB) {
      const int nb = (int)(n - first < NB ? n - first : NB);
      double p[NB], c1[NB], s1[NB], c[NB], s[NB];
      double f[NFIELD][NB], ux[NB], uy[NB], uz[NB];

      for (int i = 0; i < nb; i++) p[i] = x[first + i] + hd * vz[first + i];

      if (dt != 0.0) {
        cos_sin_turns(p, c1, s1, nb);
        memcpy(c, c1, sizeof c);
        memcpy(s, s1, sizeof s);
        for (int k = 0; k < NFIELD; k++)
          for (int i = 0; i < nb; i++) f[k][i] = field[k * nc];
        for (int m = 1; m <= nm; m++) {
          for (int k = 0; k < NFIELD; k++) {
            const double a = field[k * nc + m], b = field[k * nc + nm + 1 + m];
            for (int i = 0; i < nb; i++) f[k][i] += a * c[i] + b * s[i];
          }
          for (int i = 0; i < nb; i++) {
            const double cn = c[i] * c1[i] - s[i] * s1[i];
            s[i] = s[i] * c1[i] + c[i] * s1[i];
            c[i] = cn;
          }
        }
      } else {
        memset(f, 0, sizeof f);
      }

      for (int i = 0; i < nb; i++) {
        const double tx = hk * f[BX][i], ty = hk * f[BY][i], tz = hk;
        const double g = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz);
        const double ax = vx[first + i] + hk * f[EX][i];
        const double ay = vy[first + i] + hk * f[EY][i];
        const double az = vz[first + i] + hk * f[EZ][i];
        const double wx = ax + ay * tz - az * ty;
        const double wy = ay + az * tx - ax * tz;
        const double wz = az + ax * ty - ay * tx;
        ux[i] = ax + g * (wy * tz - wz * ty) + hk * f[EX][i];
        uy[i] = ay + g * (wz * tx - wx * tz) + hk * f[EY][i];
        uz[i] = az + g * (wx * ty - wy * tx) + hk * f[EZ][i];
        p[i] += hd * uz[i];
      }
      if (update)
        for (int i = 0; i < nb; i++) {
          x[first + i] = p[i] - floor(p[i]);
          vx[first + i] = ux[i];
          vy[first + i] = uy[i];
          vz[first + i] = uz[i];
        }

      cos_sin_turns(p, c1, s1, nb);
      memcpy(c, c1, sizeof c);
      memcpy(s, s1, sizeof s);
      {
        double s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
        for (int i = 0; i < nb; i++) {
          s0 += 1.0; sx += ux[i]; sy += uy[i]; sz += uz[i];
        }
        part[0] += s0; part[nc] += sx; part[2 * nc] += sy; part[3 * nc] += sz;
      }
      for (int m = 1; m <= nm; m++) {
        double a0 = 0.0, ax = 0.0, ay = 0.0, az = 0.0;
        double b0 = 0.0, bx = 0.0, by = 0.0, bz = 0.0;
        for (int i = 0; i < nb; i++) {
          a0 += c[i]; ax += ux[i] * c[i]; ay += uy[i] * c[i]; az += uz[i] * c[i];
          b0 += s[i]; bx += ux[i] * s[i]; by += uy[i] * s[i]; bz += uz[i] * s[i];
        }
        part[m] += a0; part[nc + m] += ax; part[2 * nc + m] += ay; part[3 * nc + m] += az;
        part[nm + 1 + m] += b0; part[nc + nm + 1 + m] += bx;
        part[2 * nc + nm + 1 + m] += by; part[3 * nc + nm + 1 + m] += bz;
        for (int i = 0; i < nb; i++) {
          const double cn = c[i] * c1[i] - s[i] * s1[i];
          s[i] = s[i] * c1[i] + c[i] * s1[i];
          c[i] = cn;
        }
      }
    }
#pragma omp critical
    for (int k = 0; k < 4 * nc; k++) total[k] += part[k];
  }

  for (int k = 0; k < 4; k++)
    for (int j = 0; j < nc; j++)
      moments[k * nc + j] = total[k * nc + j] * ((j % (nm + 1)) ? 2.0 : 1.0) / (double)n;
}
