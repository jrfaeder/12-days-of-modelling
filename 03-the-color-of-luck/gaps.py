"""Reads the borders recorded by lab.py the way Korolev and colleagues read their plates (2011).

    python gaps.py                 # every version in runs/, pooled over seeds
    python gaps.py 2700_0_1_0      # one version
    python gaps.py rival 32        # no colony: borders that are plain random walks straying this far

For each version this prints how wide one patch is, how many cells of that size would fit in a layer of it,
how far a border strays, and the power. Straying is a length: half the sideways variance of a border divided by
the distance the colony has grown, in micrometers. Korolev and colleagues measured 32 +- 2 micrometers over
390 borders in E. coli, and a variance growing as distance to the power 1.31 +- 0.1.

Borders are followed from 1 mm of growth onward, on a circle from radius 3 to 8 mm. Both errors are bootstraps
over borders. Seconds, numpy only, once the runs exist.
"""
import glob, os, sys
import numpy as np
from math import erf

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
FRONT_UM = 70.0   # how far the real front moves in one doubling: 0.013 um/s over a 90 min doubling (Hallatschek and colleagues 2007)
CELL_UM = 1.7     # width of an E. coli cell, for counting how many fit in one patch (Yu and colleagues 2021)
MEASURED = (32.0, 2.0)   # straying in E. coli, Korolev and colleagues 2011, Table 1 and Eq. 10


def walls(z, ri=3.0, rf=8.0):
    """2011 reading: variance of a border's angle against 1/ri - 1/r; half the slope is the straying length (um).
    The steps of a straight front are put on a circle, as the colonies in that paper were round."""
    um = float(z["um"]) / 1000; r = ri + z["mm"]; dx = np.diff(np.concatenate([np.zeros((len(z["d"]), 1)), z["d"]], 1), axis=1) * um
    phi = np.cumsum(dx / r, 1); ok = r <= rf; X = 1 / ri - 1 / r[ok]
    slope = lambda p: 500 * (X * (p ** 2).mean(0)).sum() / (X ** 2).sum()
    g = np.random.default_rng(0); b = [slope(phi[g.integers(0, len(phi), len(phi))][:, ok]) for _ in range(300)]
    return slope(phi[:, ok]), np.std(b)


def power(z, lo=0.25, hi=5.0):
    """How the sideways variance grows with distance. A plain random walk gives 1."""
    mm = z["mm"]; um = float(z["um"])
    ok = (mm > max(lo, 3 * um / 1000) * (1 + 1e-9)) & (mm <= max(hi, 0.04 * um))   # strictly past 3 patches: at exactly 3 the test is a coin flip in the last bit
    f = lambda d: np.polyfit(np.log(mm[ok]), np.log((d[:, ok] ** 2).mean(0)), 1)[0]
    g = np.random.default_rng(0); d = z["d"]; return f(d), np.std([f(d[g.integers(0, len(d), len(d))]) for _ in range(300)])


def het_D(ring, het, R0):
    """2017 reading: chance that two points an angle apart differ = erf((1 + R0/L) angle / angle_c) / 2,
    angle_c = sqrt(8 D / R0). Returns the straying length it reports, in um."""
    M = het.shape[-1]; a = np.arange(M // 2) * 2 * np.pi / M; h = het.reshape(-1, M)[:, :M // 2].mean(0); s = 1 + R0 / (ring - R0)
    Ds = np.geomspace(0.5, 1000, 400); ok = a < 1.0
    err = [((0.5 * np.array([erf(s * q / np.sqrt(8 * D / 1000 / R0)) for q in a[ok]]) - h[ok]) ** 2).sum() for D in Ds]
    return float(Ds[int(np.argmin(err))])


def patch_um(z):
    """How wide one patch is, from the speed of the simulated front and the real one."""
    return FRONT_UM / (float(z["v"]) * np.log(2))


def pool(name, off=1.0):
    """Every seed of one version, with the borders followed from `off` mm of growth onward."""
    ps = sorted(glob.glob(os.path.join(RUNS, "strip_%s_s*.npz" % name)))
    if not ps: return None
    zs = [np.load(p) for p in ps]
    um = float(np.mean([patch_um(z) for z in zs])); k = int(off / um * 1000)
    d = np.concatenate([z["d"] for z in zs])
    mm = np.arange(1, d.shape[1] + 1) * patch_um(zs[0]) / 1000
    return dict(d=d[:, k:] - (d[:, k - 1:k] if k else 0), mm=mm[:d.shape[1] - k], um=um, seeds=len(zs))


def rival(D_um, worlds=200):
    """No colony: borders are independent random walkers on a growing circle that vanish when two meet.
    Says what the two readings above would report for a walk that really strays D_um."""
    g = np.random.default_rng(1); D, dr, M, H, V = D_um / 1000, 0.01, 1440, [], []
    for w in range(worlds):
        x = np.sort(g.uniform(0, 2 * np.pi, 400)); r = 2.0; start = None
        while r < 10:
            x = x + g.normal(0, np.sqrt(2 * D * dr), len(x)) / r; r += dr
            while len(x) > 1 and (np.diff(x) < 0).any():
                i = int(np.argmin(np.diff(x))); x = np.delete(x, [i, i + 1]); start = None if start is None else np.delete(start, [i, i + 1])
            if len(x) > 1 and x[-1] - x[0] > 2 * np.pi: x = x[1:-1]; start = None if start is None else start[1:-1]
            if start is None and r >= 4: start = x.copy()
        z = 1.0 - 2 * (np.searchsorted(np.sort(x % (2 * np.pi)), np.arange(M) * 2 * np.pi / M) % 2); f = np.fft.rfft(z)
        H.append((1 - np.fft.irfft(f * f.conj(), M) / M) / 2); V += list(x - start)
    print("a plain random walk straying %.0f um: read from borders %.0f um, read the 2017 way %.0f um, borders left at 10 mm %.1f"
          % (D_um, 500 * np.var(V) / (1 / 4 - 1 / 10), het_D(10.0, np.array(H), 3.5), len(V) / worlds))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rival":
        rival(float(sys.argv[2]) if len(sys.argv) > 2 else 32.0); sys.exit()
    names = sys.argv[1:] or sorted({os.path.basename(p)[6:].rsplit("_s", 1)[0] for p in glob.glob(os.path.join(RUNS, "strip_*.npz"))})
    if not names: raise SystemExit("no runs in %s yet. Try: python lab.py strip 16 0.05 0 0 4 1" % RUNS)
    print("measured in E. coli: straying %g +- %g um, power 1.31 +- 0.1 (Korolev and colleagues 2011)" % MEASURED)
    for nm in names:
        z = pool(nm)
        if z is None: print("%-14s (no runs)" % nm); continue
        D, p = walls(z), power(z)
        agrees = abs(D[0] - MEASURED[0]) <= 2 * (D[1] ** 2 + MEASURED[1] ** 2) ** .5
        print("%-14s %d seed(s), %d borders, patch %.0f um (%.0f cells in a layer), straying %.1f (%.1f) um, power %.2f (%.2f) | straying %s the measured %g"
              % (nm, z["seeds"], len(z["d"]), z["um"], (z["um"] / CELL_UM) ** 2, D[0], D[1], p[0], p[1],
                 "agrees with" if agrees else "differs by more than the errors from", MEASURED[0]))
