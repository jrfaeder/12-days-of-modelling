"""Min oscillations in a 3-D rod-shaped cell, exact SSA of the reaction-diffusion master equation (ezgillespz.rdme).
   python simulate.py <out.npz> <seed> <T> [--straight 3.5] [--h 0.1] [--mind 1] [--mine 1] [--omega 1] [--cells 1] [--dt 0.5]

Model and constants: Fange & Elf, PLoS Comput. Biol. 2, e80 (2006), Fig. 2B, and the authors' file MODEL5974712823 (BioModels):
   D_ATP -> d at the membrane       kd  = 0.0125 um/s     (the figure prints um^-1 s^-1; the file has um/s, which is a surface rate)
   D_ATP + d -> 2 d                 kdD = 9e6  /M/s
   E + d -> de                      kde = 5.56e7 /M/s
   de -> D_ADP + E                  ke  = 0.7 /s
   D_ADP -> D_ATP                   kex = 0.5 /s
   diffusion: cytosol 2.5e-8 cm2/s = 2.5 um2/s, membrane 1e-10 cm2/s = 0.01 um2/s
   geometry: cylinder 3.5 um with round caps, cytosol radius 0.50 um, membrane layer out to 0.55 um
   start: 0.818 uM D_ATP, 0.818 uM D_ADP, 0.425 uM E over the 4.0 um3 of the cell: about 4,000 MinD and 1,040 MinE

Units per voxel (side h in um, volume h^3 fL, since 1 um^3 = 1 fL = 1e-15 L):
   hop to one neighbor       D / h^2                                      2.5 / 0.01 = 250 per s at h = 0.1
   second order               k [1/M/s] / (6.02214e23 * h^3 * 1e-15)       9e6 -> 14.94, 5.56e7 -> 92.33 per pair per s at h = 0.1
   membrane attachment        flux = kd * area * concentration, shared by the N_m membrane voxels:
                              rate per molecule in such a voxel = kd * A / (N_m h^3), A = the smooth cell's membrane area
   first order                unchanged
A voxel belongs to the cell if its center is within 0.55 um of the axis segment. Membrane voxels are the cell's outermost voxels (any
of the 26 neighbors outside); each holds one immobile marker M, so M + D_ATP -> M + d can only happen there.
--omega f simulates f times the copies with every second-order constant divided by f: the averaged (rate) equations stay identical."""
import argparse, sys, time
import numpy as np
from ezgillespz import rdme

np.seterr(over="ignore")
SPECIES = ["Dt", "Dd", "E", "d", "de", "M"]
NA = 6.02214076e23


def build(straight=3.5, h=0.1, omega=1.0, R=0.55, Rin=0.50):
    n, m = int(2 * round(R / h - 0.5) + 1), int(round((straight + 2 * R) / h))
    ax = (np.arange(n) - (n - 1) / 2) * h
    z = (np.arange(m) - (m - 1) / 2) * h
    Z, Y, X = np.meshgrid(z, ax, ax, indexing="ij")
    cell = np.sqrt(X ** 2 + Y ** 2 + np.maximum(np.abs(Z) - straight / 2, 0) ** 2) <= R + 1e-9
    P = np.pad(cell, 1)
    allin = np.ones_like(cell)
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            for c in (0, 1, 2):
                allin &= P[a:a + m, b:b + n, c:c + n]
    mem = cell & ~allin
    vol = lambda r: np.pi * r * r * straight + 4 / 3 * np.pi * r ** 3
    area = (vol(R) - vol(Rin)) / (R - Rin)
    per = NA * h ** 3 * 1e-15 * omega
    rules = [(["Dt", "M"], ["d", "M"], 0.0125 * area / (mem.sum() * h ** 3)),
             (["Dt", "d"], ["d", "d"], 9e6 / per),
             (["E", "d"], ["de"], 5.56e7 / per),
             (["de"], ["Dd", "E"], 0.7),
             (["Dd"], ["Dt"], 0.5)]
    D = {"Dt": 2.5, "Dd": 2.5, "E": 2.5, "d": 0.01, "de": 0.01}
    masks = {s: cell.ravel() for s in ("Dt", "Dd", "E")}
    masks.update({s: mem.ravel() for s in ("d", "de")})
    eng = rdme.LatticeEngine(rdme.Lattice(cell.shape), SPECIES, D, rules, h=h, device="cpu", masks=masks)
    return eng, cell, mem, vol(R)


def start(cell, mem, nD, nE, rng):
    """All MinD and MinE in the cytosol, spread evenly at random, half the MinD in each nucleotide state."""
    x = np.zeros((cell.size, 6), np.int64)
    p = cell.ravel() / cell.sum()
    x[:, 0], x[:, 1], x[:, 2] = (rng.multinomial(k, p) for k in (nD - nD // 2, nD // 2, nE))
    x[:, 5] = mem.ravel()
    return x


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("seed", type=int); a.add_argument("T", type=float)
    for k, v in dict(straight=3.5, h=0.1, mind=1.0, mine=1.0, omega=1.0, dt=0.5).items():
        a.add_argument("--" + k, type=float, default=v)
    a.add_argument("--cells", type=int, default=1); a.add_argument("--full", action="store_true")
    a = a.parse_args()
    eng, cell, mem, vol = build(a.straight, a.h, a.omega)
    conc = vol * 1e-15 * NA * a.omega
    nD, nE = int(round(1.636e-6 * conc * a.mind)), int(round(0.425e-6 * conc * a.mine))
    rng = np.random.default_rng(a.seed)
    x = np.array([start(cell, mem, nD, nE, rng) for _ in range(a.cells)])
    eng.choose_scale(x, 0.2, pilot_walkers=min(4, a.cells))
    print("cell %d voxels (%.2f um3, smooth %.2f), membrane %d; %d MinD, %d MinE" % (cell.sum(), cell.sum() * a.h ** 3, vol, mem.sum(), nD, nE), flush=True)
    F = int(round(a.T / a.dt)); m = cell.shape[0]
    prof = np.zeros((F + 1, a.cells, m, 5), np.uint16)                      # counts per slice along the axis
    full = np.zeros((F + 1,) + cell.shape + (2,), np.uint8) if a.full else None   # voxel counts of d and de, cell 0
    ev, sec, t0 = 0, 0.0, time.time()

    def keep(i, X):
        prof[i] = X[:, :, :5].reshape(a.cells, m, -1, 5).sum(2)
        if a.full:
            full[i] = np.minimum(X[0, :, 3:5].reshape(cell.shape + (2,)), 255)
    keep(0, x)
    for i in range(0, F, 20):
        k = min(20, F - i)
        S = eng.run(x, a.cells, [a.dt * (j + 1) for j in range(k)], seed=a.seed * 100003 + i)
        for j, X in enumerate(S):
            keep(i + j + 1, X)
        x = S[-1].astype(np.int64)
        ev += int(eng.last_events.sum()); sec += eng.seconds
        # conservation, and nothing outside its own domain
        assert (x[:, :, [0, 1, 3, 4]].sum((1, 2)) == nD).all() and (x[:, :, [2, 4]].sum((1, 2)) == nE).all()
        assert not x[:, ~cell.ravel(), :5].any() and not x[:, ~mem.ravel(), 3:5].any() and (x[:, :, 5] == mem.ravel()).all()
        if time.time() - t0 > 20 and i % 100 == 0:
            print("t = %g, %.0f s" % ((i + k) * a.dt, sec), flush=True)
    d = dict(prof=prof, dt=a.dt, h=a.h, nD=nD, nE=nE, omega=a.omega, straight=a.straight, seed=a.seed, events=ev, seconds=sec, mem=mem, cell=cell)
    if a.full:
        d["full"] = full
    np.savez_compressed(a.out, **d)
    print("%s: %.3e events, %.0f s, %.1f M/s; MinD, MinE conserved" % (a.out, ev, sec, ev / sec / 1e6))
