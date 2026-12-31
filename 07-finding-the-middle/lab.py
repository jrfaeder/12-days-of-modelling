"""The second model (and the first, read the same way): Min proteins in cells of 2 to 4 um, read out the way Fischer-Friedrich et al. (2010) read theirs.
   python lab.py out.npz second --L 2.1 --T 1500 --cells 6 --seed 1 [--h 0.2] [--set name=value ...]      (versions: first, second, start)
Species: Dt MinD-ATP, Dd MinD-ADP, E MinE in the cytosol, d MinD on the membrane, de MinD with MinE, e MinE alone on the membrane,
Er MinE just released and still in its open shape, M marker of a membrane voxel. A mechanism whose rate is 0 is left out."""
import argparse, sys, time
import numpy as np
from ezgillespz import rdme
np.seterr(over="ignore")
SP = ["Dt", "Dd", "E", "d", "de", "e", "Er", "M"]
MEM = ("d", "de", "e")
NA = 6.02214076e23
# lengths in um, seconds, concentrations in uM; k2 constants in um^3/s
FE = dict(DD=2.5, DE=2.5, Dm=0.01, lam=0.5, on=0.0125, rec=0.01495, bind=0.0923, off=0.7, cD=1.636, cE=0.425,
          stay=0.0, leave=0.5, rebind=0.0, relax=0.0, bindE=None, pair=0.0, scale=1.0, cv=0.0, cvs=0.0)
C = dict(FE, DD=16, DE=10, Dm=0.013, lam=6, on=0.1, rec=0.1, bind=0.435, off=0.5, cD=1.0, cE=0.5)
SECOND = dict(C, lam=9.867, on=0.0225, rec=0.04742, bind=0.7557, off=0.3296, cD=1.547, cE=0.965, stay=0.7896, leave=0.2209, rebind=0.01964, cvs=0.21, cv=0.1)
V = {"first": FE, "second": SECOND, "start": C}       # "start": published rates with the faster drift, where our search began


def geometry(L, h, R=0.5):
    n = int(2 * np.floor(R / h + 1e-9) + 1); m = int(round(L / h))
    ax = (np.arange(n) - (n - 1) / 2) * h; z = (np.arange(m) - (m - 1) / 2) * h
    Z, Y, X = np.meshgrid(z, ax, ax, indexing="ij")
    cell = np.sqrt(X ** 2 + Y ** 2 + np.maximum(np.abs(Z) - (L / 2 - R), 0) ** 2) <= R + 1e-9
    P = np.pad(cell, 1); allin = np.ones_like(cell)
    for s in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        allin &= P[s[0]:s[0] + m, s[1]:s[1] + n, s[2]:s[2] + n]
    return cell, cell & ~allin


def build(p, L, h):
    R = 0.5; cell, mem = geometry(L, h)
    vol = np.pi * R * R * (L - 2 * R) + 4 / 3 * np.pi * R ** 3; area = 2 * np.pi * R * L
    v = vol / cell.sum()                                    # volume of one voxel, so that the smooth cell's volume is kept
    s = p["scale"]                                          # copies times s, two-body constants divided by s: same averaged model
    rules = [(["Dt", "M"], ["d", "M"], p["on"] * area / (mem.sum() * v)), (["Dt", "d"], ["d", "d"], p["rec"] / v / s),
             (["E", "d"], ["de"], p["bind"] / v / s), (["Dd"], ["Dt"], p["lam"])]
    free = "Er" if p["relax"] else "E"
    if p["stay"] < 1:
        rules.append((["de"], ["Dd", free], p["off"] * (1 - p["stay"])))
    if p["stay"] > 0:
        rules += [(["de"], ["Dd", "e"], p["off"] * p["stay"]), (["e"], [free], p["leave"])]
        if p["rebind"]:
            rules.append((["e", "d"], ["de"], p["rebind"] / v / s))
    if p["relax"]:                                          # released MinE is open and binds fast; it closes, and closed MinE binds slowly
        rules += [(["Er"], ["E"], p["relax"]), (["Er", "d"], ["de"], p["bindE"] / v / s)]
    if p["pair"]:
        rules.append((["Dt", "d", "d"], ["d", "d", "d"], p["pair"] / v ** 2 / s ** 2))
    D = dict(Dt=p["DD"], Dd=p["DD"], E=p["DE"], Er=p["DE"], d=p["Dm"], de=p["Dm"], e=p["Dm"])
    masks = {q: (mem if q in MEM else cell).ravel() for q in D}
    eng = rdme.LatticeEngine(rdme.Lattice(cell.shape), SP, D, rules, h=h, device="cpu", masks=masks)
    nD, nE = (int(round(p[k] * 1e-6 * vol * 1e-15 * NA * s)) for k in ("cD", "cE"))
    return eng, cell, mem, nD, nE


def start(cell, mem, nD, nE, rng):
    """All proteins in the cytosol, spread evenly at random."""
    x = np.zeros((cell.size, len(SP)), np.int64); pr = cell.ravel() / cell.sum()
    x[:, 0] = rng.multinomial(nD, pr); x[:, 2] = rng.multinomial(nE, pr); x[:, 7] = mem.ravel()
    return x


def residences(prof, dt=3.0, skip=150.0):
    """prof (frames, slices, species) of one cell -> complete residence times and the smoothed difference f."""
    m = prof[..., [0, 1, 3, 4]].astype(float).sum(-1); h = m.shape[1] // 2
    f = (m[:, :h].sum(1) - m[:, -h:].sum(1)) / m.sum(1)
    f = np.convolve(f, np.ones(4) / 4, "valid")[int(skip / dt):]
    for j in np.nonzero(np.abs(f) < 1e-9)[0]:                       # touching zero and going back is no switch
        f[j] = 1e-9 * np.sign(f[j - 1]) if j else 1e-9
    i = np.nonzero(np.signbit(f[1:]) != np.signbit(f[:-1]))[0]
    t = i + f[i] / (f[i] - f[i + 1])                        # the zero between two frames
    return np.diff(t) * dt, f


def summary(z, skip=150.0):
    r, F, open_ = [], [], []
    for c in range(z["prof"].shape[1]):
        a, f = residences(z["prof"][:, c], float(z["dt"]), skip); r.append(a); F.append(f)
        open_.append(len(f) * float(z["dt"]) - a.sum())
    t = np.concatenate(r); o = dict(L=float(z["L"]), n=len(t), polarity=float(np.mean(np.abs(F))), T=float(sum(len(f) for f in F) * z["dt"]))
    if len(t) > 3:
        o.update(mean=float(t.mean()), sd=float(t.std(ddof=1)), median=float(np.median(t)), gm=float(np.exp(np.log(t).mean())), gsd=float(np.exp(np.log(t).std(ddof=1))), longest=float(t.max()))
        q = t[t >= 20]
        if len(q) > 5:
            o["exponent"] = float(1 + len(q) / np.log(q / 20).sum()); o["loglik_power_minus_exp"] = float((len(q) * np.log((o["exponent"] - 1) / 20) - o["exponent"] * np.log(q / 20).sum()) - (-len(q) * np.log(q.mean() - 20) - len(q)))
    return o


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("version")
    for k, v in dict(L=2.1, T=1500.0, h=0.2, dt=3.0).items():
        a.add_argument("--" + k, type=float, default=v)
    a.add_argument("--cells", type=int, default=6); a.add_argument("--seed", type=int, default=1); a.add_argument("--set", nargs="*", default=[]); a.add_argument("--full", action="store_true")
    a = a.parse_args(); p = dict(V[a.version], **{s.split("=")[0]: float(s.split("=")[1]) for s in a.set})
    eng, cell, mem, nD, nE = build(p, a.L, a.h); rng = np.random.default_rng(a.seed); m = cell.shape[0]
    both = 1 + p["cvs"] * rng.standard_normal(a.cells)          # cells differ: in how much of both proteins they hold, and in each alone
    ND, NE = (np.maximum(1, np.round(n * both * (1 + p["cv"] * rng.standard_normal(a.cells)))).astype(int) for n in (nD, nE))
    x = np.array([start(cell, mem, i, j, rng) for i, j in zip(ND, NE)]); eng.choose_scale(x, 0.2, pilot_walkers=min(3, a.cells))
    F = int(round(a.T / a.dt)); prof = np.zeros((F, a.cells, m, 7), np.uint16); full = []; ev = 0; t0 = time.time()
    for i in range(0, F, 10):
        S = eng.run(x, a.cells, [a.dt * (j + 1) for j in range(min(10, F - i))], seed=a.seed * 100003 + i)
        for j, X in enumerate(S):
            prof[i + j] = X[:, :, :7].reshape(a.cells, m, -1, 7).sum(2)
            if a.full:
                full.append(X[0, :, 3:6].reshape(cell.shape + (3,)).astype(np.uint8))
        x = S[-1].astype(np.int64); ev += int(eng.last_events.sum())
        assert (x[:, :, [0, 1, 3, 4]].sum((1, 2)) == ND).all() and (x[:, :, [2, 4, 5, 6]].sum((1, 2)) == NE).all()
        if (i // 10) % 5 == 4 or i + 10 >= F:               # saved as it goes: a stopped run keeps what it has
            z = dict(prof=prof[:i + len(S)], dt=a.dt, h=a.h, L=a.L, nD=ND, nE=NE, events=ev, mem=mem, cell=cell, version=a.version, par=str(p))
            if a.full: z["full"] = np.array(full)
            np.savez_compressed(a.out, **z)
    s = summary(z); print(a.out.split("/")[-1], a.version, a.set, "%d MinD %d MinE, %.0f s, %.1f M/s |" % (nD, nE, time.time() - t0, ev / (time.time() - t0) / 1e6), {k: round(v, 2) for k, v in s.items()}, flush=True)
