"""The 2002 experiment (Kerr et al., Nature 418, 171) as a stochastic model: three E. coli strains grown for a day, diluted,
grown again, for a week, on a static plate, on a plate scrambled at each transfer, and in a flask.
C makes a toxin, S is sensitive to it, R is resistant. N is the nutrient for one new individual.
    X + N -> X + X   growth, rate g_X / K        C -> C + T   toxin made, TMAX units a day from a site full of C
    S + T -> T       the toxin kills, rate KILL / TMAX per unit             cells hop at rate D, toxin at the faster rate DT

    C + N -> C       food that C spends without gaining a cell (YIELD); its lost cells are the ones that burst and release the toxin

Measured in the paper: the growth ratios (only the flask's RC is shifted, inside its error: 1.6 for 1.91 +- 0.40), the starting
amounts, the daily dilution, the droplet layout. Chosen here: g_R (a doubling in 25 minutes). Set from the paper's other
observations: D (how fast a colony spreads), KILL (the flask's day 1; larger values change little), YIELD (the flask's food balance on day 1)
and DT, the reach of the toxin (the strain borders in the photographs). CARRY, toxin copied along with the cells, is what stops S from
returning on the scrambled plate; nobody measured it. MU: new resistant mutants, which the paper reports;
the rate lies between two values that Calcuttawala et al. 2015 measured in another strain.
Rejected: DT 3e-7 with CARRY 300 halves the excess of S, but then no border of C faces S any more.
Use 20,000 individuals a site or more for the scrambled plate: with fewer, chance leaves sites without C and S returns."""
import os
import numpy as np
from ezgillespz import rdme
np.seterr(over="ignore")
SP = ["C", "S", "R", "N", "T"]
SIDE, RAD, K = 96, 47, int(os.environ.get("RPS_K", 20000))   # sites across, plate radius in sites, individuals per full site
CELLS = 10 ** 11.09                               # cells on a full plate: the mean of R over days 3-6, mixed plate and flask
DILUTE = 0.05 / 33.75                             # 50 microliters of 33.75 ml; plate transfers were matched to it
GR = 40.0                                         # per day
W = {"plate": dict(RC=float(os.environ.get("RPS_WP", 1.9)), RS=float(os.environ.get("RPS_RS", 0.73))), "flask": dict(RC=float(os.environ.get("RPS_WF", 1.6)), RS=0.59)}
YIELD = float(os.environ.get("RPS_Y", 0.2))        # C cells made per unit of food, relative to S and R
START = {"plate": dict(C=7.63, S=8.86, R=8.76), "flask": dict(C=8.49, S=9.0, R=8.71)}    # log10 cells, Figure 2
D, KILL = float(os.environ.get("RPS_D", 0.1)), float(os.environ.get("RPS_KILL", 1e5))    # hops per day and direction; killing per day at TMAX toxin units
MU = float(os.environ.get("RPS_MU", 4e-8))            # chance per division that an S cell gives a resistant one (see mutants)
STRAY = float(os.environ.get("RPS_STRAY", 0))      # share of the printed cells that the velvet drops at a random place
CARRY = float(os.environ.get("RPS_CARRY", 30))      # toxin printed along with the cells, relative to their share
TMAX = int(os.environ.get("RPS_T", 3000))
SITE = 4.25 / RAD                                 # cm; a plate of 8.5 cm (assumed)
DT = float(os.environ.get("RPS_DT", 1e-7)) * 86400 / SITE ** 2    # toxin hops, from a diffusion constant in cm2/s that fits the borders

# the 31 droplets as printed in Figure 3b (image coordinates; plate center 1121, 352, radius 315)
DROPS = """S 1069 127;S 1175 127;S 936 186;S 1032 200;S 1118 206;C 1216 215;R 1307 212;R 897 262;R 990 267;R 1080 274;C 1166 293
S 1256 290;S 1346 298;S 929 338;R 1033 353;C 1121 362;S 1206 364;C 1294 374;R 893 409;R 990 421;S 1069 428;C 1157 439
S 1235 437;C 1335 457;C 933 499;R 1024 501;S 1108 506;S 1198 514;S 1286 527;C 1060 586;R 1157 586""".replace("\n", ";").split(";")
yy, xx = np.mgrid[:SIDE, :SIDE] - (SIDE - 1) / 2.0
DISC = np.hypot(yy, xx) <= RAD
UNIT = CELLS / (K * DISC.sum())                   # cells that one simulated individual stands for


def rules(env, room, kill=None, gr=GR):
    w = W[env]
    g = dict(R=gr, C=gr / w["RC"], S=gr / w["RS"])
    return [([s, "N"], [s, s], g[s] / room) for s in "CSR"] + [
        (["C", "N"], ["C"], g["C"] * (1 / YIELD - 1) / room),
        (["C"], ["C", "T"], TMAX / (K * YIELD)), (["S", "T"], ["T"], (KILL if kill is None else kill) / TMAX * K / room)]


LOOK = 200.0                                      # looks a day at the food of a full site


def plate_rules(kill):
    """With mutants two species only keep count: B the births of S, E the food that a cell at the site would have met."""
    r = rules("plate", K, kill)
    if MU:
        r = [(a, b + ["B"], k) if a == ["S", "N"] else (a, b, k) for a, b, k in r] + [(["N"], ["N", "E"], LOOK / K)]
    return r


def mutants(end, m, rng):
    """One simulated individual stands for many cells, so new resistant cells are followed one plate at a time in real cells
    (m, per site): each clone grows as R would on the food met at its site, and joins R once it fills an individual."""
    grown = np.exp(np.minimum(GR * end[..., 6] / LOOK, 27.0))
    m = np.where(m > 0, rng.gamma(np.maximum(m, 1e-9)) * grown, 0.0)
    n = rng.poisson(MU * UNIT * end[..., 5])
    for i, j in np.argwhere(n):                   # a mutant born when S had reached the share u of its final number
        m[i, j] += np.minimum(rng.random(n[i, j]) ** -W["plate"]["RS"], grown[i, j]).sum()
    full = np.minimum(m // UNIT, K).astype(np.int64)
    end[..., 2] += full
    return end, np.minimum(m - full * UNIT, UNIT)


def plate_engine(hop=None, kill=None):
    d = D if hop is None else hop
    m = DISC.ravel()
    e = rdme.LatticeEngine(rdme.Lattice((SIDE, SIDE)), SP + (["B", "E"] if MU else []), dict({s: d for s in "CSR"}, T=DT), plate_rules(kill), device="cpu",
                           masks={s: m for s in "CSRT"})
    e.set_scale(30 if K <= 20000 else 28)         # room for a total rate of 1.7e10 (6.9e10) per day; slow constants keep 38 bits or more
    return e


def droplets(rng, radius=4.4, drops=None):
    x = np.zeros((SIDE, SIDE, 7 if MU else 5), np.int64)
    drops = drops or [(a, (float(v) - 352) / 315 * RAD, (float(u) - 1121) / 315 * RAD) for a, u, v in (q.split() for q in DROPS)]
    if os.environ.get("RPS_LAYOUT") == "random":      # the paper's rule: each droplet C, S or R with chances 1/4, 1/2, 1/4
        drops = [(str(rng.choice(["C", "S", "R"], p=[0.25, 0.5, 0.25])), v, u) for _, v, u in drops]
    per = {s: 10 ** START["plate"][s] / UNIT / max(1, sum(a == s for a, _, _ in drops)) for s in "CSR"}
    for a, v, u in drops:
        spot = (np.hypot(yy - v, xx - u) <= radius) & DISC
        x[..., SP.index(a)][spot] += rng.poisson(per[a] / spot.sum(), spot.sum())
    x[..., 3][DISC] = K
    return x


def turn(img, angle):
    """Each site's content moved by a rotation about the plate's center (to the nearest site; kept on the plate)."""
    out = np.zeros_like(img)
    r = np.argwhere(DISC) - (SIDE - 1) / 2.0
    c, s = np.cos(angle), np.sin(angle)
    q = np.rint(np.stack([c * r[:, 0] - s * r[:, 1], s * r[:, 0] + c * r[:, 1]], 1) + (SIDE - 1) / 2.0).astype(int).clip(0, SIDE - 1)
    p = np.argwhere(DISC)
    np.add.at(out, (q[:, 0], q[:, 1]), img[p[:, 0], p[:, 1]])
    return out


def press(x, rng, mixed):
    """The velvet: each individual is carried over with probability DILUTE. mixed "scramble": the sample is spread over the
    whole plate at random; "press": four clean prints, turned between them, as in the paper."""
    new = np.zeros_like(x)
    if not mixed:
        new[..., :3] = rng.binomial(x[..., :3], DILUTE)
        if STRAY:
            lost = rng.binomial(new[..., :3], STRAY); new[..., :3] -= lost
            for j in range(3):
                new[..., j][DISC] += rng.multinomial(lost[..., j].sum(), np.full(DISC.sum(), 1.0 / DISC.sum()))
    elif mixed == "scramble":
        for j in range(3):
            n = rng.binomial(x[..., j], DILUTE).sum()
            new[..., j][DISC] = rng.multinomial(n, np.full(DISC.sum(), 1.0 / DISC.sum()))
    else:
        a = 0.0
        for sign in (0, 1, -1, 1):
            a += sign * rng.uniform(0, 2 * np.pi)
            new[..., :3] += turn(rng.binomial(x[..., :3], DILUTE / 4), a)
    new[..., 3][DISC] = K
    if CARRY:
        new[..., 4] = rng.binomial(x[..., 4], min(1.0, CARRY * DILUTE)) if not mixed else 0
        if mixed:
            new[..., 4][DISC] = rng.multinomial(rng.binomial(x[..., 4].sum(), min(1.0, CARRY * DILUTE)), np.full(DISC.sum(), 1.0 / DISC.sum()))
    return new


def run_plates(eng, mixed, reps, days, seed, frames=1, start=None):
    """-> counts at each day's end (reps, days + 1, 3) in individuals, snapshots (frames, SIDE, SIDE, 3) of replicate 0, events."""
    rng = np.random.default_rng(seed)
    x = np.stack([start if start is not None else droplets(rng) for _ in range(reps)])
    tot, film, ev = [x[..., :3].sum((1, 2))], [x[0, ..., :3]], 0
    ns, m = x.shape[-1], np.zeros((reps, SIDE, SIDE))
    for d in range(days):
        X = eng.run(x.reshape(reps, -1, ns), reps, np.linspace(0, 1, frames + 1)[1:], seed=seed * 1000 + d)
        ev += int(eng.last_events.sum())
        end = X[-1].reshape(reps, SIDE, SIDE, ns).astype(np.int64)
        if MU:
            for r in range(reps):
                end[r], left = mutants(end[r], m[r], rng)
                m[r] = rng.poisson(left * DILUTE)
                if mixed:
                    m[r] = 0 * m[r]; m[r][DISC] = rng.multinomial(rng.poisson(left.sum() * DILUTE), np.full(DISC.sum(), 1.0 / DISC.sum()))
        tot.append(end[..., :3].sum((1, 2)))
        film += [f[0].reshape(SIDE, SIDE, ns)[..., :3] for f in X[:-1]] + [end[0, ..., :3]]
        x = np.stack([press(e, rng, mixed) for e in end])
    return np.array(tot).swapaxes(0, 1), np.array(film, np.uint16 if K < 40000 else np.int32), ev


def run_flask(reps, days, seed, kill=None, frames=1):
    room = int(K * DISC.sum())
    eng = rdme.LatticeEngine(rdme.Lattice((1, 1)), SP, {}, rules("flask", room, kill), device="cpu")
    rng = np.random.default_rng(seed)
    x = np.array([[[rng.poisson(10 ** START["flask"][s] / UNIT) for s in "CSR"] + [room, 0]] for _ in range(reps)], np.int64)
    eng.choose_scale(x, 1.0, pilot_walkers=2)
    tot, film = [x[:, 0, :3]], [x[0, 0, :3]]
    for d in range(days):
        X = eng.run(x, reps, np.linspace(0, 1, frames + 1)[1:], seed=seed * 1000 + d)
        x = X[-1].astype(np.int64); film += [f[0, 0, :3] for f in X]
        tot.append(x[:, 0, :3])
        x = np.concatenate([rng.binomial(x[..., :3], DILUTE), np.full((reps, 1, 1), room), np.zeros((reps, 1, 1), np.int64)], -1)
    return np.array(tot).swapaxes(0, 1), np.array(film)
