"""Outbreaks among real American schools, simulated with ezgillespz.   python schools.py all-measles-rates.csv [average]

Get the file from https://github.com/WSJ/measles-data (The Wall Street Journal, CC BY-SA 4.0). It is not included here.
The first patient is an unprotected child at some school. While ill, a patient meets children: nine meetings in ten are at the same school,
one in ten is with a child anywhere in the county. Meeting an unprotected child infects that child. Patients differ in how many they meet.
How easily measles spreads is set so that as many first patients infect nobody as in the United States from 1997 to 1999 (122 of 165).
Nothing is done to stop an outbreak: no quarantine, no closed schools, no extra vaccination."""
import collections, csv, os, statistics, sys, time, warnings
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_jacobi

PROTECTS, COUNTY, SPREAD, LEVELS = .97, .1, .30, 24      # vaccine works; meetings outside the school; how alike patients are; kinds of patient
SEEN = [602, 112, 82, 63, 6, 7]; EDGES = [1, 2, 3, 6, 25, 50, 10 ** 9]          # Mathis and others 2022, Tables 1 and 2


def load(path, average=False):
    """Children, unprotected children and county of every school with both numbers. average: every school gets its state's rate."""
    states = collections.defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        try: size, rate = float(r["enroll"]), float(r["mmr"])
        except ValueError: continue
        if size > 0 and 0 <= rate <= 100: states[r["state"]].append((size, rate, r["county"].strip()))
    N, U, where = [], [], []
    for s, schools in sorted(states.items()):
        whole = 6 if statistics.median(x[0] for x in schools) < 150 else 1                          # some states list kindergarten only
        mean = sum(a * b for a, b, _ in schools) / sum(a for a, _, _ in schools)
        for size, rate, county in schools:
            N.append(max(1, round(size * whole))); U.append(1 - PROTECTS * (mean if average else rate) / 100); where.append(s + "/" + county)
    N, U = np.array(N), np.array(U); g = np.unique(where, return_inverse=True)[1]; o = np.argsort(g, kind="stable"); N, U, g = N[o], U[o], g[o]
    return N, np.round(N * U).astype(np.int64), g, np.searchsorted(g, np.arange(g.max() + 2))


def patients():
    """Kinds of patient: how common, and how many children they meet per illness (average 1). An illness lasts a random (exponential) time, so
    each kind meets a geometric number of children, and the mixture is the negative binomial law of spread SPREAD, to 8 decimal places."""
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); x, w = roots_jacobi(LEVELS, -SPREAD, SPREAD - 1)
    return w / w.sum(), (x + 1) / 2 / SPREAD


def meetings(N, S, start, g):
    """Children met per patient, so that 122 of 165 first patients infect nobody."""
    u, w = S / N, S / S.sum(); around = (1 - COUNTY) * u + COUNTY * (np.add.reduceat(S, start[:-1]) / np.add.reduceat(N, start[:-1]))[g]
    return brentq(lambda c: (w * (1 + c * around / SPREAD) ** -SPREAD).sum() - 122 / 165, 1e-3, 1e4)


def network(N, S, c):
    """One county as reactions. S, P: children who can and can't catch it; New: just infected; I0, I1, ...: patients of each kind; M: a meeting."""
    weight, met = patients(); m = len(N); a = 4 + 4 * np.arange(m); i0 = 4 + 4 * m                    # species numbers, from 1
    first, away, prot = 1, 2, 3; sp = ["1 First() 1", "2 Away() 0", "3 Prot() %d" % (N.sum() - S.sum())]; rx = []; add = lambda l, r, k: rx.append("%d %s %s %.17g" % (len(rx) + 1, l, r, k))
    for s in range(m):
        Su, P, New, M = a[s], a[s] + 1, a[s] + 2, a[s] + 3; sp += ["%d S%d() %d" % (Su, s, S[s]), "%d P%d() %d" % (P, s, N[s] - S[s]), "%d New%d() 0" % (New, s), "%d M%d() 0" % (M, s)]
        hit = "%d,%d,%d" % (prot, P, New)
        add("%d,%d" % (first, Su), hit, 1.)                                                             # the first patient, one of the unprotected
        add("%d,%d" % (M, Su), hit, (1 - COUNTY) / N[s]); add("%d,%d" % (M, P), "%d" % P, (1 - COUNTY) / N[s]); add("%d" % M, "%d" % away, COUNTY)
        add("%d,%d" % (away, Su), hit, 1. / N.sum())
        for j in range(LEVELS):
            I = i0 + s * LEVELS + j; add("%d" % New, "%d" % I, weight[j]); add("%d" % I, "%d,%d" % (I, M), c * met[j]); add("%d" % I, "0", 1.)
    add("%d,%d" % (away, prot), "%d" % prot, 1. / N.sum())
    sp += ["%d I%d_%d() 0" % (i0 + s * LEVELS + j, s, j) for s in range(m) for j in range(LEVELS)]
    sick = ",".join(str(x) for s in range(m) for x in [a[s] + 2] + list(range(i0 + s * LEVELS, i0 + (s + 1) * LEVELS)))
    return "begin parameters\nend parameters\nbegin species\n%s\nend species\nbegin reactions\n%s\nend reactions\nbegin groups\n1 Sick %s\nend groups\n" % ("\n".join(sp), "\n".join(rx), sick)


def simulate(schools, runs, seed=1, times=(1e6,), say=False):
    """People infected in each outbreak, at the given times. The county of the first patient comes up in proportion to its unprotected children."""
    import ezgillespz as gg
    N, S, g, start = schools; c = meetings(N, S, start, g); per = np.add.reduceat(S, start[:-1]); out = []; ev = 0
    share = np.random.default_rng(seed).multinomial(runs, per / per.sum())
    for q in np.flatnonzero(share):
        b = slice(start[q], start[q + 1]); t0 = time.time(); M = gg.NetModel(network(N[b], S[b], c), "county"); t1 = time.time()
        r = gg.simulate(M, n=int(share[q]), times=list(times), seed=seed * 1000 + int(q), kind="compact", observe=["Prot"]); ev += r.events
        out.append(r["Prot"] - (N[b].sum() - S[b].sum()))
        if say and (time.time() - t0 > 3): print("county of %d schools, %d outbreaks: built in %.1f s, ran in %.1f s" % (start[q + 1] - start[q], share[q], t1 - t0, time.time() - t1), flush=True)
    return np.concatenate(out, 1), ev


if __name__ == "__main__":
    average = "average" in sys.argv; runs = int(os.environ.get("RUNS", 5000)); schools = load(sys.argv[1], average); t = time.time()
    size, events = simulate(schools, runs, int(os.environ.get("SEED", 1)), say=True); size = size[-1]
    print("872 outbreaks by people infected   " + "".join("%7s" % x for x in ("1", "2", "3-5", "6-24", "25-49", "50+")))
    print("real, 2001 to 2019                 " + "".join("%7d" % x for x in SEEN))
    print("%-35s" % ("model, every school average" if average else "model with the real schools") + "".join("%7.1f" % (872 * x) for x in np.histogram(size, EDGES)[0] / len(size)))
    print("%d outbreaks, %.0f million events, %.0f s; half of the big ones passed %d people" % (len(size), events / 1e6, time.time() - t, np.median(size[size >= 50])))
    if os.environ.get("SAVE"): np.save(os.environ["SAVE"], size)
