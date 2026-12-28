"""The numbers behind "Unlucky twice": exact chances, no simulation.     python lab.py

The table: 1,041 badly cast rotors, six motor types, by the width of the damaged patch in bars (Oganesyan 1989, Table 1).
We read the last column, 9, as "9 or more"; the paper does not say.

Model 1, one flaw: every bad rotor has one flaw, and a flaw covers 1 + Poisson(m) neighboring bars.
Model 2, flaws at random: a casting gets Poisson(L) flaws, each at a random place on the ring. The width is the shortest
stretch that holds every bad bar. L comes from the share of castings that were bad, so it is not fitted.
Each model has one fitted number for each motor type: m."""
import json
import numpy as np
from math import exp, log, factorial

#        width  1   2   3   4   5   6  7  8  9+     castings  poles
TABLE = {"A2": ([40, 53, 24, 8, 2, 3, 4, 0, 0], 1409, 2),
         "A4": ([30, 58, 60, 24, 14, 8, 1, 2, 5], 1683, 4),
         "A6": ([41, 45, 38, 13, 4, 1, 0, 4, 3], 1345, 6),
         "B2": ([62, 56, 22, 5, 0, 0, 1, 2, 3], 1460, 2),
         "B4": ([20, 42, 61, 41, 32, 14, 5, 0, 7], 1477, 4),
         "B6": ([22, 39, 45, 39, 20, 7, 4, 2, 5], 1386, 6)}      # castings: worked back from the fractions the paper prints
BARS = {71: {2: 20, 4: 18, 6: 28}, 63: {2: 18, 4: 18, 6: 28}, 80: {2: 20, 4: 28, 6: 28}}   # rotor slots by motor size (mm) and poles; the paper's motors are 4A80, so 80
MOST = 12                                                         # widest single flaw we follow; wider ones are lumped with it


def poisson(m, n):
    p = np.array([exp(-m) * m ** k / factorial(k) for k in range(n)]); p[-1] += 1 - p.sum(); return p


def width(bad, bars):
    """Shortest stretch of the ring that holds every bad bar: the ring minus its longest run of good bars."""
    at = sorted(bad); gaps = [(at[(i + 1) % len(at)] - at[i] - 1) % bars for i in range(len(at))]
    return bars - (max(gaps) if len(at) > 1 else bars - 1)


def spans(bars):
    """two[a, b, w], three[a, b, c, w]: chance that flaws of a+1, b+1 (, c+1) bars at random places measure w+1 bars (last: 9 or more)."""
    full = (1 << bars) - 1
    arc = [[sum(1 << ((s + t) % bars) for t in range(min(a + 1, bars))) for s in range(bars)] for a in range(MOST)]
    memo = {}

    def w(mask):
        if mask not in memo: memo[mask] = min(9, width([i for i in range(bars) if mask >> i & 1], bars)) - 1
        return memo[mask]
    two = np.zeros((MOST, MOST, 9)); three = np.zeros((MOST, MOST, MOST, 9))
    for a in range(MOST):
        for b in range(MOST):
            for s in range(bars):
                u = arc[a][0] | arc[b][s]; two[a, b, w(u)] += 1 / bars
                for c in range(b + 1):                                                 # b and c can be exchanged
                    for t in range(bars): three[a, b, c, w(u | arc[c][t])] += 1 / bars ** 2
    for b in range(MOST):
        for c in range(b): three[:, c, b] = three[:, b, c]
    return two, three


def one_flaw(m):
    f = poisson(m, MOST); return np.r_[f[:8], f[8:].sum()]


def at_random(m, L, S):
    """Returns the chance of each width, and the part of it that comes from rotors with two or more flaws."""
    f = poisson(m, MOST); some = 1 - exp(-L); k1 = L * exp(-L) / some; k2 = L * L / 2 * exp(-L) / some
    many = k2 * np.einsum("a,b,abw", f, f, S[0]) + (1 - k1 - k2) * np.einsum("a,b,c,abcw", f, f, f, S[1])     # 4 or more counted as 3
    return k1 * one_flaw(m) + many, many


def fit(x, law):
    """The m that makes the table most likely: golden-section search."""
    loss = lambda m: -(x * np.log(np.maximum(law(m), 1e-300))).sum()
    a, b, g = .05, 7., (5 ** .5 - 1) / 2
    while b - a > 1e-6:
        c, d = b - g * (b - a), a + g * (b - a)
        if loss(c) < loss(d): b = d
        else: a = c
    return (a + b) / 2, loss((a + b) / 2)


if __name__ == "__main__":
    X = {k: np.array(v[0], float) for k, v in TABLE.items()}; seen = sum(X.values()); bad = seen.sum(); cast = sum(v[1] for v in TABLE.values())
    mid = np.arange(1, 10); out = dict(seen=seen.tolist(), bad=int(bad), castings=cast, share_bad=bad / cast, mean_seen=float(seen @ mid / bad))
    M1 = {k: fit(x, one_flaw) for k, x in X.items()}; p1 = sum(X[k].sum() * one_flaw(M1[k][0]) for k in X)
    out["one_flaw"] = dict(expected=p1.tolist(), mean=float(p1 @ mid / bad), aic=2 * sum(v[1] for v in M1.values()) + 12, m={k: v[0] for k, v in M1.items()})
    L = {k: -log(1 - X[k].sum() / TABLE[k][1]) for k in X}; out["flaws_per_casting"] = L
    out["bad_with_two_or_more"] = float(sum(X[k].sum() * (1 - L[k] * exp(-L[k]) / (1 - exp(-L[k]))) for k in X))
    S = {b: spans(b) for b in (18, 20, 28)}
    for mm, bars in BARS.items():
        tot = many = loss = 0; ms = {}
        for k in X:
            s = S[bars[TABLE[k][2]]]; m, l = fit(X[k], lambda m: at_random(m, L[k], s)[0]); a, b = at_random(m, L[k], s)
            tot = tot + X[k].sum() * a; many = many + X[k].sum() * b; loss += l; ms[k] = m
        out["at_random_%d" % mm] = dict(expected=tot.tolist(), from_two_or_more=many.tolist(), mean=float(tot @ mid / bad), aic=2 * loss + 12, m=ms)
    json.dump(out, open("numbers.json", "w"), indent=1)
    r = lambda v: " ".join("%6.1f" % q for q in v)
    print("castings %d, bad %d: 1 in %.1f; bad rotors with two or more flaws %.1f, 1 in %.1f" % (cast, bad, cast / bad, out["bad_with_two_or_more"], bad / out["bad_with_two_or_more"]))
    print("width               " + r(mid)); print("seen                " + r(seen)); print("one flaw            " + r(p1), " average %.2f (seen %.2f) AIC %.1f" % (out["one_flaw"]["mean"], out["mean_seen"], out["one_flaw"]["aic"]))
    for mm in BARS:
        q = out["at_random_%d" % mm]; print("at random, %d mm    " % mm + r(q["expected"]), " average %.2f AIC %.1f" % (q["mean"], q["aic"])); print("  two flaws or more " + r(q["from_two_or_more"]))
