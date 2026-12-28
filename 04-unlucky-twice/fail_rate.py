"""How often did the machine fail? A failure rate fitted to the 1989 table.      python fail_rate.py [closed]

The model is "both" of two_stories.py: ordinary flaws land at random, and on top a share of the bad rotors is the machine's,
with damage about w bars wide. Unknown: the share, w, and the usual size of an ordinary flaw for each of six motor types.
1. Particle filter: each particle is one guess at all eight. The 1,041 rotors come in one at a time, in random order; guesses
   that predict them well multiply, the others die out. After each round of copying, every particle takes a few random steps
   that keep the right odds (resample-move). The chance of each rotor is exact, so only the guesses are random.
2. The same odds added up on a grid, with no particles: the check.
3. Penalized: extra settings must earn their place (AIC and BIC), or zero gets even odds beforehand. Both can choose exactly 0.
"closed" reads nine as exactly nine; otherwise nine or more."""
import json, sys, time
import numpy as np
import lab, two_stories as t

LM = np.log(t.M); TOP = .5                                   # shares above a half are not considered


class Table:
    def __init__(self, X, both, closed):
        self.X, self.closed, self.keys = X, closed, list(X)
        self.B = np.array([both[k] for k in X]); self.n = np.array([X[k] for k in X])
        self.left = np.repeat(np.arange(6), 9); self.mid = np.tile(np.arange(9), 6)

    def chances(self, P):
        """P: (particles, share, w, log m x 6) -> (particles, type, 9 widths), between the grid points in a straight line."""
        s, w, lm = P[:, 0], P[:, 1], P[:, 2:]
        i = np.interp(s, t.SHARE, np.arange(len(t.SHARE))); a = np.minimum(i.astype(int), len(t.SHARE) - 2); fa = (i - a)[:, None, None]
        j = (lm - LM[0]) / (LM[1] - LM[0]); b = np.minimum(j.astype(int), len(LM) - 2); fb = (j - b)[:, :, None]; k = np.arange(6)[None]; a = a[:, None]
        base = (1 - fb) * ((1 - fa) * self.B[k, b, a] + fa * self.B[k, b, a + 1]) + fb * ((1 - fa) * self.B[k, b + 1, a] + fa * self.B[k, b + 1, a + 1])
        c = np.interp(w, t.W, np.arange(len(t.W))); d = np.minimum(c.astype(int), len(t.W) - 2); fc = (c - d)[:, None]; q = (1 - fc) * Q[d] + fc * Q[d + 1]
        return t.table9((1 - s)[:, None, None] * base + s[:, None, None] * q[:, None], self.closed)


Q = np.array([t.machine(w, "poisson") for w in t.W])


def particles(T, n=4000, zero=False, widths=(2., 20.), seed=1, keep=(), steps=6):
    """Returns the guesses left at the end, and the log of the average chance they gave the table (the evidence)."""
    r = np.random.default_rng(seed); lo = np.r_[0, widths[0], np.full(6, LM[0])]; hi = np.r_[TOP, widths[1], np.full(6, LM[-1])]
    P = lo + (hi - lo) * r.random((n, 8)); P[:, 0] *= not zero
    rot = np.repeat(np.arange(54), T.n.astype(int).ravel()); r.shuffle(rot); seen = np.zeros(54); logw = np.zeros(n); ev = 0.; C = np.log(np.maximum(T.chances(P).reshape(n, 54), 1e-300)); film = []
    for c, x in enumerate(rot):
        if c in keep: film.append((c, P[r.choice(n, 600, p=np.exp(logw - logw.max()) / np.exp(logw - logw.max()).sum())].copy()))
        logw = logw + C[:, x]; seen[x] += 1; w = np.exp(logw - logw.max()); ess = w.sum() ** 2 / (w ** 2).sum()
        if ess < n / 2 or c == len(rot) - 1:
            ev += np.log(w.mean()) + logw.max(); at = np.searchsorted(np.cumsum(w) / w.sum(), (np.arange(n) + r.random()) / n).clip(0, n - 1); P, C = P[at], C[at]; logw = np.zeros(n)
            L = C @ seen; sd = np.cov(P.T) + 1e-12 * np.eye(8); F = np.linalg.cholesky(sd)
            for h in range(steps):
                N = P + (r.standard_normal((n, 8)) @ F.T) * (.8, .25)[h % 2]; N[:, 0] = 0 if zero else np.abs(N[:, 0])
                ok = ((N >= lo) & (N <= hi)).all(1); N[~ok] = P[~ok]; CN = np.log(np.maximum(T.chances(N).reshape(n, 54), 1e-300)); LN = CN @ seen
                go = ok & (np.log(r.random(n)) < LN - L); P[go], C[go], L[go] = N[go], CN[go], LN[go]
    film.append((len(rot), P[:600].copy())); return P, ev, film


def grid(T):
    """log chance of the table for every (share, w), the ordinary flaw sizes averaged out. No particles."""
    both = {k: T.B[i] for i, k in enumerate(T.keys)}; return t.score(both, T.closed, "poisson", T.X)


def summary(D, widths=(2., 20.)):
    """From the grid: odds of zero (even odds beforehand), middle and 95% limit of the share, best share and what it gains."""
    s = np.linspace(0, TOP, 2001); c = np.where((t.W >= widths[0]) & (t.W <= widths[1]))[0]; tw = np.ones(len(c)); tw[[0, -1]] = .5 if len(c) > 1 else 1; tw /= tw.sum()
    E = np.array([np.interp(s, t.SHARE, D[:, j]) for j in c]); top = E.max(); p = tw @ np.exp(E - top); z = D[0, 0]
    factor = np.log(p.mean()) + top - z; cdf = np.cumsum(p) / p.sum(); i, j = np.unravel_index(D[:, c].argmax(), D[:, c].shape)
    return dict(zero=1 / (1 + np.exp(factor)), log_factor=factor, middle=s[np.searchsorted(cdf, .5)], limit=s[np.searchsorted(cdf, .95)], best=t.SHARE[i], w=t.W[c[j]], gain=D[i, c[j]] - z)


if __name__ == "__main__":
    closed = "closed" in sys.argv; t0 = time.time(); T = Table(t.X, t.both(), closed); D = grid(T); N = sum(x.sum() for x in t.X.values()); out = {}
    print("nine read as %s;  tables ready in %.0f s" % ("exactly nine" if closed else "nine or more", time.time() - t0))
    z = [particles(T, zero=True, seed=100 + i)[1] for i in range(4)]
    for name, wd in (("failures 2 to 20 bars wide", (2., 20.)), ("failures 7 to 20 bars wide", (7., 20.))):
        g = summary(D, wd); R = [particles(T, widths=wd, seed=i) for i in range(4)]; s = np.concatenate([r[0][:, 0] for r in R]); e = np.array([r[1] for r in R]) ; f = np.log(np.exp(e - e.max()).mean()) + e.max() - np.log(np.exp(np.array(z) - max(z)).mean()) - max(z)
        print("\n%s" % name)
        print("  particles: share, middle %.2f%%, 95%% sure below %.2f%%  (four runs: %s);  chance of exactly zero, from even odds, %.1f%%" % (100 * np.median(s), 100 * np.quantile(s, .95), ", ".join("%.2f" % (100 * np.quantile(r[0][:, 0], .95)) for r in R), 100 / (1 + np.exp(f))))
        print("  exact:     share, middle %.2f%%, 95%% sure below %.2f%%;  chance of exactly zero %.1f%%" % (100 * g["middle"], 100 * g["limit"], 100 * g["zero"]))
        print("  best single setting: %.1f%% of the bad rotors, %.1f bars wide, %.2f times luck.  Penalized: AIC keeps %s, BIC keeps %s" % (100 * g["best"], g["w"], np.exp(g["gain"]), "the failures" if g["gain"] > 2 else "ZERO", "the failures" if g["gain"] > np.log(N) else "ZERO"))
        out[name] = dict(particles=dict(middle=float(np.median(s)), limit=float(np.quantile(s, .95)), zero=float(1 / (1 + np.exp(f)))), exact={k: float(v) for k, v in g.items()})
    print("\nbest share if failures were w bars wide:", "  ".join("%d: %.2f%%" % (w, 100 * t.SHARE[D[:, abs(t.W - w).argmin()].argmax()]) for w in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15)))
    json.dump(out, open("fail_rate_%s.json" % ("closed" if closed else "open"), "w"), indent=1); print("%.0f s" % (time.time() - t0))
