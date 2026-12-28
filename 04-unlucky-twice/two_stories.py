"""Bad luck or a failing machine: which story predicts the 1989 table better, over a whole range of settings?   python two_stories.py
Exact chances, no simulation. Each story's chance of producing the table (all six motor types), with the usual size of an ordinary
flaw averaged over the same wide range in both (even on a log scale, .05 to 7 extra bars).
Luck:    flaws land at random; their number comes from the share of bad castings. Nothing left to choose.
Machine: every bad rotor has one ordinary flaw, except a share s, where the machine failed and the damage is about w bars wide.
Both:    luck as above, and on top a share s where the machine failed; the other rotors then need fewer ordinary flaws."""
import json, sys
import numpy as np
import lab

SRC = open(lab.__file__, encoding="utf-8").read().split("if __name__")[0]
for a, b in (("min(9, width(", "min(10, width("), ("MOST, 9))", "MOST, 10))"), ("np.r_[f[:8], f[8:].sum()]", "np.r_[f[:9], f[9:].sum()]")):
    assert SRC.count(a) >= 1; SRC = SRC.replace(a, b)
g = {}; exec(SRC, g)                                                     # lab.py with 9 and "10 or more" kept apart
X = {k: np.array(v[0], float) for k, v in lab.TABLE.items()}
M = np.exp(np.linspace(np.log(.05), np.log(7), 121)); PM = np.full(121, 1.); PM[[0, -1]] = .5; PM /= PM.sum()
SHARE = np.r_[0, np.exp(np.linspace(np.log(.002), np.log(.6), 60))]; W = np.linspace(2, 20, 73)
one = np.array([g["one_flaw"](m) for m in M])                            # (m, 10 classes)


def table9(p, closed):
    """10 classes -> the table's 9. Open: 9 means 9 or more. Closed: nothing wider than 9 is in the table."""
    return p[..., :9] / p[..., :9].sum(-1, keepdims=True) if closed else np.concatenate([p[..., :8], p[..., 8:].sum(-1, keepdims=True)], -1)


def machine(w, kind):
    """Widths when the machine fails, mean w: a Poisson spread around w, or geometric (many narrow, a long tail)."""
    if kind == "poisson": return g["one_flaw_long"](w)
    q = (1 / w) * (1 - 1 / w) ** np.arange(9); return np.r_[q, 1 - q.sum()]


def long(w):
    n = 60; f = lab.poisson(w - 1, n); return np.r_[f[:9], f[9:].sum()]
g["one_flaw_long"] = long
S = {b: g["spans"](b) for b in (20, 28)}


def luck(rate=1.):
    out = {}
    for k, v in lab.TABLE.items():
        L = -np.log(1 - X[k].sum() / v[1]) * rate; s = S[lab.BARS[80][v[2]]]; out[k] = np.array([g["at_random"](m, L, s)[0] for m in M])
    return out


def both():
    """Luck when a share s of the bad rotors is the machine's: ordinary flaws only have to explain the rest. (m, share, 10)"""
    out = {}
    for k, v in lab.TABLE.items():
        s = S[lab.BARS[80][v[2]]]; n = X[k].sum(); L = -np.log(1 - (1 - SHARE) * n / (v[1] - SHARE * n)); out[k] = np.array([[g["at_random"](m, l, s)[0] for l in L] for m in M])
    return out


def score(base, closed, kind=None, X=X):
    """log chance of the table; for a mixture an array (share, w)."""
    lse = lambda l: np.log((np.exp(l - l.max(0)) * PM.reshape(-1, *[1] * (l.ndim - 1))).sum(0)) + l.max(0)
    if kind is None: return sum(lse((X[k] * np.log(np.maximum(table9(base[k], closed), 1e-300))).sum(-1)) for k in X)
    Q = np.array([machine(w, kind) for w in W]); tot = 0
    for k in X:
        p = (1 - SHARE[None, :, None, None]) * (base[k][:, None, None, :] if base[k].ndim == 2 else base[k][:, :, None, :]) + SHARE[None, :, None, None] * Q[None, None]
        tot = tot + lse((X[k] * np.log(np.maximum(table9(p, closed), 1e-300))).sum(-1))
    return tot


if __name__ == "__main__":
    ones = {k: one for k in X}; res = {}
    BOTH = both(); base = {r: luck(r) for r in (.5, .75, 1., 1.25, 1.5)}
    # broad averages over the machine's two settings: (name, share weights, width weights)
    ds = np.gradient(SHARE); flat_s = lambda hi: np.where((SHARE > 0) & (SHARE <= hi), ds, 0); log_s = np.where(SHARE > 0, 1., 0)
    wide = lambda lo, hi: np.where((W >= lo) & (W <= hi), 1., 0)
    priors = [("share 0-50% even, width 2-20", flat_s(.5), wide(2, 20)), ("share 0-20% even, width 2-20", flat_s(.2), wide(2, 20)), ("share 0-10% even, width 5-20", flat_s(.1), wide(5, 20)), ("share .2-60% log-even, width 2-20", log_s, wide(2, 20))]
    for closed in (False, True):
        print("\n==== nine read as", "exactly nine, nothing wider" if closed else "nine or more")
        L = {r: score(b, closed) for r, b in base.items()}; O = score(ones, closed)
        print("one flaw only against luck: luck is e^%.0f times better" % (L[1.] - O)); print("luck by flaw rate, against rate 1:", {r: round(float(v - L[1.]), 1) for r, v in L.items()})
        for kind in ("poisson", "geometric"):
            for name, b in (("machine, one flaw otherwise", ones), ("luck and machine", BOTH)):
                D = score(b, closed, kind) - L[1.]; i = np.unravel_index(D.argmax(), D.shape); res["%s|%s|%s" % (name, kind, closed)] = D.tolist()
                win = D[1:] > 0; cols = np.where(win.any(0))[0]; rows = np.where(win.any(1))[0]
                print("%-28s %-9s best: share %.3f width %.1f, %.1f times luck; beats luck for share %s width %s, %.0f%% of the map" % (name, kind, SHARE[i[0]], W[i[1]], np.exp(D.max()),
                      "%.3f-%.3f" % (SHARE[1:][rows[0]], SHARE[1:][rows[-1]]) if len(rows) else "-", "%.1f-%.1f" % (W[cols[0]], W[cols[-1]]) if len(cols) else "-", 100 * (flat_s(.5)[:, None] * wide(2, 20) * (D > 0)).sum() / (flat_s(.5)[:, None] * wide(2, 20)).sum()))
                for pn, a, c in priors:
                    w2 = a[:, None] * c; w2 = w2 / w2.sum(); m = np.log((np.exp(D - D.max()) * w2).sum()) + D.max()
                    print("      averaged, %-36s %s" % (pn, "machine %.1f times better" % np.exp(m) if m > 0 else "luck %.1f times better" % np.exp(-m)))
    if "check" not in sys.argv: json.dump(dict(share=SHARE.tolist(), width=W.tolist(), log_ratio=res), open("two_stories.json", "w")); sys.exit()   # "python two_stories.py check" goes on: about a minute and a half
    print("\n==== would it notice? 30 pretend tables each, luck with and without machine failures; how many times better the best failing machine does than luck")
    rng = np.random.default_rng(1989); m0 = json.load(open("numbers.json"))["at_random_80"]["m"]
    for sh, w in ((0, 9), (.02, 9), (.05, 9), (.10, 9), (.05, 6)):
        i = abs(SHARE - sh).argmin(); fac = []
        for _ in range(30):
            Y = {}
            for k in X:
                p = table9((1 - SHARE[i]) * BOTH[k][abs(M - m0[k]).argmin(), i] + SHARE[i] * machine(w, "poisson"), False); Y[k] = rng.multinomial(int(X[k].sum()), p / p.sum()).astype(float)
            fac.append(np.exp((score(BOTH, False, "poisson", Y) - score(base[1.], False, None, Y)).max()))
        print("true share %.3f width %d: middle %.3g, above 1.7 in %d of 30, above 20 in %d of 30" % (SHARE[i], w, np.median(fac), sum(q > 1.7 for q in fac), sum(q > 20 for q in fac)), flush=True)
    json.dump(dict(share=SHARE.tolist(), width=W.tolist(), log_ratio=res), open("two_stories.json", "w"))
