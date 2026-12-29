"""The exact numbers behind the post: how long a lit colony stays lit.   python lab.py   -> numbers.json   (numpy, scipy)
The model. N cells share one pool of signal. A dark cell lights up at a rate that rises with the signal, a lit cell goes dark after 1 unit
of time on average, a dark cell makes 1 signal molecule per unit of time and a lit one 10, and each molecule lasts 1 unit on average.
The colony is then a chain on (cells lit, signal molecules), small enough to solve. "Went dark" means that no more cells are lit than in the
dark state of the averaged equations; the time is the mean first passage from the averaged lit state."""
import json, math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import brentq

KON, KOFF, A0, A1, D, KAPPA, HILL, BASAL = 4.0, 1.0, 1.0, 9.0, 1.0, 7.0, 4, 1 / 64


def sense(q, N):
    x = (np.asarray(q, float) / (KAPPA * N)) ** HILL
    return BASAL + (1 - BASAL) * x / (1 + x)


def qlen(N):
    m = N * (A0 + A1) / D
    return int(m + 12 * math.sqrt(m) + 41)


def averaged():
    """Shares of cells lit at which the averaged equations stand still: dark, tipping point, lit."""
    def f(q):
        a = KON * float(sense(q, 1)); return A0 + A1 * a / (a + KOFF) - D * q
    qs = np.linspace(A0, A0 + A1, 2001); v = [f(q) for q in qs]
    return [(brentq(f, qs[i], qs[i + 1]) - A0) / A1 for i in range(2000) if v[i] * v[i + 1] < 0]


DARK, TIP, LIT = averaged()


def generator(N, listen=True):
    L = qlen(N); M, Q = [a.ravel() for a in np.meshgrid(np.arange(N + 1), np.arange(L), indexing="ij")]
    i = M * L + Q; R, C, V = [], [], []
    for ok, j, r in ((M < N, i + L, KON * sense(Q, N) * (N - M)), (M > 0, i - L, KOFF * M), (Q < L - 1, i + 1, A0 * N + A1 * M), (Q > 0, i - 1, D * Q)):
        R.append(i[ok]); C.append(j[ok]); V.append(r[ok].astype(float))
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(i),) * 2)
    return A - sp.diags(np.asarray(A.sum(axis=1)).ravel()), M, L


def start(N, share):
    return int(round(share * N)), int(round((A0 + A1 * share) / D * N))


def passage(N, back=False):
    """Mean time from the lit state until the colony has gone dark; back=True: from the dark state until it is lit."""   # toolhint: ok cmelin one sparse solve, published with the post, so it must run without our private tools
    G, M, L = generator(N); lo, hi = max(1, int(round(DARK * N))), int(round(LIT * N))
    keep = np.flatnonzero(M < hi if back else M > lo); m, q = start(N, DARK if back else LIT)
    if back: m = min(m, hi - 1)
    t = sla.spsolve(G[keep][:, keep].tocsc(), -np.ones(len(keep)))
    return float(t[np.searchsorted(keep, m * L + q)])


def share_lit(N, times):
    """Chance that a colony that starts lit has at least the tipping point's share of its cells lit at each time."""
    G, M, L = generator(N); p = np.zeros(len(M)); m, q = start(N, LIT); p[m * L + q] = 1; out, t0 = [], 0.0
    for t in times:
        p = sla.expm_multiply(G.T * (t - t0), p); t0 = t; out.append(dict(t=t, exact=float(p[M >= math.ceil(TIP * N)].sum())))
    return out


if __name__ == "__main__":
    ns = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128]; out = dict(dark=DARK, tip=TIP, lit=LIT, N=ns, stays_lit=[passage(n) for n in ns], stays_dark=[passage(n, True) for n in ns if n <= 64])
    out["ratio_per_16"] = [out["stays_lit"][i + 1] / out["stays_lit"][i] for i in range(7, 11)]
    out["share_of_16_lit"] = share_lit(16, [30, 60])
    json.dump(out, open("numbers.json", "w"), indent=1); print(json.dumps(out, indent=1))
