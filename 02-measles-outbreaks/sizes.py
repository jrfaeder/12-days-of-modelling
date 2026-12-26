"""Three versions of one model against real measles outbreaks.   python sizes.py   (numpy and scipy only, a few seconds)

An outbreak starts with one patient. Each patient infects a random number of others: R on average, spread by k.
Small k means people differ a lot: most infect nobody, a few infect many. The chance of every outbreak size then has an exact formula."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

# people infected, the first patient included: number of outbreaks (Blumberg and Lloyd-Smith 2013, Table 1)
US = {1: 122, 2: 13, 3: 10, 4: 6, 5: 5, 6: 2, 8: 2, 9: 1, 11: 1, 13: 1, 15: 1, 33: 1}       # United States 1997-1999
CANADA = {1: 35, 2: 5, 3: 3, 4: 1, 6: 1, 8: 1, 17: 1, 30: 1, 155: 1}                          # Canada 1998-2001
GROUPS = [(1, 1), (2, 2), (3, 4), (5, 9), (10, None)]
n = np.arange(1, 4001)


def law(R, k):
    """Chance of an outbreak of 1, 2, 3, ... people."""
    return np.exp(gammaln(k * n + n - 1) - gammaln(k * n) - gammaln(n + 1) + (n - 1) * np.log(R / k) - (k * n + n - 1) * np.log1p(R / k))


def fit(k=None):
    """The R (and k, if not given) that make the American table most likely."""
    def cost(p):
        if p[0] >= 0: return 1e9                                    # R below 1: every outbreak ends
        P = law(np.exp(p[0]), k or np.exp(p[1])); return -sum(c * np.log(P[s - 1]) for s, c in US.items())
    p = np.exp(minimize(cost, [-.5] if k else [-.5, -1.], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9)).x)
    return p[0], k or p[1]


def expected(P, total): return [total * (P[a - 1:b].sum() if b else 1 - P[:a - 1].sum()) for a, b in GROUPS]
def seen(T): return [sum(c for s, c in T.items() if s >= a and (b is None or s <= b)) for a, b in GROUPS]
def row(name, v): print("  %-34s" % name + "".join("%8s" % (x if isinstance(x, int) else "%.1f" % x) for x in v))


if __name__ == "__main__":
    head = ["1", "2", "3-4", "5-9", "10+"]
    print("United States, 165 outbreaks, by people infected\n  %-34s" % "" + "".join("%8s" % h for h in head)); row("real outbreaks", seen(US))
    for name, k in (("most people are immune", 1.), ("with the measured timing", 5.), ("people differ", None)):
        R, k = fit(k); P = law(R, k); row("%s (R %.2f)" % (name, R), expected(P, 165))
    print("\nCanada, 49 outbreaks, nothing refitted"); row("real outbreaks", seen(CANADA)); row("people differ", expected(P, 49))
    print("\nLater Canadian outbreaks above 30 people, of 130: 5 seen, %.1f expected" % (130 * (1 - P[:30].sum())))
    print("American outbreaks of 50 or more, 2001 to 2019, of 872: 7 seen, %.1f expected" % (872 * (1 - P[:49].sum())))
