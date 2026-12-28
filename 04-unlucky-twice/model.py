"""Unlucky twice: cast rotors with flaws at random places, and measure the damage the way the factory did.

pip install ezgillespz (from a clone), then: python model.py

Casting one rotor takes one unit of time. While it lasts, flaws strike at random, FLAWS of them on average. Every kind of
flaw, a place on the ring and a size, is one reaction, and ezgillespz plays each casting out flaw by flaw."""
from math import exp, factorial
import numpy as np
import ezgillespz as gg

np.seterr(over="ignore")            # the random number generator wraps around on purpose
BARS = 20            # bars in a rotor: try 15, then 40
FLAWS = 0.13         # flaws per casting, on average: try 0.02, then 0.5
EXTRA = 1.5          # a flaw covers 1 bar, plus this many more on average
CASTINGS = 100_000
SIZES = 12           # the widest single flaw we follow; anything wider is counted as this size


def cast(castings, bars, flaws, extra, seed):
    """Cast rotors. Returns how many flaws each one got, and its ring: True for a bad bar, False for a good one."""
    size = np.array([exp(-extra) * extra ** k / factorial(k) for k in range(SIZES)])       # chance of 0, 1, 2 ... extra bars
    size[-1] += 1 - size.sum()
    kinds = [(place, more) for place in range(bars) for more in range(SIZES)]
    net = "begin parameters\nend parameters\nbegin species\n%s\nend species\nbegin reactions\n%s\nend reactions\n" % (
        "\n".join("%d Flaw_%d_%d() 0" % (i + 1, place, more + 1) for i, (place, more) in enumerate(kinds)),
        "\n".join("%d 0 %d %.17g" % (i + 1, i + 1, flaws / bars * size[more]) for i, (place, more) in enumerate(kinds)))
    runs = gg.simulate(gg.NetModel(net, "casting"), n=castings, times=[1.0], seed=seed, kind="reaction-centred")     # this engine starts fastest here
    count, bad = np.zeros(castings, int), np.zeros((castings, bars), bool)
    for place, more in kinds:
        hit = runs["Flaw_%d_%d()" % (place, more + 1)][-1]
        count += hit
        bad[np.ix_(hit > 0, (place + np.arange(more + 1)) % bars)] = True
    return count, bad


def width(ring):
    """The shortest stretch that holds every bad bar. Good bars in between are counted too."""
    at = np.flatnonzero(ring)
    gaps = np.diff(np.append(at, at[0] + len(ring))) - 1       # runs of good bars between neighboring bad ones
    return len(ring) - gaps.max()


def table(count, bad):
    """Bad rotors by width, 1 to 8 and "9 or more": those with one flaw, and those with two or more."""
    one, more = np.zeros(9, int), np.zeros(9, int)
    for i in np.flatnonzero(count):
        (one if count[i] == 1 else more)[min(9, width(bad[i])) - 1] += 1
    return one, more


if __name__ == "__main__":
    one, more = table(*cast(CASTINGS, BARS, FLAWS, EXTRA, seed=1989))
    total = one.sum() + more.sum()
    print("%d castings, %d bad: 1 in %.1f" % (CASTINGS, total, CASTINGS / total))
    print("width   one flaw   two or more")
    for w in range(9):
        print("%4d%s %9d %12d" % (w + 1, "+" if w == 8 else " ", one[w], more[w]))
    if one[8] + more[8]:
        print("of the widest rotors, %.0f in 100 had two flaws or more" % (100 * more[8] / (one[8] + more[8])))
