"""Could nine be close to the most a small rotor can show? Every width kept apart (1 to the whole ring), 16 to 28 bars.   python max9.py
Three ways the last column could work: 9 = nine or more; 9 = exactly nine and wider ones left out; and, for the rule 'no width past half
the ring', every wider patch written down as 9 (the same counts as nine or more)."""
import sys; sys.path.insert(0, "."); import numpy as np, lab
N = 24; src = open("lab.py", encoding="utf-8").read().split("if __name__")[0]
for a, b in (("min(9, width(", "min(%d, width(" % N), ("MOST, 9))", "MOST, %d))" % N), ("np.r_[f[:8], f[8:].sum()]", "np.r_[f, np.zeros(%d - MOST)]" % N)):
    assert a in src; src = src.replace(a, b)
g = {}; exec(src, g)
X = {k: np.array(v[0], float) for k, v in lab.TABLE.items()}
OPEN = lambda p: np.r_[p[:8], p[8:].sum()]; CLOSED = lambda p: p[:9] / p[:9].sum()
print("two one-bar flaws reach at most: " + ", ".join("%d bars: %d" % (b, max(lab.width([0, s], b) for s in range(1, b))) for b in (16, 17, 18, 20, 28)))
def one_line(tag, bars_of, S):
    for how, f in (("nine or more", OPEN), ("exactly nine", CLOSED)):
        ll = 0; tab = np.zeros(9); w = np.zeros(N)
        for k, v in lab.TABLE.items():
            L = -np.log(1 - X[k].sum() / v[1]); law = lambda m: g["at_random"](m, L, S[bars_of(v[2])])[0]
            m, l = g["fit"](X[k], lambda m: f(law(m))); ll += l; tab += X[k].sum() * f(law(m)); w += X[k].sum() * law(m)
        print("%-8s %s: AIC %.1f; table %s; widths 7..16+ %s" % (tag, how, 2 * ll + 12, tab.round(1), np.r_[w[6:15], w[15:].sum()].round(1)), flush=True)
if __name__ == "__main__":
    which = [int(q) for q in sys.argv[1:]]
    S = {b: g["spans"](b) for b in which}
    for b in which: one_line("all %d" % b, lambda p: b, S)
    if 20 in S and 28 in S: one_line("4A80", lambda p: lab.BARS[80][p], S)
