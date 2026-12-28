"""If 9 means exactly 9 and wider rotors are not in the table: fit conditional on width<=9, 80 mm bars."""
import sys; sys.path.insert(0, "."); import numpy as np, lab
src = open("lab.py", encoding="utf-8").read().split('if __name__')[0]
for a, b in (("min(9, width(", "min(10, width("), ("MOST, 9))", "MOST, 10))"), ("np.r_[f[:8], f[8:].sum()]", "np.r_[f[:9], f[9:].sum()]")):
    assert a in src; src = src.replace(a, b)
g = {}; exec(src, g); X = {k: np.array(v[0], float) for k, v in g["TABLE"].items()}; S = {b: g["spans"](b) for b in (20, 28)}; bars = g["BARS"][80]
la = lb = 0; ta = tb = 0; plus9 = plus10 = 0
import json; N = json.load(open("numbers.json"))["at_random_80"]["m"]
for k, v in g["TABLE"].items():
    x = X[k]; L = -np.log(1 - x.sum() / v[1]); s = S[bars[v[2]]]; full = g["at_random"](N[k], L, s)[0] * x.sum(); plus9 += full[8]; plus10 += full[9]
    c = lambda p: p[:9] / p[:9].sum()
    m, l = g["fit"](x, lambda m: c(g["at_random"](m, L, s)[0])); la += l; ta = ta + x.sum() * c(g["at_random"](m, L, s)[0])
    m, l = g["fit"](x, lambda m: c(g["one_flaw"](m))); lb += l; tb = tb + x.sum() * c(g["one_flaw"](m))
print("9+ reading: exactly 9: %.1f, 10 or more: %.1f" % (plus9, plus10))
print("closed at 9, at random: AIC %.1f" % (2*la+12), ta.round(1)); print("closed at 9, one flaw: AIC %.1f" % (2*lb+12), tb.round(1))
