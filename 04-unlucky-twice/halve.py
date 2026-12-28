"""Fewer flaws in the same number of castings: what happens to the widest group. Exact.     python lab.py first, then python halve.py"""
import json
import numpy as np
import lab

m = json.load(open("numbers.json"))["at_random_80"]["m"]; S = {b: lab.spans(b) for b in (20, 28)}
for f in (1, .5, .25):
    widest = two = bad = 0
    for k, (x, castings, poles) in lab.TABLE.items():
        L = -np.log(1 - sum(x) / castings) * f; n = castings * (1 - np.exp(-L)); a, b = lab.at_random(m[k], L, S[lab.BARS[80][poles]])
        widest += n * a[8]; two += n * b[8]; bad += n
    print("flaws x %.2f: %.0f bad rotors, %.1f in the widest group, %.1f of them with two flaws or more" % (f, bad, widest, two))
