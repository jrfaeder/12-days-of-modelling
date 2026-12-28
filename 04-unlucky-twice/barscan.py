"""How much hangs on the number of bars? Every motor type given the same number of bars, 15 to 30.     python barscan.py"""
import json, numpy as np
from math import log
from lab import TABLE, spans, at_random, fit
rows = {}
for bars in range(15, 31):
    S = spans(bars); tot = 0; loss = 0
    for x, cast, _ in TABLE.values():
        x = np.array(x, float); L = -log(1 - x.sum() / cast); m, l = fit(x, lambda m: at_random(m, L, S)[0]); tot = tot + x.sum() * at_random(m, L, S)[0]; loss += l
    rows[bars] = dict(widest=float(tot[8]), aic=2 * loss + 12); print("%d bars: %.1f rotors in the widest group, AIC %.1f" % (bars, tot[8], rows[bars]["aic"]), flush=True)
json.dump(rows, open("barscan.json", "w"), indent=1)
