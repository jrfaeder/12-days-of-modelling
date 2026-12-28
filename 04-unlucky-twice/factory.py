"""The factory of the post, where nothing breaks: all six motor types, cast with ezgillespz.   python factory.py [factories]

Each factory casts as many rotors as the real one did, with the flaw rates and flaw sizes that lab.py fits to the 1989
table (numbers.json). It prints the average table beside the exact one, and how often a factory gets 23 or fewer of the widest."""
import json, os, sys, time
import numpy as np
from lab import BARS, TABLE
from model import cast, table

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
known = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json")))
start, one, more = time.time(), np.zeros((RUNS, 9), int), np.zeros((RUNS, 9), int)
for t, (name, (seen, castings, poles)) in enumerate(TABLE.items()):
    for first in range(0, RUNS, 50):                            # fifty factories at a time, to save memory
        n = min(50, RUNS - first)
        count, bad = cast(n * castings, BARS[80][poles], known["flaws_per_casting"][name], known["at_random_80"]["m"][name], seed=1989 + 1000 * t + first // 50)
        for f in range(n):
            part = slice(f * castings, (f + 1) * castings)
            a, b = table(count[part], bad[part]); one[first + f] += a; more[first + f] += b

both, exact = one + more, np.array(known["at_random_80"]["expected"])
print("%d factories, %d castings, %.0f s" % (RUNS, RUNS * sum(v[1] for v in TABLE.values()), time.time() - start))
row = lambda name, v, f: print("%-26s" % name + "".join(f % x for x in v))
row("width", list(range(1, 9)) + ["9+"], "%8s")
row("the 1989 table", known["seen"], "%8d")
row("simulated, on average", both.mean(0), "%8.1f")
row("  with two flaws or more", more.mean(0), "%8.1f")
row("exact (lab.py)", exact, "%8.1f")
if RUNS > 1:
    row("off, in standard errors", (both.mean(0) - exact) / (both.std(0, ddof=1) / RUNS ** .5), "%8.1f")
print("widest group: from %d to %d; 23 or fewer in %d of %d factories" % (both[:, 8].min(), both[:, 8].max(), (both[:, 8] <= 23).sum(), RUNS))
