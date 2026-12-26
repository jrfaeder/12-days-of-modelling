"""Three E. coli strains play rock, paper, scissors for a week, next to the counts of Kerr et al. (2002).

    python run_plates.py                      the plate copied with its pattern kept
    python run_plates.py mixed                the plate scrambled at every copy
    python run_plates.py flask                the shaken flask
    python run_plates.py static --reps 3 --seed 441

Needs ezgillespz, numpy and numba. The model, and which numbers were measured or chosen, is described in plates.py."""
import argparse
import json
import os
import time
import numpy as np
import plates as P

a = argparse.ArgumentParser()
a.add_argument("what", nargs="?", default="static", choices=["static", "mixed", "flask"])
a.add_argument("--reps", type=int, default=1)
a.add_argument("--seed", type=int, default=441)
a.add_argument("--days", type=int, default=7)
a = a.parse_args()

t0, events = time.perf_counter(), None
if a.what == "flask":
    counts, _ = P.run_flask(a.reps, a.days, a.seed)
else:
    counts, _, events = P.run_plates(P.plate_engine(), "press" if a.what == "mixed" else False, a.reps, a.days, a.seed)
seconds = time.perf_counter() - t0

lab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kerr2002.json")))[a.what]
cells = counts.astype(float).mean(axis=0) * P.UNIT                 # mean over the replicates, in cells
show = lambda x: "    -" if x <= 0 else "%5.2f" % np.log10(x)
print("log10 cells at the end of each day (- : none; lab: Kerr et al. 2002, Figure 2, - : not detected)")
print("day   toxin maker     sensitive       resistant\n      model   lab     model   lab     model   lab")
for d in range(a.days + 1):
    print("%3d   " % d + "   ".join("%s %s" % (show(cells[d, j]), "%5.2f" % lab[s][d] if d < len(lab[s]) else "    -")
                                  for j, s in enumerate("CSR")))
print("%d replicate(s), %.0f s" % (a.reps, seconds) + ("" if events is None else ", %.2g events" % events))
