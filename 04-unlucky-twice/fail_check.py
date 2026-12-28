"""Would the fit notice? Pretend factories cast with ezgillespz, with a known share of machine failures.   python fail_check.py <share> <width> <factories>"""
import json, sys
import numpy as np
import ezgillespz as gg
import lab, two_stories as t, fail_rate as f
from model import cast, table

share, w, runs = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); known = json.load(open("numbers.json"))["at_random_80"]["m"]; rng_seed = 7000 + int(1000 * share) * 100 + int(w)


def failures(n, rate, seed):
    """The width of the damage where the machine failed during the casting (0: it did not)."""
    size = lab.poisson(w - 1, 25); net = "begin parameters\nend parameters\nbegin species\n%s\nend species\nbegin reactions\n%s\nend reactions\n" % ("\n".join("%d Fail_%d() 0" % (i + 1, i + 1) for i in range(25)), "\n".join("%d 0 %d %.17g" % (i + 1, i + 1, rate * size[i]) for i in range(25)))
    r = gg.simulate(gg.NetModel(net, "failures"), n=n, times=[1.0], seed=seed, kind="reaction-centred"); out = np.zeros(n, int)
    for i in range(25): out[r["Fail_%d()" % (i + 1)][-1] > 0] = i + 1
    return out


X = [{} for _ in range(runs)]; true = np.zeros(runs)
for a, (k, v) in enumerate(lab.TABLE.items()):
    n = t.X[k].sum(); c = v[1]; L = -np.log(1 - (1 - share) * n / (c - share * n)); count, bad = cast(runs * c, lab.BARS[80][v[2]], L, known[k], rng_seed + a)
    fail = failures(runs * c, -np.log(1 - share * n / c), rng_seed + 50 + a) if share else np.zeros(runs * c, int)
    for i in range(runs):
        p = slice(i * c, (i + 1) * c); q = fail[p]; one, more = table(np.where(q > 0, 0, count[p]), bad[p]); X[i][k] = (one + more + np.bincount(np.minimum(q[q > 0], 9), minlength=10)[1:]).astype(float); true[i] += (q > 0).sum()
rows = []
for i in range(runs):
    t.X = X[i]; T = f.Table(X[i], t.both(), False); D = f.grid(T); g, h = f.summary(D), f.summary(D, (7., 20.)); s = f.particles(T, 2000, widths=(7., 20.), seed=i)[0][:, 0]
    rows.append([g["zero"], h["zero"], g["gain"] > 2, g["gain"] > np.log(1041), h["middle"], h["limit"], np.quantile(s, .95), h["limit"] >= true[i] / sum(x.sum() for x in X[i].values())])
R = np.array(rows, float)
print("true share %.0f%%, %g bars, %d factories (%.0f failures each): zero more likely than not in %d (7+ bars: %d); AIC keeps zero in %d, BIC in %d; share, 7+ bars: middle %.1f%%, limit %.1f%% (particles %.1f%%), limit holds in %d" % (100 * share, w, runs, true.mean(), (R[:, 0] > .5).sum(), (R[:, 1] > .5).sum(), (R[:, 2] == 0).sum(), (R[:, 3] == 0).sum(), 100 * np.median(R[:, 4]), 100 * np.median(R[:, 5]), 100 * np.median(R[:, 6]), R[:, 7].sum()), flush=True)
