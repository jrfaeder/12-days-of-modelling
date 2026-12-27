"""The shoving colony: two colors, equal in everything, simulated event by event with ezgillespz.rdme.

    python lab.py strip <K> <hop> <push> <foodhop> <worlds> <seed>
    python lab.py round <K> <hop> <push> <foodhop> <worlds> <seed> <um per patch> <R0 mm> <R mm>
    python lab.py many  <worlds> <seed> K,hop,push,foodhop [K,hop,push,foodhop ...]

K is how many births one patch of food feeds. hop: every cell hops at this rate for ever (the simple rule).
push: the mean number of steps a NEWBORN is shoved by the crowd before it settles (0 = it stays where it was born);
settled cells never move. foodhop: how fast food spreads (0 = food stays put). One time unit is 1/growth rate,
so a doubling takes ln 2.

strip grows a straight front through a window that follows it and records how far every color border strays
sideways. That is what `gaps.py` reads. round grows a whole circular colony and records its rings.

Runs are saved as .npz files in `runs/` beside this script. A strip gives up after STRIP_SECONDS seconds
(default 7200) and saves nothing; set the environment variable to change it.

How long: `strip 16 0.05 0 0 4 1` takes about a minute. The run behind the post,
`many 24 11 2700,0,1,0`, takes roughly ten minutes a seed on a busy desktop, and the post pools two seeds.
"""
import sys, time, os
import numpy as np
from ezgillespz import rdme
np.seterr(over="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs")
STRIP_SECONDS = float(os.environ.get("STRIP_SECONDS", 7200))   # a strip that runs longer than this is given up (None, nothing saved)
SETTLE = 20.0                                            # a pushed newborn settles within 1/20 of a division time
FRONT_UM = 70.0   # how far the real front moves in one doubling: 0.013 um/s over a 90 min doubling (Hallatschek and colleagues 2007)
CELL_UM = 1.7     # width of an E. coli cell, for counting how many fit in one patch (Yu and colleagues 2021)


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **data)
    print("wrote " + os.path.join("runs", name + ".npz"), flush=True)


def engine(shape, K, hop, push, foodhop, periodic, allowed=None):
    sp = ["A", "B", "Food"] + (["a", "b"] if push > 0 else [])
    D = {"A": hop, "B": hop, "Food": foodhop}
    if push > 0:
        rules = [(["A", "Food"], ["A", "a"], 1 / K), (["B", "Food"], ["B", "b"], 1 / K), (["a"], ["A"], SETTLE), (["b"], ["B"], SETTLE)]
        D.update(a=push * SETTLE / 4, b=push * SETTLE / 4)       # hops per settling: 4 neighbours x rate / SETTLE = push
    else:
        rules = [(["A", "Food"], ["A", "A"], 1 / K), (["B", "Food"], ["B", "B"], 1 / K)]
    e = rdme.LatticeEngine(rdme.Lattice(shape, periodic=periodic), sp, D, rules, device="cpu",
                          masks=allowed and {q: allowed for q in sp if D.get(q, 0) > 0})
    full = np.zeros((e.lat.V, len(sp)), np.int64); full[:, 0] = K
    full[::2, 0] = K // 2; full[::2, 2] = K - K // 2
    e.choose_scale(full, 0.01, pilot_walkers=1)
    return e


def colors(X):
    """(sites, 2) counts of the two colors, pushed newborns included."""
    c = X[..., :2].astype(np.int64)
    return c + X[..., 3:5] if X.shape[-1] == 5 else c


def strip(K, hop, push, foodhop, W, seed, L=512, REACH=200, H=128, BLOCKS=4):
    """A straight front climbing through a window that follows it (rows left 64 behind the front are finished and stored).
    Starts as BLOCKS stripes of alternating color; returns the sideways shift of every border at every distance."""
    side = lambda v, w: abs(v // L - w // L) <= 1                                       # the strip closes sideways, never up and down
    e = engine((H, L), K, hop, push, foodhop, True, side); S = e.S; q = L // BLOCKS; mid = H // 2
    x = np.zeros((W, H, L, S), np.int64); x[:, 4:, :, 2] = K
    h = K // 2; x[:, :4, :, 2] = K - h                                                  # the starting rows still hold half their food
    x[:, :4, :, 0] = h * (np.arange(L) // q % 2 == 0); x[:, :4, :, 1] = h * (np.arange(L) // q % 2 == 1)
    done = [[] for _ in range(W)]; r, t, dt, ev, t0 = [4.0], [0.0], 3.0, 0, time.time()
    while min(map(len, done)) < REACH + 4:
        x = np.array(e.run(x.reshape(W, -1, S), W, [dt], seed=seed * 100000 + len(t))[0], np.int64).reshape(W, H, L, S); ev += int(e.last_events.sum())
        c = colors(x).sum(-1); assert not c[:, -3:].any(), "the front left the window"
        pos = c.sum((1, 2)) / (K * L); r.append(np.mean([len(done[w]) + pos[w] for w in range(W)])); t.append(t[-1] + dt)
        if len(t) > 40 and r[-1] - r[-20] < 0.2 or time.time() - t0 > STRIP_SECONDS:
            print(("TIME LIMIT" if time.time() - t0 > STRIP_SECONDS else "STALLED") + " strip K %g hop %g push %g food %g | stopped at %.1f patches after %.0f units, %.0f s" % (K, hop, push, foodhop, r[-1], t[-1], time.time() - t0), flush=True); return None
        for w in range(W):
            n = int(pos[w] - mid)
            if n > 0:
                done[w] += list(colors(x[w, :n]).astype(np.int32)); x[w, :-n] = x[w, n:].copy(); x[w, -n:] = 0; x[w, -n:, :, 2] = K
        dt = min(6.0, max(0.5, 20 / max((r[-1] - r[-2]) / dt, 0.05)))
    c = np.array([q_[4:REACH + 4] for q_ in done]); a = np.sign(c[..., 0] - c[..., 1])  # (W, rows, L)
    d = []
    for k in range(BLOCKS):                                                            # border at x = k q: colors swap there
        f = np.roll(a, q // 2 - k * q, axis=2)[:, :, :q]; d.append(f.sum(-1) / 2 * (1 if k % 2 == 0 else -1))
    d = np.concatenate(d); r, t = np.array(r), np.array(t); i = len(t) // 3
    v = np.polyfit(t[i:], r[i:], 1)[0]; um = FRONT_UM / (v * np.log(2)); mm = np.arange(1, REACH + 1) * um / 1000; var = (d ** 2).mean(0) * um ** 2
    ok = (mm >= max(0.25, 3 * um / 1000)) & (mm <= max(5.0, 40 * um / 1000)) & (var > 0)   # a few borders can leave the nearest rows with no spread at all
    p, lc = np.polyfit(np.log(mm[ok]), np.log(var[ok]), 1)
    out = dict(K=K, hop=hop, push=push, foodhop=foodhop, v=v, um=um, power=p, var=var, mm=mm, d=d.astype(np.float32), reach=r, t=t, seed=seed, lc=lc)
    # the power and straying printed here are a rough look at the run from its straight start; gaps.py is the reading the post uses
    print("strip K %g hop %g push %g food %g | speed %.3f patches/unit, patch %.0f um (%.0f cells in a layer), rough power %.2f, rough straying at 1, 2, 5 mm %.1f %.1f %.1f um | borders %d, %.1f-%.1f mm, events %.1e %.0f s"
          % (K, hop, push, foodhop, v, um, (um / CELL_UM) ** 2, p, *[np.exp(lc) * s ** p / (2000 * s) for s in (1, 2, 5)], len(d), mm[ok][0], mm[ok][-1], ev, time.time() - t0), flush=True)
    return out


def round_colony(K, hop, push, foodhop, W, seed, um, R0, R):
    """A 50:50 drop of radius R0 mm grown to R mm on food; read on rings of the finished colony, as the 2017 study read its plates."""
    r0, r1 = R0 * 1000 / um, R * 1000 / um; L = int(2 * r1 * 1.12) + 12; e = engine((L, L), K, hop, push, foodhop, False); S = e.S
    y, x = np.indices((L, L)) - (L - 1) / 2; rad = np.hypot(x, y).ravel(); rng = np.random.default_rng(seed); x0 = np.zeros((W, L * L, S), np.int64)
    core, rim = rad < r0 - 4, (rad >= r0 - 4) & (rad <= r0); x0[:, ~(core | rim), 2] = K                  # the spent inside is left empty
    h = K // 2; n = rng.binomial(h, 0.5, (W, rim.sum())); x0[:, rim, 0] = n; x0[:, rim, 1] = h - n; x0[:, rim, 2] = K - h      # the rim still holds half its food
    X, t0, reach, film = x0, time.time(), 0, []
    while reach < r1 + 2:
        X = e.run(X, W, [10.0 if W > 1 else 2.0], seed=seed * 100000 + len(film))[0]; c = colors(X)
        reach = np.sqrt((c.sum(-1) > 0).sum(1).mean() / np.pi + r0 ** 2 * (1 - 4 / r0) ** 2); g = c[0]
        if time.time() - t0 > 1800 or len(film) > 400: raise SystemExit('round K %g push %g food %g: only %.0f of %.0f patches' % (K, push, foodhop, reach, r1))
        film.append((np.where(g.sum(-1) > 0, np.where(g[:, 0] > g[:, 1], 1, 2), 0)).astype(np.uint8).reshape(L, L))
    c = colors(X).reshape(W, L, L, 2); M = 1440; ang = np.arange(M) * 2 * np.pi / M; rows = []
    for w in range(W):
        for rr in np.linspace(r0 + (r1 - r0) * 0.25, r1, 4):
            i, j = [np.rint((L - 1) / 2 + rr * f(ang)).astype(int) for f in (np.sin, np.cos)]
            z = np.sign(c[w, i, j, 0] - c[w, i, j, 1]); k = np.flatnonzero(z); z = z[k[np.maximum(np.searchsorted(k, np.arange(M), "right") - 1, 0)]].astype(float)
            f = np.fft.rfft(z); het = (1 - np.fft.irfft(f * f.conj(), M) / M) / 2
            rows.append((rr * um / 1000, (z != np.roll(z, 1)).sum(), het))
    print("round K %g hop %g push %g food %g R0 %.2f R %.2f um %.1f | borders on 4 rings %s | reach %.0f/%.0f patches, %.0f s"
          % (K, hop, push, foodhop, R0, R, um, np.reshape([q[1] for q in rows], (W, 4)).mean(0).round(1), reach, r1, time.time() - t0), flush=True)
    return dict(ring=np.array([q[0] for q in rows]).reshape(W, 4), borders=np.array([q[1] for q in rows]).reshape(W, 4), het=np.array([q[2] for q in rows]).reshape(W, 4, M),
                film=np.array(film), final=np.sign(c[..., 0] - c[..., 1]).astype(np.int8), um=um, R0=R0, R=R, K=K, push=push, foodhop=foodhop, hop=hop)


if __name__ == "__main__":
    if sys.argv[1] == "many":                                # several strips in one go: many <worlds> <seed> K,hop,push,food ...
        W, seed = int(sys.argv[2]), int(sys.argv[3])
        for q in sys.argv[4:]:
            k, *z = q.split(",")
            if len(z) == 6:                                                                # ..., um per patch, R0, R: a round colony
                save("round_%s_s%d" % (q.replace(",", "_"), seed), round_colony(int(k), *map(float, z[:3]), W, seed, *map(float, z[3:]))); continue
            o = strip(int(k), *map(float, z), W, seed)
            if o: save("strip_%s_s%d" % (q.replace(",", "_"), seed), o)
        sys.exit()
    a = sys.argv; K = int(a[2]); hop, push, foodhop = map(float, a[3:6]); W, seed = int(a[6]), int(a[7])
    tag = "%g_%g_%g_%g" % (K, hop, push, foodhop)
    if a[1] == "strip":
        o = strip(K, hop, push, foodhop, W, seed)
        if o: save("strip_%s_s%d" % (tag, seed), o)
    else:
        save("round_%s_%s_s%d" % (tag, "_".join(a[8:11]), seed), round_colony(K, hop, push, foodhop, W, seed, *map(float, a[8:11])))
