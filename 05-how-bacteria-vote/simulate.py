"""The runs behind the post and its films, with ezgillespz (CPU). Every colony is simulated event by event.
   python simulate.py walls            one dish of 128 cells in eight rooms of 16, one without walls; every cell recorded   -> walls.npz
   python simulate.py check N W T      W lit colonies of N cells for T units of time: how long until they go dark?           -> check_N.json"""
import json, sys, time
import numpy as np
from ezgillespz import colony
from lab import KON, KOFF, A0, A1, D, DARK, LIT, passage, qlen, sense, start


def engine(N):
    m = colony.ColonyModel(["Off", "On"], ["Signal"])
    m.cell_reaction(KON, cell=("Off",), pool="Signal", pool_table=sense(np.arange(qlen(N)), N), pool_table_strict=True, pool_bits=30, delta={"Off": -1, "On": +1})
    m.cell_reaction(KOFF, cell=("On",), delta={"On": -1, "Off": +1})
    m.cell_reaction(A0, pool_delta={"Signal": +1})
    m.cell_reaction(A1, cell=("On",), pool_delta={"Signal": +1})
    m.pool_reaction(D, reactant="Signal", delta={"Signal": -1})
    return colony.ColonyEngine(m, C=N, bits=colony.choose_bits(N * (A0 + A1 + KOFF + KON) + D * qlen(N)))


def begin(N, W, seed):
    """W colonies in the lit state of the averaged equations."""
    on, q = start(N, LIT); x = np.zeros((W, N, 2), np.int64); x[:, :on, 1] = 1; x[:, on:, 0] = 1
    e = engine(N); return e, e.init(W, cells=x, n0=N, pool=[q], seed=seed), x[:, :, 1].copy()


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "walls":                                             # one seed, chosen by the date before the first run
        dt, T = 0.05, 200.0; out = dict(dt=dt)
        for name, N, W in (("rooms", 16, 8), ("open", 128, 1)):
            e, s, x0 = begin(N, W, 1229); X, Q = [x0], [s["Y"][:, 0].copy()]
            for _ in range(int(round(T / dt))):
                e.run(s, dt); X.append(s["X"].reshape(W, N, 2)[:, :, 1].copy()); Q.append(s["Y"][:, 0].copy())
            assert not e.flags(s); out[name] = np.array(X, np.uint8); out[name + "_signal"] = np.array(Q, np.int32)
        np.savez_compressed("walls.npz", **out); on = out["rooms"].sum(2); dark = on <= 1
        first = [float(np.argmax(dark[:, k]) * dt) if dark[:, k].any() else None for k in range(8)]
        print("rooms first dark at", first, "| lit cells at the end", on[-1], "| open dish, fewest lit", int(out["open"].sum(2).min()), "of 128, %.0f s" % (time.time() - t0))
        json.dump(dict(seed=1229, T=T, first_dark=first, rooms_end=on[-1].tolist(), open_min=int(out["open"].sum(2).min()), open_end=int(out["open"][-1].sum())), open("walls.json", "w"))
    else:
        N, W, T = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); dt = 0.05; e, s, _ = begin(N, W, 100 + N); lo = max(1, int(round(DARK * N)))
        dead = np.full(W, np.nan)
        for i in range(int(round(T / dt))):
            e.run(s, dt); m = s["X"].reshape(W, N, 2)[:, :, 1].sum(1); dead[np.isnan(dead) & (m <= lo)] = (i + 1) * dt
            if not np.isnan(dead).any() or time.time() - t0 > 200: T = (i + 1) * dt; break
        assert not e.flags(s); k = int((~np.isnan(dead)).sum()); lit = float(np.nansum(dead) + T * (W - k)); mean, se = lit / k, lit / k / k ** .5; x = passage(N)
        r = dict(N=N, colonies=W, T=T, went_dark=k, simulated=mean, error=se, exact=x, z=(mean - x) / se); json.dump(r, open("check_%d.json" % N, "w")); print(r, "%.0f s" % (time.time() - t0))
