"""Rock, paper, scissors in space: does everyone survive?   clone github.com/rpdanko/ezgillespz, `pip install .` inside it, then: python model.py"""
import numpy as np
from ezgillespz import rdme

np.seterr(over="ignore")            # the random number generator wraps around on purpose
L, PLACES, WORLDS = 32, 8, 16       # a 32 x 32 world, 8 places per site, 16 independent worlds
SPEEDS = [0.05, 0.8]                # hops per generation to each neighboring site: try your own

species = ["Rock", "Scissors", "Paper", "Empty"]
k = 1 / PLACES
rules = []
for winner, loser in [("Rock", "Scissors"), ("Scissors", "Paper"), ("Paper", "Rock")]:
    rules.append(([winner, loser], [winner, "Empty"], k))          # the loser dies and leaves an empty place
    rules.append(([winner, "Empty"], [winner, winner], k))         # anyone can breed into an empty place

world = rdme.Lattice((L, L), periodic=True)
start = np.random.default_rng(1).multinomial(PLACES, [.2, .2, .2, .4], size=(WORLDS, world.V))

for speed in SPEEDS:
    sim = rdme.LatticeEngine(world, species, {s: speed for s in species}, rules, device="cpu")
    sim.choose_scale(start, 1.0, pilot_walkers=2)
    end = sim.run(start, WORLDS, [L * L], seed=7)[0]               # (worlds, sites, species) after 1024 generations
    alive = (end.sum(axis=1)[:, :3] > 0).sum(axis=1)               # how many of the three are left in each world
    print("speed %-5g all three survive in %2d of %d worlds; a single species is left in %2d"
          % (speed, (alive == 3).sum(), WORLDS, (alive == 1).sum()))
