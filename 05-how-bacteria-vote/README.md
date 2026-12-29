# How bacteria take a vote

A cell stays lit for 1 unit of time on average, but a colony that shares one signal can stay lit thousands of times longer. How
long, and what happens if you put up walls? This is the code behind the blog post
[How bacteria take a vote](https://rpdanko.github.io/blog/how-bacteria-vote/).

![How long a lit colony stays lit, on average: about 45 units of time with 16 cells, 120 with 32, 660 with 64 and 21,000 with 128](memory_wide.png)

| File | What it does | Needs |
|---|---|---|
| `model.py` | puts walls into 200 dishes of 128 cells and counts the rooms that are still lit | [ezgillespz](../README.md#run-them) |
| `lab.py` | the exact times, from solving the chain of all possible numbers of lit cells and signal molecules; writes `numbers.json` | Python, numpy, scipy |
| `simulate.py` | the run with and without walls from the post (`python simulate.py walls`), and simulated colonies against the exact times (`python simulate.py check 16 2000 700`) | [ezgillespz](../README.md#run-them), scipy |
| `live/demo.html` | the two dishes that run in your browser, with `dish.js` and `dish.css` | a browser, nothing else |
| `live/test_dish.js` | checks the live dishes against `numbers.json`, with a planted mistake it must catch | Node.js |

```
python model.py
python lab.py
```

`model.py` takes about 20 seconds. Tested on the CPU.

## Change one thing

In `model.py`, `ROOM` is the number of cells that share a signal. Guess before you run it: how many walls can you take down before
nearly every room stays lit?

```python
ROOM = 16            # cells in a room: try 32, 64, then 128
```

## The open question

We haven't found an experiment that shows how long a small lit crowd of bacteria stays lit. If you know of one, I'd love to hear
from you: r.danko@pitt.edu.

## What to keep in mind

- The rates are chosen to show the idea, not measured. The times depend a lot on them: if a lit cell made 11 signal molecules instead of 10, 16 cells would stay lit for about 390 units of time instead of 45.
- "Went dark" means that no more cells are lit than in the dark state of the averaged equations: 1 of 16, 2 of 32, 4 of 64 or 9 of 128. A dark colony can light up again by chance.
- The cells have no positions in the model. Their places in the dish are only for show.
- The uneven cells in the post, which are fitted to measurements, are a separate model that is not in this folder.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which `model.py` and `simulate.py` need to run. Its University of
Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask
the University. To cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
