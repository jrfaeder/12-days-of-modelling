# How a bacterium finds its middle

A protein called MinD rushes from one end of a bacterium to the other and back. Over time, the middle is where there is the least of it, and
that is where the cell can build its cutting machinery. This is the code behind the blog post
[How a bacterium finds its middle](https://rpdanko.github.io/blog/finding-the-middle/).

![How long MinD stays on one side of the cell, in simulated and real cells of different lengths. Our average climbs only a little in short cells, the real one steeply.](stays_wide.png)

| File | What it does | Needs |
|---|---|---|
| `model.py` | builds the first cell, prints the swing as text and where MinD spent its time | [ezgillespz](../README.md#run-them) |
| `simulate.py` | the runs of the first model: `python simulate.py cell.npz 1 300`, or a cell of 10 micrometers with `--straight 8.9` | [ezgillespz](../README.md#run-them) |
| `lab.py` | the second model, read out the way the 2010 paper read its cells: `python lab.py short.npz second --L 2.1` | [ezgillespz](../README.md#run-them) |
| `live/demo.html` | the cell you can stretch in your browser, with `cell.js` and `cell.css` | a browser, nothing else |
| `live/test_cell.js` | checks the live cell against the recorded runs, with planted mistakes it must catch | Node.js |

```
python model.py
```

`model.py` takes a minute or two, and several minutes for a long cell. Tested on the CPU.

## Change one thing

In `model.py`, `LENGTH` is the length of the cell. Guess before you run it: how many quiet places does a longer cell have?

```python
LENGTH = 4.6         # length of the cell in micrometers: try 9.0
```

## The open question

In real cells of about 2 micrometers, MinD stays on one side for more than two minutes on average, and in our second model for less than one.
If you know what is missing, I'd love to hear from you: r.danko@pitt.edu.

## What to keep in mind

- The first model and its rates are from Fange and Elf (2006). In the second model, only how fast the proteins drift through the cell's fluid was measured. The other rates were chosen to match real cells of 2.1 and 3.5 micrometers.
- The size of the spread in short cells depends on the size of the cubes the cell is divided into, so don't trust it.
- The live cell is cut into slices instead of cubes. Its swing and its quiet places agree with the recorded runs, but its curve is too sharp near the ends.
- The simulated cells don't divide.

## Sources

- D. Fange and J. Elf. Noise-induced Min phenotypes in E. coli. PLoS Computational Biology 2, e80 (2006).
- E. Fischer-Friedrich, G. Meacci, J. Lutkenhaus, H. Chaté and K. Kruse. Intra- and intercellular fluctuations in Min-protein dynamics decrease with cell length. Proceedings of the National Academy of Sciences 107, 6134-6139 (2010). The measured averages in the picture were read from a figure in this paper.

The blog post lists the others.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which `model.py`, `simulate.py` and `lab.py` need to run. Its University of
Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask
the University. To cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
