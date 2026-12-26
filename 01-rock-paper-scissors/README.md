# Rock, paper, scissors with three strains of E. coli

A stochastic model of the experiment in B. Kerr, M. A. Riley, M. W. Feldman and B. J. M. Bohannan, "Local dispersal promotes
biodiversity in a real-life game of rock-paper-scissors", Nature 418, 171-174 (2002). One strain makes a toxin (rock), one is
sensitive to it (scissors), one is resistant (paper). They grow for a day, are copied to fresh food, and grow again for a week.

![The same three strains after one simulated week: on a plate copied with its pattern kept, on a scrambled plate, and in a shaken flask](contrast.png)

This is the code behind the blog post [The bacteria that play rock, paper, scissors](https://rpdanko.github.io/blog/rock-paper-scissors/).

## Run it

```
git clone https://github.com/rpdanko/ezgillespz
pip install ./ezgillespz
```

Then, in this folder:

```
python run_plates.py            # the plate copied with its pattern kept
python run_plates.py mixed      # the plate scrambled at every copy
python run_plates.py flask      # the shaken flask
python model.py                 # the simple game on a small grid, no bacteria
```

You need Python 3.10 to 3.13; [ezgillespz](https://github.com/rpdanko/ezgillespz) brings numpy and numba with it. It has its own license (below). Tested with version 0.2.1. Each command prints the simulated numbers of cells beside
the measured ones. One plate is about 1.3 billion simulated events: about two minutes on a busy desktop.
`--reps 3` averages three plates, as in our figures (for the flask: `python run_plates.py flask --reps 3 --seed 411`).

| File | What |
|---|---|
| `model.py` | the simple game: 16 small worlds at a low and a high hopping speed |
| `plates.py` | the bacteria. Its first lines say which numbers were measured, which were chosen and which were fitted |
| `run_plates.py` | runs one treatment and prints it next to the 2002 counts |
| `kerr2002.json` | the 2002 counts (log10 cells, days 0 to 7), each the mean of three replicates: the authors' measurements, our reading of Figure 2 of the paper; a short list means "not detected" afterwards |

## What to keep in mind

The toxin maker's food yield and the toxin's strength were set from the flask's counts, so the agreement these scripts
print is largely a fit. The reach of the toxin was chosen to fit the strain borders in the photographs, and the amount of toxin copied along
with the cells was chosen by us and never measured. The patterned plate ends up with about three times too many sensitive cells on average over the week.
The toxin maker's growth in the flask was shifted within its measured error, the plate is taken as 8.5 cm wide, and the mutation rate was chosen
between two values measured in another strain (F. Calcuttawala and colleagues, Antimicrobial Agents and Chemotherapy 59, 152-158, 2015).
One simulated individual stands for about 900 cells. The model runs on the CPU.

The simple game is adapted from T. Reichenbach, M. Mobilia and E. Frey, Nature 448, 1046-1049 (2007).
The code and text were made with the help of Claude, an AI model by Anthropic.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)). The counts in `kerr2002.json` are measurements by Kerr and
colleagues: please cite their paper if you use them.

This does not cover ezgillespz, which is not included here and which the scripts need to run. Its University of Pittsburgh license allows
non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask the University. Please cite it as:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.
