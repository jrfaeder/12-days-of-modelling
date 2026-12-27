# The color of luck

Mix seven colors of bacteria, equal in every way, put a drop on a plate of food and wait. One color usually ends up with
much more of the edge than the rest. Why should any of them? This is the code behind the blog post [The color of luck](https://rpdanko.github.io/blog/color-of-luck/).

![The same drop, grown eight times. These are the first eight runs; we didn't pick them.](worlds_wide.png)

| File | What it does | Needs |
|---|---|---|
| `model.py` | the toy: one drop of seven colors, grown 12 times | [ezgillespz](../README.md#run-them), matplotlib for the picture |
| `lab.py` | the colony behind the post's numbers: two colors, newborns shoved aside by the crowd | [ezgillespz](../README.md#run-them) |
| `gaps.py` | reads the recorded borders the way Korolev and colleagues read their plates | numpy |
| `live/demo.html` | the colony that grows in your browser, with `colony.js` and `colony.css` | a browser, nothing else |

```
python model.py                                  # 12 drops, a few seconds
python lab.py strip 16 0.05 0 0 4 1              # a quick colony: 16 borders, under a minute
python lab.py many 24 11 2700,0,1,0              # the run behind the post: long, see below
python lab.py many 24 12 2700,0,1,0              # a second seed of it
python gaps.py                                   # every run in runs/: how far borders stray, and the power
python gaps.py rival 32                          # no colony: borders that are plain random walks
```

`lab.py` saves each run as an `.npz` file in `runs/`, which it creates beside the script. No runs are included here, so
`gaps.py` prints nothing until you have made one. `model.py` prints its result and, if you have matplotlib, saves
`colony.png` in the folder you run it from.

Which are quick: `model.py` took 8 seconds here, the short `strip` 17 seconds, and both `gaps.py` commands a few seconds.
Which are long: the two runs behind the post took about eight minutes each on a busy desktop. They grow 24 colonies at
once and give 96 borders a seed, 192 over the two. Four colonies instead of 24 (`lab.py many 4 11 2700,0,1,0`) takes
about three minutes and gives 16 borders, enough to see the model work but not enough to compare with a measurement.
Everything runs on the CPU, and none of it needs a GPU.

For the live colony, open `live/demo.html` in a browser. Some browsers will not let a local page load the script beside
it; then serve the folder instead, with `python -m http.server` inside `live/`, and open the address it prints.

## Change one thing

In `model.py`, `RADIUS` is how wide the starting drop is. Guess before you run it: does a smaller drop end up with more
colors at the edge, or fewer?

```python
RADIUS = 12          # size of the drop we start from: try 3, then 20
```

## The open question

![How far borders stray: measured in E. coli, and in each version of the model](borders_wide.png)

Our cells only stray as far as real ones once a patch holds as many cells as its width says it should. A patch 88
micrometers across is a layer of about 2,700 E. coli; put 2,700 in it and borders stray 39 micrometers, give or take 4,
against the 32 (give or take 2) that Korolev and colleagues measured. Put in 512 and the borders run far too straight,
at 19. Nobody has told us how far the crowd shoves a newborn, so we guessed, and shoving twice as far matches just as
well. The model also fails for other microbes: Pseudomonas aeruginosa has far straighter borders than any we could grow,
and yeast keeps many more slices than E. coli, which the 2007 paper ties to its much straighter borders. Nothing in our
model says where that straightness would come from. If you can see what we're missing, I'd love to hear from you:
r.danko@pitt.edu.

## What to keep in mind

- How far a newborn is shoved was never measured. We guessed one patch. Half as far gives 47 micrometers, twice as far
  33, so our borders cannot tell us how hard the crowd pushes.
- Borders are followed from one millimeter of growth onward, a choice we made after seeing some runs. From a perfectly
  straight start the same runs give 19 micrometers and a steeper power.
- The width of a patch is set so the simulated front moves 70 micrometers in one doubling, which is the 2007 paper's own
  front speed. That makes a patch 246 micrometers wide when it feeds 16 births and 88 when it feeds 2,700. Only the
  2,700 version has as many cells in a patch as the patch holds; every other version has fewer.
- The version with 2,000 cells to a patch rests on 32 borders, and strays 27 micrometers, give or take 5. The measured
  32 lies between it and the 2,700 version.
- A 2017 study reported 100 micrometers for E. coli, reading color patterns rather than borders. `gaps.py rival 32`
  shows that a plain random walk straying 32, read our version of that way, comes out at 96, so much of the difference
  may be in the reading.
- The live colony in `live/` is a simpler model than the one in the post, the Eden model: cells divide into the empty
  space beside them and never move. It has no food, no hopping and no shoving, and it is not fitted to anything.
- `model.py` and the live colony are illustrations. Only `lab.py` is compared with a measurement.

## Sources

- O. Hallatschek, P. Hersen, S. Ramanathan and D. R. Nelson, Proceedings of the National Academy of Sciences 104,
  19926-19930 (2007): the experiment with two colors of E. coli, the front speed, and yeast.
- K. S. Korolev, J. B. Xavier, D. R. Nelson and K. R. Foster, American Naturalist 178, 538-552 (2011): 390 borders in
  E. coli colonies, straying 32 +- 2 micrometers with a power of 1.31 +- 0.1, and Pseudomonas aeruginosa.
- B. T. Weinstein, M. O. Lavrentovich, W. Möbius, A. W. Murray and D. R. Nelson, PLoS Computational Biology 13,
  e1005866 (2017): the reading from color patterns.
- Q. Yu, M. Gralka, M.-C. Duvernoy, M. Sousa, A. Harpak and O. Hallatschek, ISME Journal 15, 2643-2654 (2021): the size
  of a cell, which sets how many fit in a patch.

The measurements belong to the people who made them; please cite their papers if you use the numbers.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which `model.py` and `lab.py` need to run. Its University
of Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for
anything else, ask the University. Please cite it as:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
