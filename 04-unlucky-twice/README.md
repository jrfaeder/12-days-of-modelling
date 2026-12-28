# Unlucky twice

A table from 1989 lists 1,041 badly cast motor rotors, sorted by how many bars the damage stretches across. On 23 of them it
stretches across nine. Do you stop the casting machine, or could ordinary bad luck make that many? This is the code behind the
blog post [Unlucky twice](https://rpdanko.github.io/blog/unlucky-twice/).

![Three rotors: one small flaw, one huge flaw, and two small flaws that measure the same as the huge one](patch_wide.png)

| File | What it does | Needs |
|---|---|---|
| `model.py` | the toy: casts 100,000 rotors with flaws at random places and measures the damage | [ezgillespz](../README.md#run-them) |
| `factory.py` | the factory of the post, all six motor types, against the exact numbers (`python factory.py 100` runs it 100 times) | [ezgillespz](../README.md#run-them) |
| `lab.py` | the table, and the exact chances behind the post's numbers; writes `numbers.json` | Python, numpy |
| `barscan.py` | the same for any number of bars from 15 to 30 | Python, numpy |
| `halve.py` | what happens to the widest group with half as many flaws | Python, numpy |
| `max9.py` | how wide two small flaws can measure, and every width kept apart (`python max9.py 18`) | Python, numpy |
| `bars_machine.py` | the failing machine again, with the same number of bars on every rotor (`python bars_machine.py 18`) | Python, numpy |
| `closed_at_9.py` | the same table, if 9 means exactly nine | Python, numpy |
| `two_stories.py` | bad luck against a failing machine, over a range of settings; add `check` to test it on pretend tables | Python, numpy |
| `fail_rate.py` | how often the machine failed: a particle filter, the exact answer beside it, and penalties that can choose zero (add `closed` to read 9 as exactly nine) | Python, numpy |
| `fail_check.py` | tests that fit on simulated factories with a known share of failures (`python fail_check.py 0.05 9 12`) | [ezgillespz](../README.md#run-them) |
| `live/demo.html` | the rotors that are cast in your browser, with `rotors.js` and `rotors.css` | a browser, nothing else |
| `live/test_rotors.js` | checks the live rotors against `numbers.json`, with two planted mistakes it must catch | Node.js |

```
python model.py
python factory.py
python lab.py
```

A casting takes one unit of time, and flaws strike while it lasts. Each place on the ring and each size of flaw is one
reaction, so ezgillespz plays every casting out flaw by flaw. The averages in the post are exact chances from `lab.py`, and
`factory.py` checks them by simulation: 400 factories put 38.1 rotors in the widest group on average, and so do the exact
chances. That took half a minute on a busy desktop, `model.py` takes about 10 seconds, most of it compiling, and
`two_stories.py check` about a minute and a half, and
`fail_rate.py` and `fail_check.py` a minute or two each. The rest is quick. Tested with ezgillespz 0.2.1 on the CPU.

## Change one thing

In `model.py`, `FLAWS` is the average number of flaws on a casting. Guess before you run it: in a much better factory, are the
widest patches still mostly double bad luck?

```python
FLAWS = 0.13         # flaws per casting, on average: try 0.02, then 0.5
```

## The open question

![Rotors by width: the 1989 table, one flaw to a rotor, and flaws at random](widths_wide.png)

One flaw to a rotor expects 2 rotors in the widest group, flaws at random expect about 38, and the table has 23. So the 23 don't
prove that the machine failed, but our model makes too many. Adding machine failures to it predicts the table at most 2.9 times
better (`two_stories.py`). The positions of the bad bars would help: two patches far apart point to two flaws, though they don't
prove it. If you know of such records, I'd love to hear from you: r.danko@pitt.edu.

## What to keep in mind

- We read the last column of the table, 9, as "9 or more". The paper doesn't say; read literally, nine was the widest seen. Then flaws at random give only about 6 of the 23 (`closed_at_9.py`).
- The paper doesn't give the number of bars. Its motors are type 4A80, and we took 20 and 28 bars from two winding tables, which agree but may share a source. `barscan.py`, `max9.py` and `bars_machine.py` show how much hangs on it.
- A few damaged numbers in the table were recovered from the percentages printed beside them, and the castings are worked back from the same percentages.
- The table adds up to 1,041 rotors, while the paper's text says 1,020.
- If a failure damages seven bars or more, the table puts it at fewer than about 20 of the 1,041 bad rotors, and zero fits best once extra settings have to earn their place (`fail_rate.py`). In our tests the same fit missed 20 failures, so zero isn't proof. Failures as narrow as 2 or 3 bars look like ordinary flaws and can't be ruled out.
- Both comparisons with a failing machine read 9 as "9 or more". If it means exactly nine, a failing machine can predict the table far better.

## Sources

- Zh. T. Oganesyan, Izvestiya AN ArmSSR, technical sciences series, 42(4), 199-201 (1989), in Russian: the table.
- Winding data for motors of the 4A series, https://triod.instalator.ru/archives/369, and a second table from the repair firm KREDO,
  https://xn--62-jlcxvk5g.xn--p1ai/poleznaja-informacija/obmotochnie-dannie/63-obmotochnie-dannie-elektrodvigateley-serii-4a, both in Russian: the number of rotor slots.

The counts belong to the people who made them; please cite the paper if you use the numbers.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which `model.py`, `factory.py` and `fail_check.py` need to run. Its University
of Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for anything
else, ask the University. To cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
