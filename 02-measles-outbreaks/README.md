# One sick traveler, a thousand futures

Why do most measles outbreaks fizzle out, while a few grow large? This is the code behind the blog post
[One sick traveler, a thousand futures](https://rpdanko.github.io/blog/one-sick-traveler/).

![The same simulated town, forty times](town.jpg)

| File | What it does | Needs |
|---|---|---|
| `model.py` | the toy town: 1,000 people, one first patient, 10,000 futures | [ezgillespz](../README.md#run-them) |
| `sizes.py` | three versions of the model against real outbreaks in the United States and Canada | numpy, scipy |
| `schools.py` | outbreaks among 20,795 real American schools | [ezgillespz](../README.md#run-them), scipy, and the file below |

```
python model.py
python sizes.py
python schools.py all-measles-rates.csv
```

For `schools.py`, get `all-measles-rates.csv` from [The Wall Street Journal's repository](https://github.com/WSJ/measles-data) (CC BY-SA 4.0).
It isn't included here.
It runs 5,000 outbreaks in about four minutes. The number of big outbreaks, and how big they get, shifts a little from run to run.
Set `RUNS=200000` for steadier numbers; that takes much longer.

## Change one thing

In `model.py`, `PASSED_ON` is how many people one patient infects at the start. Guess before you run it: how many futures will sweep through town at 1.2? At 5?

## The open question

![Each dot is a school, placed by the share of its children vaccinated](schools_wide.png)

![Big outbreaks: seven real ones, and far too many in the model with real schools](giants_wide.png)

With real schools in it, the model makes about 40 outbreaks of 50 people or more, where the records show 7. What stops the others?
The model has no quarantine, no closed schools and no extra vaccination, but we haven't tested whether that is the answer.
If you can see what we're missing, I'd love to hear from you: r.danko@pitt.edu.

## What to keep in mind

- `sizes.py` is fitted to the American outbreaks from 1997 to 1999. Everything else in it is predicted, though we had seen the Canadian table beforehand.
- The schools are from 15 states, in 2017-18 or 2018-19. Adults and families are left out. New York and Washington lacked student numbers, yet had three of the seven big outbreaks.
- How much schools mix matters a lot. Set `COUNTY` to 1 and the big outbreaks become far fewer, but other sizes no longer fit.

## Sources

- S. Blumberg and J. O. Lloyd-Smith, Epidemics 5, 131-145 (2013): the outbreaks from 1997 to 2001.
- G. De Serres and colleagues, Open Forum Infectious Diseases 2, ofv048 (2015): Canada, 2002 to 2013.
- A. D. Mathis and colleagues, Clinical Infectious Diseases 75, 416-424 (2022): the United States, 2001 to 2019.
- J. O. Lloyd-Smith and colleagues, Nature 438, 355-359 (2005): the idea that a few people do most of the infecting.
- The Wall Street Journal, https://github.com/WSJ/measles-data (CC BY-SA 4.0). The two school pictures here, `schools_wide.png` and `giants_wide.png`, are shared under that license.
