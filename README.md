# Undervisited Radar

A small Python program that reads a snapshot of Roblox games and ranks the
ones under 25,000 visits most likely to pass 100,000 visits in the next
30 days.

## How it works

Each game's last 14 days of visits are cleaned before anything is measured:
a day far above the game's typical day counts as a one-off spike and is left
out of the trends, while the level is the median of the last three clean
days. From the cleaned series the program measures the plain and the
count-weighted log trends, how the trend changed from the first week to the
second, and how much history the game has, shrinking the trend towards zero
for games with only a few positive days.

The cleaned level is then projected 30 days forward at the shrunk trend
(capped at +0.25 a day, flattening after day 10) to give a projected
30-day visit total. That projection, the trends, favorites share, session
length, age, newness and interactions between them make 20 features, which
a logistic model (fitted on the 12 public practice weeks) turns into one
breakout probability per game.

## The guards

- **Dead week:** when the established games (25,000 visits or more) are
  sliding, the program answers with an empty list, but only when both
  signs agree: their median trend is below -0.018 and more than 80% of
  them are falling. One sign alone is not enough.
- **List length:** the list grows with the platform mood,
  k = round(6 + 250 * median big-game trend), clamped to at least 3 and
  at most 10 picks, so a cold week gets a short list and a hot week a
  full one.
- **Order:** most likely first, ties broken by the higher level, then the
  smaller game id, so the answer is deterministic.

## Running it

```sh
python3.13 main.py <snapshot.in> <output-dir>
```

With no arguments it reads every `*.in` file from `MAKEFUN_INPUT_DIR`
(default `/input`) and writes `<id>.out` files to `MAKEFUN_OUTPUT_DIR`
(default `/output`); with no input files and stdin piped in, it reads the
snapshot from stdin and prints the answer.

## Validation

- Leave-one-out on the 12 practice weeks: 0.661 (10 of 12 weeks pass)
- Dev grade on the 13 public examples: **92/100** (12 of 13 cases; only
  p01 missed)
- Every case runs in well under the 2-second cap (slowest about 0.16 s
  including interpreter start).
