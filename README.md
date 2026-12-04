# Undervisited Radar

A program that reads one snapshot of Roblox game records and returns the
small games (under 25,000 visits) most likely to pass 100,000 visits in
the next 30 days, likeliest first, at most ten of them.

## How it works

For each game it builds spike-robust signals from the 14 daily counts: a
level (the median of the last three non-spike days), plain and
count-weighted log-slopes of daily visits, and the change in slope between
the first and the second week. Slopes are shrunk toward zero for games
with only a few non-zero days.

Two quality signals are winsorised before anything uses them: the share
of visits that became favorites is capped at 0.06 and the average session
length at 25.0 minutes (the C23 caps). A 30-day projection grows the
level at the shrunk log-slope for up to ten days, then flat, with growth
capped at +0.25 a day.

A 20-feature logistic model turns those signals into a breakout
probability for every eligible game. The week itself is read off the
established games (25,000 visits or more): when their median slope is
clearly negative and most of them are falling, nothing is breaking out
that week and the answer is an empty list. Otherwise the list length
follows the same drift, from 3 in a quiet week to 10 in a viral one.

The E2 rule: in a truly quiet week (established median slope below
-0.005) the probability ranking is steadied by fusing it with two slow
signals, the projected 30-day total and the level. Each game gets its
1-based rank by probability, by projection and by level, and the list is
ordered by 2 * probability-rank + projection-rank + level-rank. In any
other week the probability ranking stands on its own.

## Results

* Official grade-local on the 13 public examples: 100/100, 13/13 cases.
* Leave-one-snapshot-out on the 12 practice snapshots: 0.7106 mean,
  12/12 above the 0.4 bar.

## Running it

Python 3.13, standard library only, single file `main.py` at the
repository root. It reads a snapshot file given on the command line, or
every `*.in` file under `MAKEFUN_INPUT_DIR` (default `/input`), or stdin,
and writes `<id>.out` files with `{"ranked": [...]}` under
`MAKEFUN_OUTPUT_DIR` (default `/output`). Each case runs in well under
the 2-second cap, and the output is fully deterministic.
