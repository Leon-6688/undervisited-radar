# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within the next 30 days. Built for make.fun's "Undervisited Radar:
Rank the Next Roblox Breakout" bounty.

## Run it

```sh
python3 main.py
```

The program reads every `*.in` snapshot from `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes one `*.out` answer per case to
`$MAKEFUN_OUTPUT_DIR` (default `/output`). A single file can also be
passed as an argument (`python3 main.py snapshot.in outdir`), or a
snapshot can be piped on stdin, in which case the answer is printed.

## Method

Each game gets a spike-robust level (median of its last 3 non-spike days)
and log-slopes of its daily visits, with slopes shrunk toward zero when
the game has only a few non-zero days, because a two-day launch slope is
noise. A projected 30-day total is computed as well: visits plus the level
grown at the shrunk log-slope (capped at 0.25/day) for up to 10 days, then
flat. Its log, log(proj30), is a feature of the model because it directly
models the breakout condition (visits + 30-day visits >= 100k).

A logistic model over level, slopes, week-relative slope, acceleration,
favorites share, session length, age, new-launch interactions and the
projection feature (20 features, weights fitted with converged IRLS,
ridge lambda = 1.0, on the 12 public practice snapshots) scores every
eligible game.

The week kind is read off the established games' median slope: in a week
where nothing breaks out the whole platform drifts down. The answer is an
empty list only on two signals together: the median slope of established
games is below -0.018 AND more than 80% of those games are declining.
Otherwise the list length follows the same drift, short in quiet weeks
and the full 10 in viral weeks, with a floor of 3 picks, because extra
picks past the number of breakouts dilute the score.

Local check on the 13 public examples: dev 92/100, 12/13 pass (only p01
fails). Leave-one-snapshot-out estimate: mean score 0.661, 10 of 12 at or
above 0.4.
