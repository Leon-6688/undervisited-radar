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
noise. A logistic model over level, slopes, week-relative slope,
acceleration, favorites share, session length, age and new-launch
interactions (weights fitted on the 12 public practice snapshots) scores
every eligible game.

The week kind is read off the established games' median slope: in a week
where nothing breaks out the whole platform drifts down, so a clearly
negative median slope means answering with an empty list. Otherwise the
list length follows the same drift, short in quiet weeks and the full 10
in viral weeks, because extra picks past the number of breakouts dilute
the score.

Local check on the 13 public examples: ex1 passes with score 1.0 and
8 of the 12 practice snapshots pass at the 0.4 bar (leave-one-snapshot-out
estimate: mean score 0.54, 7 of 12 at or above 0.4).
