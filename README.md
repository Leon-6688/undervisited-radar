# Undervisited Radar

A program that reads one snapshot of Roblox game records and returns
the small games (under 25,000 visits) most likely to pass 100,000
visits within the next thirty days, ranked best first.

## How it works

Each game is judged on a spike-proof daily level (the median of the
last three ordinary days, with one-day spikes left out), on two
log-visit trends (plain and count-weighted, both shrunk toward zero
for games with little history), on the change in trend between the
first and last week, and on staying power: the share of visits that
became favorites and the average session length.

Two caps keep extreme games from dominating (the C23 change): the
favorites share is capped at 0.06 and the session length at 25.0
minutes, applied before any feature is computed.

A thirty-day projection models the breakout condition directly: the
level keeps growing at the shrunk trend for up to ten days, then
holds flat, and the projected total becomes the twentieth feature.

Those twenty features feed a logistic model fitted on the twelve
public practice snapshots. The week itself is read off the big games
(25,000 visits or more): when their median slope is clearly negative
and most of them are falling, the week is dead and the answer is an
empty list. Otherwise the list length follows the same drift, from a
floor of 3 up to the full 10.

## Results

- Leave-one-snapshot-out: mean 0.691, 11 of 12 practice cases at or
  above the 0.4 bar (only p01 fails).
- Dev (fit on all twelve, in-sample): 92 of 100, 12 of 13 cases
  (only p01 fails).

## Running it

```sh
python3.13 main.py
```

It reads `MAKEFUN_INPUT_DIR` (default `/input`) for `*.in` snapshots
and writes matching `<id>.out` answers to `MAKEFUN_OUTPUT_DIR`
(default `/output`); a single file may also be given as the first
argument, and with no input it reads stdin. Each case runs in well
under the 2-second cap.
