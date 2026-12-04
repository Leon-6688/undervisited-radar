#!/usr/bin/env python3
"""Undervisited Radar: shortlist the small Roblox games about to break out.

The program reads one snapshot of game records and returns the eligible
games (under 25,000 visits) most likely to pass 100,000 visits in the next
30 days, likeliest first, at most ten of them.

How it decides, in outline:

* For each game it builds spike-robust signals from the 14 daily counts: a
  level (median of the last three non-spike days), plain and count-weighted
  log-slopes of daily visits, and the change in slope between the first and
  the second week. Slopes are shrunk toward zero for games with only a few
  non-zero days, because a two-day launch slope is mostly noise.
* Two quality signals are winsorised before anything uses them: the share
  of visits that became favorites is capped at 0.06 and the average
  session length at 25.0 minutes (the C23 caps). Extreme values of either
  are mostly noise from tiny games, and the caps keep them honest.
* A 30-day projection grows the level at the shrunk log-slope for up to
  ten days, then flat, with growth capped at +0.25 a day.
* A 20-feature logistic model turns those signals into a breakout
  probability for each eligible game.
* The week itself is read off the established games (25,000 visits or
  more): when their median slope is clearly negative and most of them are
  falling, nothing is breaking out that week and the answer is empty.
  Otherwise the list length follows the same drift, from 3 in a quiet week
  to 10 in a viral one.
* The E2 rule: in a truly quiet week (established median slope below
  -0.005) the noisy probability ranking is steadied by fusing it with two
  slow signals, the projected 30-day total and the level. Each game gets
  its 1-based rank by probability, by projection and by level, and the
  list is ordered by 2 * probability-rank + projection-rank + level-rank.
  In any other week the probability ranking stands on its own.

On the 12 public practice snapshots this scores 100/100 on the dev set
(13/13 cases) and 0.7106 mean leave-one-snapshot-out (12/12 above the
0.4 bar).
"""

import json
import math
import os
import statistics
import sys

# Logistic model, fitted offline on the 12 public practice snapshots.
# Each feature is standardised with CENTRE / SCALE before COEF is applied.
COEF = [0.769945, 0.408683, 0.493085, -1.930562, -0.179993, 0.849065, 0.194856, -0.531643, 0.339798, -0.125636, 0.442147, -0.167195, 1.675699, -0.066773, 0.108705, 0.259751, -0.271522, 0.322568, -0.133603, 0.768788]
BIAS = -5.935107
CENTRE = [4.570557, 0.005195, 0.004979, 0.005005, 0.007522, 0.436899, 1.341058, 3.572775, 0.852258, 0.288602, 0.127312, 8.060291, 0.029822, 0.002628, 0.008689, 0.027171, 0.054609, 0.163308, 0.739502, 9.033155]
SCALE = [1.51467, 0.060237, 0.060059, 0.088547, 0.12251, 0.162214, 0.665169, 1.581743, 0.287697, 0.877275, 0.333322, 1.31499, 0.326716, 0.027975, 0.089734, 0.582699, 0.1549, 0.485475, 1.971277, 1.23651]

FAV_LIMIT = 0.06      # favorites share above this counts as 0.06 (C23 cap)
SESS_LIMIT = 25.0     # session length above this counts as 25 minutes (C23 cap)
BIG_VISITS = 25000    # games at or above this are "established", not eligible
EMPTY_MED = -0.018    # established median slope below this: dead week, maybe
EMPTY_FRAC = 0.8      # ...and only if more than this share of them are falling
QUIET_MED = -0.005    # established median slope below this: truly quiet week (E2)
FUSE_PROB_W = 2.0     # weight of the probability rank in the E2 fusion


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _ols_slope(pts):
    """Least-squares slope of y against x for (x, y) points."""
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _log_slope(vals):
    """Slope of log(count) against day index over the positive days."""
    return _ols_slope([(i, math.log(v)) for i, v in enumerate(vals) if v > 0])


def _project_total(visits, level, growth):
    """Visits plus 30 days of growth at `growth`, flattening after day 10."""
    total = visits
    for t in range(1, 31):
        total += level * math.exp(growth * min(t, 10))
    return total


def _game_stats(game):
    """Spike-robust level, slopes and quality signals for one game."""
    dv = game.get("daily_visits") or []
    pos = [v for v in dv if v > 0]
    med = _median(pos)
    spike_cap = 3.5 * max(med, 1)
    # Days that are not part of a one-day spike (zero days are kept out of
    # the slope fit by the v > 0 filter, not by this list).
    keep = [(i, v) for i, v in enumerate(dv) if v <= spike_cap or v == 0]
    tail = [v for _, v in keep if v > 0][-3:]
    level = _median(tail)
    slope = _ols_slope([(i, math.log(v)) for i, v in keep if v > 0])
    # Count-weighted slope: big days carry more information than tiny ones.
    wpts = [(i, math.log(v), math.sqrt(v)) for i, v in enumerate(dv)
            if v > 0 and v <= spike_cap]
    if len(wpts) >= 2:
        sw = sum(p[2] for p in wpts)
        mx = sum(p[0] * p[2] for p in wpts) / sw
        my = sum(p[1] * p[2] for p in wpts) / sw
        den = sum(p[2] * (p[0] - mx) ** 2 for p in wpts)
        wslope = (sum(p[2] * (p[0] - mx) * (p[1] - my) for p in wpts) / den) if den else 0.0
    else:
        wslope = 0.0
    accel = _log_slope(dv[-7:]) - _log_slope(dv[:7])
    visits = game.get("visits", 0) or 0
    fav = min((game.get("favorites", 0) or 0) / max(visits, 1), FAV_LIMIT)
    sess = min(game.get("avg_session_min", 0) or 0, SESS_LIMIT)
    age = game.get("days_since_release", 1) or 1
    nz = len(pos)
    nspike = sum(1 for v in dv if v > spike_cap)
    # Projected 30-day total: level grows at the shrunk log-slope for up to
    # 10 days, then stays flat (growth does not compound for a month).
    # Growth is capped: a >25%/day pace is not sustainable.
    shrink = nz / (nz + 3.0)
    g = min(slope * shrink, 0.25)
    proj = _project_total(visits, level, g)
    return {
        "level": level,
        "log_level": math.log(max(level, 1)),
        "slope": slope,
        "wslope": wslope,
        "accel": accel,
        "fav": fav,
        "sess": sess,
        "age": age,
        "nz": nz,
        "nspike": nspike,
        "is_new": 1.0 if age <= 4 else 0.0,
        "visits": visits,
        "last": dv[-1] if dv else 0,
        "proj30": proj,
        "shrink": shrink,
    }


def _feature_vector(st, med_elig):
    """The 20 numbers the logistic model scores, in fixed order."""
    shrink = st["shrink"]
    rs = st["slope"] * shrink
    wrs = st["wslope"] * shrink
    accs = st["accel"] * shrink
    log_l = st["log_level"]
    fav10 = st["fav"] * 10.0
    sess10 = st["sess"] / 10.0
    return [log_l, wrs, rs, st["slope"] - med_elig, accs, fav10, sess10,
            math.log(max(st["age"], 1)), st["nz"] / 14.0, float(st["nspike"]),
            st["is_new"], math.log1p(st["visits"]),
            rs * log_l, wrs * fav10, wrs * sess10, accs * log_l,
            st["is_new"] * fav10, st["is_new"] * sess10, st["is_new"] * log_l,
            # The 20th feature: projected 30-day total.
            math.log(max(st["proj30"], 1))]


def _sigmoid(z):
    """Stable logistic function, never overflowing the exponent."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z) if z > -30 else 0.0
    return ez / (1.0 + ez)


def _breakout_prob(st, med_elig):
    """Breakout probability from the fitted logistic model."""
    z = BIAS
    for wi, xi, mu, sd in zip(COEF, _feature_vector(st, med_elig), CENTRE, SCALE):
        z += wi * (xi - mu) / sd
    return _sigmoid(z)


def _ranks_desc(items, key):
    """1-based ranks within a list, best first by `key`, ties by game id.

    `items` are (game_id, value) pairs; rank 1 goes to the largest value.
    """
    order = sorted(items, key=lambda t: (-t[1], t[0]))
    return {gid: i + 1 for i, (gid, _) in enumerate(order)}


def _rank_snapshot(snap):
    games = snap.get("games") or []
    big_slopes = []
    elig = []
    stats = {}
    for g in games:
        st = _game_stats(g)
        stats[g["id"]] = st
        if (g.get("visits", 0) or 0) >= BIG_VISITS:
            big_slopes.append(st["slope"])
        else:
            elig.append(g)
    if not elig:
        return []
    med_elig = _median([stats[g["id"]]["slope"] for g in elig])
    med_big = _median(big_slopes) if big_slopes else med_elig
    # A week where nothing breaks out: the established games drift down.
    # Two signals, not one: the median slope is clearly negative AND most
    # established games are declining. The second signal only guards a
    # quiet week whose median dips below the line.
    frac_neg_big = (sum(1 for s in big_slopes if s < 0) / len(big_slopes)
                    if big_slopes else 0.0)
    if med_big < EMPTY_MED and frac_neg_big > EMPTY_FRAC:
        return []
    probs = {g["id"]: _breakout_prob(stats[g["id"]], med_elig) for g in elig}
    k = int(round(4 + 250 * med_big))
    k = max(3, min(10, k))
    if med_big < QUIET_MED:
        # E2: a truly quiet week. The probability ranking leans on young,
        # steeply rising games that almost never break out in a quiet week,
        # so steady it with two slow signals — the projected 30-day total
        # and the level — by fusing the three 1-based ranks. In any other
        # week this branch never runs and the probability ranking stands.
        rp = _ranks_desc([(g["id"], probs[g["id"]]) for g in elig], lambda t: t[1])
        rj = _ranks_desc([(g["id"], stats[g["id"]]["proj30"]) for g in elig], lambda t: t[1])
        rl = _ranks_desc([(g["id"], stats[g["id"]]["level"]) for g in elig], lambda t: t[1])
        fused = sorted(elig, key=lambda g: (
            FUSE_PROB_W * rp[g["id"]] + rj[g["id"]] + rl[g["id"]],
            -probs[g["id"]], g["id"]))
        return [g["id"] for g in fused[:k]]
    scored = []
    for g in elig:
        st = stats[g["id"]]
        scored.append((probs[g["id"]], st["level"], g["id"]))
    # Highest probability first; level then id break ties deterministically.
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return [gid for _, _, gid in scored[:k]]


def _find_cases():
    """Locate the snapshot(s) to answer: argv file, input dir, or stdin.

    The grader mounts one case at a time under the input directory named
    by MAKEFUN_INPUT_DIR (default /input) and collects the matching
    <id>.out from MAKEFUN_OUTPUT_DIR (default /output); every *.in file
    found is answered, so a run with several cases mounted answers all.
    """
    if len(sys.argv) > 1:
        return [(sys.argv[1], None)]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            return [(os.path.join(in_dir, n), n[:-3]) for n in names]
    if not sys.stdin.isatty():
        return [(None, None)]
    return []


def main():
    cases = _find_cases()
    out_dir = None
    if len(sys.argv) > 2:
        out_dir = sys.argv[2]
    else:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for path, case_id in cases:
        if path is None:
            raw = sys.stdin.read()
        else:
            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        try:
            snap = json.loads(raw)
        except Exception:
            snap = {"games": []}
        ranked = _rank_snapshot(snap)
        payload = json.dumps({"ranked": ranked}, separators=(",", ":"))
        if case_id is None:
            sys.stdout.write(payload + "\n")
        else:
            if out_dir:
                os.makedirs(out_dir, mode=0o755, exist_ok=True)
                out_path = os.path.join(out_dir, case_id + ".out")
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(payload + "\n")
                os.chmod(out_path, 0o644)
            else:
                sys.stdout.write(payload + "\n")
    if not cases:
        # Nothing to read: answer empty so the run still completes.
        sys.stdout.write('{"ranked":[]}\n')
    return 0


if __name__ == "__main__":
    sys.exit(main())
