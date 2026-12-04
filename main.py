#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (games under 25,000 visits, 14 daily counts each) and
writes a ranked shortlist of at most 10 ids expected to pass 100,000 visits
within the next 30 days.

Approach (fitted offline on the 12 public practice snapshots, leave-one-
snapshot-out mean score 0.661, 10/12 practice cases at or above the 0.4 bar;
dev 92/100, 12/13):
  * per game, a spike-robust level L (median of the last 3 non-spike days)
    and log-slopes of daily visits, with slopes shrunk toward 0 when the
    game has only a few non-zero days (a 2-day launch slope is noise);
  * a projected 30-day total proj30: visits plus the level grown at the
    shrunk log-slope (capped at 0.25/day) for up to 10 days, then flat;
    log(proj30) is a feature because it directly models the breakout
    condition (visits + 30-day visits >= 100k);
  * a logistic model over level, slopes, week-relative slope, acceleration,
    favorites share, session length, age and new-launch interactions,
    plus the projection feature;
  * the week kind is read off the established games' median slope: in a
    week where nothing breaks out the whole platform drifts down, so the
    median slope of the big games is clearly negative and we answer with
    an empty list, but only when most established games are also
    declining (median slope below -0.018 AND over 80% of them negative);
    otherwise the list length follows the same drift (quiet weeks get a
    short list, viral weeks the full 10), with a floor of 3 picks.
A single-day spike is discounted: spike days are dropped from the level
and the slopes, because spikes fade within days.
"""

import json
import math
import os
import statistics
import sys

# Logistic weights fitted on all 12 practice snapshots (features below,
# standardised with MU / SD). See README for the feature definitions.
W = [0.791333, 0.440857, 0.534654, -1.94131, -0.17173, 0.623493, 0.03682, -0.486153, 0.441991, -0.128393, 0.352722, -0.100663, 1.550152, -0.167687, 0.303036, 0.269072, -0.100251, 0.283238, -0.036948, 0.718007]
B = -5.796983
MU = [4.570557, 0.005195, 0.004979, 0.005005, 0.007522, 0.524672, 1.389871, 3.572775, 0.852258, 0.288602, 0.127312, 8.060291, 0.029822, 0.003319, 0.009185, 0.027171, 0.066152, 0.170039, 0.739502, 9.033155]
SD = [1.51467, 0.060237, 0.060059, 0.088547, 0.12251, 0.29847, 0.774814, 1.581743, 0.287697, 0.877275, 0.333322, 1.31499, 0.326716, 0.035854, 0.095612, 0.582699, 0.205984, 0.522828, 1.971277, 1.23651]

EMPTY_MED_BIG = -0.018  # median slope of established games: below this, no breakout week


def _med(xs):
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


def game_features(game):
    """Spike-robust level, slopes and quality signals for one game."""
    dv = game.get("daily_visits") or []
    pos = [v for v in dv if v > 0]
    med = _med(pos)
    spike_cap = 3.5 * max(med, 1)
    # Days that are not part of a one-day spike (zero days are kept out of
    # the slope fit by the v > 0 filter, not by this list).
    keep = [(i, v) for i, v in enumerate(dv) if v <= spike_cap or v == 0]
    tail = [v for _, v in keep if v > 0][-3:]
    level = _med(tail)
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
    fav = (game.get("favorites", 0) or 0) / max(visits, 1)
    sess = game.get("avg_session_min", 0) or 0
    age = game.get("days_since_release", 1) or 1
    nz = len(pos)
    nspike = sum(1 for v in dv if v > spike_cap)
    # Projected 30-day total: level grows at the shrunk log-slope for up to
    # 10 days, then stays flat (growth does not compound for a month).
    # Growth is capped: a >25%/day pace is not sustainable.
    g = slope * (nz / (nz + 3.0))
    g = min(g, 0.25)
    proj = visits
    for t in range(1, 31):
        proj += level * math.exp(g * min(t, 10))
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
    }


def feature_vector(feat, med_elig):
    """The 20 features score_game standardises (extracted for fitting)."""
    shrink = feat["nz"] / (feat["nz"] + 3.0)
    rs = feat["slope"] * shrink
    wrs = feat["wslope"] * shrink
    accs = feat["accel"] * shrink
    log_l = feat["log_level"]
    fav10 = feat["fav"] * 10.0
    sess10 = feat["sess"] / 10.0
    return [log_l, wrs, rs, feat["slope"] - med_elig, accs, fav10, sess10,
            math.log(max(feat["age"], 1)), feat["nz"] / 14.0, float(feat["nspike"]),
            feat["is_new"], math.log1p(feat["visits"]),
            rs * log_l, wrs * fav10, wrs * sess10, accs * log_l,
            feat["is_new"] * fav10, feat["is_new"] * sess10, feat["is_new"] * log_l,
            # 20th feature: projected 30-day total.
            math.log(max(feat["proj30"], 1))]


def score_game(feat, med_elig):
    """Breakout probability from the fitted logistic model."""
    x = feature_vector(feat, med_elig)
    z = B
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z) if z > -30 else 0.0
    return ez / (1.0 + ez)


def rank_snapshot(snap):
    games = snap.get("games") or []
    big_slopes = []
    elig = []
    feats = {}
    for g in games:
        f = game_features(g)
        feats[g["id"]] = f
        if (g.get("visits", 0) or 0) >= 25000:
            big_slopes.append(f["slope"])
        else:
            elig.append(g)
    if not elig:
        return []
    med_elig = _med([feats[g["id"]]["slope"] for g in elig])
    med_big = _med(big_slopes) if big_slopes else med_elig
    # A week where nothing breaks out: the established games drift down.
    # Two signals, not one: the median slope is clearly negative AND most
    # established games are declining. On the 12 practice snapshots this
    # agrees with the single-threshold rule on every case; the second
    # signal only guards a quiet week whose median dips below the line.
    frac_neg_big = (sum(1 for s in big_slopes if s < 0) / len(big_slopes)
                    if big_slopes else 0.0)
    if med_big < EMPTY_MED_BIG and frac_neg_big > 0.8:
        return []
    scored = []
    for g in elig:
        f = feats[g["id"]]
        scored.append((score_game(f, med_elig), f["level"], g["id"]))
    # Highest probability first; level then id break ties deterministically.
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    k = int(round(6 + 250 * med_big))
    k = max(3, min(10, k))
    return [gid for _, _, gid in scored[:k]]


def find_cases():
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
    cases = find_cases()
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
        ranked = rank_snapshot(snap)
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
