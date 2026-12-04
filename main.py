"""Undervisited Radar: pick the small Roblox games most likely to explode.

The snapshot holds one week of daily visits per game plus totals, favorites,
session length and age. A game counts as a candidate while it sits under
25,000 visits, and it counts as a breakout when it reaches 100,000 visits
within the following month. This program scores every candidate with a
20-feature logistic model, then returns the strongest few, most confident
first.

How the score is built: each game's daily series is cleaned of one-day
spikes before any trend is measured, the trend is shrunk towards zero for
games with little history, and the cleaned level is projected forward a
month to give a 30-day total. Those signals, plus favorites share, session
length, age, newness and a handful of interactions between them, make the
20 features. The fitted logistic weights turn them into one probability.

Two guards keep the list honest. When the established games (25,000 visits
or more) are all sliding at once, the whole week is dead and the program
answers with an empty list, but only when both signs agree: their median
trend is clearly negative and almost all of them are falling. Otherwise
the list length grows with the platform mood, from 3 picks in a cold week
to 10 in a hot one.

Validation on the public dev set: leave-one-out 0.661 (10 of 12 weeks),
dev 92/100 (12 of 13 cases, only p01 missed).
"""

import json
import math
import os
import sys

# A candidate is any game still under this many total visits.
CANDIDATE_MAX_VISITS = 25000
# Never return more than this many ids.
MAX_PICKS = 10
# A daily count above this multiple of the game's typical day is a spike.
SPIKE_MULTIPLE = 3.5
# The empty-week guard: both of these must hold at once.
DEAD_WEEK_MEDIAN_SLOPE = -0.018
DEAD_WEEK_NEGATIVE_SHARE = 0.8
# List length: k = round(6 + 250 * median big-game slope), clamped.
LIST_BASE = 6
LIST_SLOPE_SCALE = 250
LIST_MIN = 3

# Logistic model fitted on the 12 public practice weeks (IRLS, ridge 1.0).
# Each weight lines up with one of the 20 features, in feature order.
WEIGHTS = [
    0.791333, 0.440857, 0.534654, -1.94131, -0.17173,
    0.623493, 0.03682, -0.486153, 0.441991, -0.128393,
    0.352722, -0.100663, 1.550152, -0.167687, 0.303036,
    0.269072, -0.100251, 0.283238, -0.036948, 0.718007,
]
INTERCEPT = -5.796983
# Feature means used to centre each feature before scoring.
CENTERS = [
    4.570557, 0.005195, 0.004979, 0.005005, 0.007522,
    0.524672, 1.389871, 3.572775, 0.852258, 0.288602,
    0.127312, 8.060291, 0.029822, 0.003319, 0.009185,
    0.027171, 0.066152, 0.170039, 0.739502, 9.033155,
]
# Feature scales used to divide each centred feature before scoring.
SCALES = [
    1.51467, 0.060237, 0.060059, 0.088547, 0.12251,
    0.29847, 0.774814, 1.581743, 0.287697, 0.877275,
    0.333322, 1.31499, 0.326716, 0.035854, 0.095612,
    0.582699, 0.205984, 0.522828, 1.971277, 1.23651,
]


def _median(values):
    """Middle value of a list, averaging the two middles when even."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _trend(xs, ys):
    """Least-squares slope of ys against xs; 0 when it cannot be fit."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    top = 0.0
    bottom = 0.0
    for x, y in zip(xs, ys):
        dx = x - mean_x
        top += dx * (y - mean_y)
        bottom += dx * dx
    if bottom == 0.0:
        return 0.0
    return top / bottom


def _weighted_trend(xs, ys, ws):
    """Slope of ys against xs weighted by ws (weighted least squares)."""
    total = sum(ws)
    if total == 0.0 or len(xs) < 2:
        return 0.0
    mean_x = sum(w * x for w, x in zip(ws, xs)) / total
    mean_y = sum(w * y for w, y in zip(ws, ys)) / total
    top = 0.0
    bottom = 0.0
    for w, x, y in zip(ws, xs, ys):
        dx = x - mean_x
        top += w * dx * (y - mean_y)
        bottom += w * dx * dx
    if bottom == 0.0:
        return 0.0
    return top / bottom


def _sigmoid(logit):
    """Logistic function, computed in a way that cannot overflow."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)


def _project_total(visits, level, growth):
    """Visits now plus 30 days of the level growing at `growth` a day.

    Growth is capped at +0.25 a day and flattens after day 10, so a hot
    streak cannot compound without limit through the month.
    """
    if growth > 0.25:
        growth = 0.25
    total = visits
    for day in range(1, 31):
        total += level * math.exp(growth * min(day, 10))
    return total


def _game_stats(game):
    """Turn one game's raw record into the numbers the model needs.

    Returns a dict with the cleaned level, the plain and weighted trends,
    acceleration, shrinkage, spike count, favorites share, age, newness,
    last-day count and the projected 30-day visit total.
    """
    daily = game.get("daily_visits") or []
    counts = [float(c) for c in daily]
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)

    positive = [c for c in counts if c > 0.0]
    nz = len(positive)
    typical = _median(positive) if positive else 0.0
    cap = SPIKE_MULTIPLE * max(typical, 1.0)

    # Days the trend is allowed to see: positive days at or under the cap.
    clean = [(i, c) for i, c in enumerate(counts) if 0.0 < c <= cap]
    if clean:
        recent = [c for _, c in clean[-3:]]
        level = _median(recent)
        slope = _trend(
            [float(i) for i, _ in clean],
            [math.log(c) for _, c in clean],
        )
        weighted = _weighted_trend(
            [float(i) for i, _ in clean],
            [math.log(c) for _, c in clean],
            [math.sqrt(c) for _, c in clean],
        )
    else:
        level = 0.0
        slope = 0.0
        weighted = 0.0

    def _window_trend(days):
        """Plain log trend over one slice of the daily series."""
        pts = [(i, c) for i, c in days if c > 0.0]
        if len(pts) < 2:
            return 0.0
        return _trend(
            [float(i) for i, _ in pts],
            [math.log(c) for _, c in pts],
        )

    first_week = list(enumerate(counts[:7]))
    last_week = list(enumerate(counts[-7:], start=max(0, len(counts) - 7)))
    acceleration = _window_trend(last_week) - _window_trend(first_week)

    shrink = nz / (nz + 3.0) if nz else 0.0
    spikes = sum(1 for c in counts if c > cap)
    fav_share = favorites / max(visits, 1.0)
    is_new = 1.0 if age <= 4.0 else 0.0
    last_day = counts[-1] if counts else 0.0

    # Project the level forward 30 days at the shrunk trend.
    projected = _project_total(visits, level, slope * shrink)

    return {
        "id": game.get("id"),
        "visits": visits,
        "level": level,
        "slope": slope,
        "weighted": weighted,
        "acceleration": acceleration,
        "shrink": shrink,
        "nz": nz,
        "spikes": spikes,
        "fav_share": fav_share,
        "session": session,
        "age": age,
        "is_new": is_new,
        "last_day": last_day,
        "projected": projected,
    }


def _features(stats, median_slope):
    """Build the 20 model features for one game, in model order.

    The first twelve are the raw signals, the last eight are products of
    them: trend times level, trend times favorites share and session
    length, acceleration times level, and newness times favorites share,
    session length and level. The final feature is the projected total.
    """
    s = stats
    level_log = math.log(max(s["level"], 1.0))
    w_slope = s["weighted"] * s["shrink"]
    slope = s["slope"] * s["shrink"]
    slope_rel = s["slope"] - median_slope
    accel = s["acceleration"] * s["shrink"]
    fav = s["fav_share"] * 10.0
    sess = s["session"] / 10.0
    age_log = math.log(max(s["age"], 1.0))
    coverage = s["nz"] / 14.0
    spikes = float(s["spikes"])
    new = s["is_new"]
    visits_log = math.log1p(s["visits"])
    proj_log = math.log(max(s["projected"], 1.0))
    return [
        level_log,
        w_slope,
        slope,
        slope_rel,
        accel,
        fav,
        sess,
        age_log,
        coverage,
        spikes,
        new,
        visits_log,
        slope * level_log,
        w_slope * fav,
        w_slope * sess,
        accel * level_log,
        new * fav,
        new * sess,
        new * level_log,
        proj_log,
    ]


def _probability(feats):
    """Standardise the features, apply the weights, squash to a chance."""
    logit = INTERCEPT
    for value, centre, scale, weight in zip(feats, CENTERS, SCALES, WEIGHTS):
        logit += ((value - centre) / scale) * weight
    return _sigmoid(logit)


def _rank_snapshot(snapshot):
    """Rank one snapshot's candidates; returns the ids to answer with."""
    games = snapshot.get("games") or []
    stats = [_game_stats(g) for g in games]
    candidates = [s for s in stats if s["visits"] < CANDIDATE_MAX_VISITS]
    if not candidates:
        return []

    # The platform mood comes from the established games alone.
    big = [s for s in stats if s["visits"] >= CANDIDATE_MAX_VISITS]
    if big:
        med_big = _median([s["slope"] for s in big])
        neg_share = sum(1 for s in big if s["slope"] < 0.0) / len(big)
    else:
        med_big = 0.0
        neg_share = 0.0

    # A dead week only when both big-game signs agree it is dead: the
    # median established trend is clearly negative AND almost every
    # established game is falling. One sign alone is not enough, because
    # a single quiet week can look dead on the median while a few games
    # still break out, and vice versa.
    if med_big < DEAD_WEEK_MEDIAN_SLOPE and neg_share > DEAD_WEEK_NEGATIVE_SHARE:
        return []

    # Feature 4 is each candidate's trend minus the candidates' median.
    median_slope = _median([s["slope"] for s in candidates])
    scored = []
    for s in candidates:
        feats = _features(s, median_slope)
        scored.append((_probability(feats), s["level"], s["id"]))

    # Most likely first, then the higher level, then the smaller id.
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    # The list grows with the platform mood: 3 in a cold week, 10 hot.
    k = round(LIST_BASE + LIST_SLOPE_SCALE * med_big)
    k = max(LIST_MIN, min(MAX_PICKS, k))
    return [gid for _, _, gid in scored[:k]]


def _load_snapshot(text):
    """Parse one snapshot; bad JSON counts as an empty snapshot."""
    try:
        data = json.loads(text)
    except Exception:
        return {"games": []}
    if not isinstance(data, dict):
        return {"games": []}
    return data


def _collect_cases():
    """Work out which cases to run and where their answers go.

    Returns (cases, out_dir): cases is a list of (case_id, text) where
    case_id is None for a stdin case, and out_dir is None when the answer
    belongs on stdout instead of in a file.
    """
    args = sys.argv[1:]
    out_dir = None
    if len(args) >= 2:
        out_dir = args[1]
    else:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    if args:
        path = args[0]
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        case_id = os.path.splitext(os.path.basename(path))[0]
        return [(case_id, text)], out_dir

    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    cases = []
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                full = os.path.join(in_dir, name)
                with open(full, "r", encoding="utf-8") as handle:
                    cases.append((name[:-3], handle.read()))
    if cases:
        return cases, out_dir

    if not sys.stdin.isatty():
        return [(None, sys.stdin.read())], None
    return [], None


def _write_answer(out_dir, case_id, ranked):
    """Write one answer, either to its <id>.out file or to stdout."""
    payload = json.dumps({"ranked": ranked}) + "\n"
    if case_id is None:
        sys.stdout.write(payload)
        return
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    try:
        os.chmod(out_dir, 0o755)
    except OSError:
        pass
    dest = os.path.join(out_dir, case_id + ".out")
    with open(dest, "w", encoding="utf-8") as handle:
        handle.write(payload)
    try:
        os.chmod(dest, 0o644)
    except OSError:
        pass


def main():
    cases, out_dir = _collect_cases()
    if not cases:
        sys.stdout.write(json.dumps({"ranked": []}) + "\n")
        return
    for case_id, text in cases:
        snapshot = _load_snapshot(text)
        ranked = _rank_snapshot(snapshot)
        _write_answer(out_dir, case_id, ranked)


if __name__ == "__main__":
    main()
