#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Interface
---------
Reads each snapshot in MAKEFUN_INPUT_DIR (default /input) and writes, for
every <id>.in, a file <id>.out in MAKEFUN_OUTPUT_DIR (default /output)
holding {"ranked": [...]}: up to 10 ids of games under 25,000 visits that
are most likely to reach 100,000 visits within 30 days after the snapshot,
surest first.  An empty list is written when nothing is expected to break
out.  Pure Python 3 standard library only.

Signals used, per game
----------------------
* ``daily_visits`` -- the 14 daily visit counts leading up to the snapshot.
  All trajectory estimation uses only the nonzero days, so launch gaps and
  zero-filled days do not drag the level down or fabricate a slope.
* ``visits`` -- cumulative visits; a game is a candidate only while this is
  below 25,000, and it still needs ``100,000 - visits`` further visits.
* ``favorites`` / ``visits`` -- the favorites share, a staying-power signal.
* ``avg_session_min`` -- average session length, the second staying-power
  signal.  Together the two staying-power signals set how fast the fitted
  growth rate decays over the 30-day projection (see below).

Per-game trajectory (``_analyze``)
----------------------------------
Level and growth are estimated robustly so that one huge day cannot fake a
trend.  The level is the median of the second half of the nonzero days.
The growth rate blends two slopes with weight BLEND_W = 0.3 on the second:
the median-ratio slope (log ratio of the two halves' medians over the gap
between their mean day indices) and a winsorised log-linear OLS slope, in
which each point is first clipped to within a factor 3 of the median of
its +-2-day neighbourhood in log space.  The blended slope is shrunk by
npts / (npts + SHRINK_K) -- sparse series are trusted less -- and capped to
[CAP_LO, CAP_HI] = [-0.06, 0.35] log-visits per day.

A series that is one dominant peak followed by a decaying tail is detected
as a spike instead: the peak must be at least SPIKE_MULT = 4x the median of
all nonzero days, must not sit on the final day, the last post-peak day
must be under 65% of the peak, and the mean day-to-day ratio after the peak
must be under 0.92.  A spike game is projected from its pre-spike baseline
(median of the pre-peak days) plus a geometrically decaying tail whose
ratio is the observed post-peak decay clamped to [0.3, 0.85]; in practice
such a game never accumulates enough visits to break out.

Projection and breakout probability (``_project``)
--------------------------------------------------
Non-spike games are projected 30 days forward day by day.  The per-day
persistence factor rho starts at RHO0 = 1.0, gains Q_FAV = 0.1 for every
0.1 of favorites share above 6%, and gains Q_SESS = 0.15 for every 10
session minutes above 15, then is clamped to [0.75, 1.0].  On day t the
level is multiplied by exp(slope * rho ** (t - 1)) and added to the total,
so weak staying power bends the growth curve down over the horizon while
strong staying power keeps it compounding.  The 30-day total becomes a
breakout probability through a normal CDF on
log(projected / needed) / SIGMA with SIGMA = 0.3, clamped to
[1e-6, 0.999].  Candidates are ranked by descending probability, breaking
ties by the projected/needed ratio and then by game id.

Week type: platform drift (``_week_drift``)
-------------------------------------------
The snapshot's week type is read off the established games (>= 25,000
visits), which are not themselves candidates: drift is the ratio of their
total visits over the last 3 days to their total over the first 3 days
(1.0 when there are no established games).  Every candidate's projection
is scaled by exp(W_DRIFT * (drift - 1.0)) with W_DRIFT = 1.0, so a rising
platform lifts all projections and a falling one lowers them.  A week
whose established games are drifting down hard (drift < NONE_DRIFT =
0.93) is treated as a no-breakout week outright: the answer is the empty
list regardless of individual probabilities.

Choosing the list: exact expected score (``_select``)
-----------------------------------------------------
The answer's length is chosen exactly, not by a probability threshold.
Under independence, each candidate prefix of the ranking (lengths 1..10)
is scored in expectation against the Poisson-binomial distribution of the
remaining games' breakouts: the code enumerates every hit subset of the
prefix, weights it by its probability, and for each subset averages the
discounted hit reward (discount 1 / log2(rank + 1) per hit position,
normalised by the cumulative discount of max(prefix length, total hits,
capped at 10)) over the suffix distribution of how many of the other
games break out.  The empty prefix scores P(no breakout at all) and wins
whenever no positive-length prefix beats it.  The highest-scoring prefix
is the answer, so the list stops exactly where one more, weaker candidate
would lower the expected score.

Determinism
-----------
The program is fully deterministic: no randomness, no wall-clock or
environment dependence beyond the two directory variables, input files
are processed in sorted name order, ranking ties end at the game id, and
every computation is plain float arithmetic in a fixed order.  The same
snapshot therefore always produces byte-identical output.

The constants above were fitted and leave-one-out validated on the 12
public practice snapshots shipped with the bounty kit.
"""

import json
import math
import os
import sys

# --- fitted constants (grid search on the practice snapshots) -------------
BLEND_W = 0.3        # weight of the winsorised-OLS slope/level vs median's
SIGMA = 0.3          # log-space noise of the projection -> probability
SHRINK_K = 6.0       # slope shrinkage: slope *= npts / (npts + SHRINK_K)
RHO0 = 1.0           # base growth persistence
Q_FAV = 0.1          # persistence gain per 0.1 of favorites share above 6%
Q_SESS = 0.15        # persistence gain per 10 session minutes above 15
W_DRIFT = 1.0        # log-projection shift per unit of platform drift
CAP_HI = 0.35         # daily growth caps
CAP_LO = -0.06
NONE_DRIFT = 0.93    # established-games drift below this -> empty list
SPIKE_MULT = 4.0     # peak / median at or above this can be a spike
TARGET = 100000
ELIGIBLE_BELOW = 25000
DAYS = 30

DISC = [1.0 / math.log2(i + 1) for i in range(1, 12)]
DEN = [0.0] + [sum(DISC[:m]) for m in range(1, 12)]


def _med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _analyze(g):
    """Robust per-game trajectory summary."""
    dv = g.get("daily_visits") or []
    v = g.get("visits") or 0
    r = {
        "v": v,
        "fav": (g.get("favorites") or 0) / v if v else 0.0,
        "sess": g.get("avg_session_min") or 0.0,
        "need": TARGET - v,
        "npts": 0,
        "spike": False,
        "endfit": 0.0,
        "slope": 0.0,
        "endfit_w": 0.0,
        "slope_w": 0.0,
        "tail": 0.0,
        "decay": 0.6,
    }
    nz = [(i, x) for i, x in enumerate(dv) if x > 0]
    r["npts"] = len(nz)
    if not nz:
        return r
    vals = [x for _, x in nz]
    mall = _med(vals)
    peak = max(vals)
    # Spike: one dominant peak, then a decaying tail.
    if mall > 0 and peak >= SPIKE_MULT * mall:
        ki = dv.index(peak)
        if ki <= len(dv) - 2:
            post = [x for x in dv[ki + 1:] if x > 0]
            if post and post[-1] < 0.65 * peak:
                ratios = [post[i + 1] / post[i] for i in range(len(post) - 1)
                          if post[i] > 0]
                avg_ratio = sum(ratios) / len(ratios) if ratios else 0.6
                if avg_ratio < 0.92:
                    pre = [x for x in dv[:ki] if x > 0]
                    r["spike"] = True
                    r["endfit"] = _med(pre) if pre else mall
                    r["tail"] = float(dv[-1])
                    r["decay"] = min(0.85, max(0.3, avg_ratio))
                    return r
    # Median-split level and slope over the nonzero days.
    npts = len(nz)
    half = max(1, npts // 2)
    first = nz[:npts - half] if npts - half >= 1 else nz[:1]
    second = nz[npts - half:]
    med1 = _med([x for _, x in first])
    med2 = _med([x for _, x in second])
    c1 = sum(i for i, _ in first) / len(first)
    c2 = sum(i for i, _ in second) / len(second)
    if med1 > 0 and med2 > 0 and c2 > c1:
        r["slope"] = math.log(med2 / med1) / (c2 - c1)
    r["endfit"] = med2
    # Winsorised log-linear fit (each point clipped to 3x of a rolling
    # median), which resists one-day spikes while tracking smooth growth.
    if npts >= 2:
        n = len(dv)
        cl = {}
        for i, x in pts_iter(dv):
            nb = [math.log(dv[j]) for j in range(max(0, i - 2), min(n, i + 3))
                  if dv[j] > 0]
            m = _med(nb)
            cl[i] = min(max(math.log(x), m - math.log(3.0)),
                        m + math.log(3.0))
        xs = [i for i, _ in nz]
        ys = [cl[i] for i in xs]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            r["slope_w"] = sum((x - mx) * (y - my)
                               for x, y in zip(xs, ys)) / den
        r["endfit_w"] = math.exp(my + r["slope_w"] * ((n - 1) - mx))
    else:
        r["slope_w"] = r["slope"]
        r["endfit_w"] = r["endfit"]
    return r


def pts_iter(dv):
    return [(i, x) for i, x in enumerate(dv) if x > 0]


def _project(r):
    """Projected visits over the 30 days after the snapshot."""
    if r["spike"]:
        tot = max(r["endfit"], 0.0) * DAYS
        d = r["decay"]
        tail = r["tail"]
        tot += tail * d * (1.0 - d ** (DAYS - 1)) / (1.0 - d) if d < 1.0 \
            else tail * (DAYS - 1)
        return tot
    s = BLEND_W * r["slope_w"] + (1.0 - BLEND_W) * r["slope"]
    s *= r["npts"] / (r["npts"] + SHRINK_K)
    s = max(CAP_LO, min(CAP_HI, s))
    level = BLEND_W * r["endfit_w"] + (1.0 - BLEND_W) * r["endfit"]
    if level <= 0:
        return 0.0
    rho = RHO0 + Q_FAV * (r["fav"] - 0.06) * 10.0 \
        + Q_SESS * (r["sess"] - 15.0) / 10.0
    rho = max(0.75, min(1.0, rho))
    tot = 0.0
    lvl = level
    for t in range(1, DAYS + 1):
        lvl *= math.exp(s * (rho ** (t - 1)))
        tot += lvl
    return tot


def _week_drift(games):
    est = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_BELOW]
    if not est:
        return 1.0
    a = sum(sum((g.get("daily_visits") or [])[:3]) for g in est) / 3.0
    b = sum(sum((g.get("daily_visits") or [])[-3:]) for g in est) / 3.0
    return b / a if a > 0 else 1.0


# How the expected score of a candidate prefix is computed, step by step:
#
# 1. Suffix counts (Poisson-binomial).  suff[k][b] holds the probability
#    that exactly b of the games cands[k:] break out, built backwards from
#    suff[n] = [1, 0, ...] by folding in one game's probability at a time:
#    row[b] keeps the "this game misses" mass nxt[b] * (1 - p) and gains
#    the "this game hits" mass nxt[b - 1] * p.  Counts are capped at 11,
#    with all overflow mass accumulated into bucket 11, because the score
#    never distinguishes more than 10 total hits.
# 2. Hit subsets of the prefix.  For a prefix of length plen, every one of
#    its 2**plen hit subsets is enumerated as a bitmask.  A subset's
#    probability is the product of p_i over its hits and (1 - p_i) over
#    its misses; its undiscounted reward num is the sum of DISC[i] =
#    1 / log2(i + 1) over the hit positions i, and hits is its size.
# 3. Mixing prefix and suffix.  For each subset, the suffix row
#    suff[plen][b] gives the probability that exactly b of the *other*
#    games break out.  With bt = hits + b total breakouts, the subset's
#    score contribution is num / DEN[max(plen, min(bt, 10))], i.e. its
#    discounted reward normalised by the cumulative discount of the
#    longer of the list itself and the capped total hit count.  Averaging
#    that over b (weighted by suff[plen][b]) and then over all subsets
#    (weighted by their probabilities) yields the prefix's exact expected
#    score under independence.
# 4. Choosing the length.  The empty prefix scores suff[0][0] -- the
#    probability that nothing breaks out at all.  Prefixes of length
#    1..10 are tried in order and the first one to beat the running best
#    replaces it, so ties keep the shorter list and the empty list wins
#    whenever no prefix beats the no-breakout outcome.
def _select(cands, drift):
    """cands: [(id, prob)] sorted by descending probability.

    Returns the prefix with the highest exact expected score under
    independence (the empty prefix scores P(no breakout at all))."""
    if drift < NONE_DRIFT or not cands:
        return []
    probs = [p for _, p in cands]
    n = len(probs)
    # suff[k][b] = P(exactly b breakouts among cands[k:]), b capped at 11.
    suff = [[0.0] * 12 for _ in range(n + 1)]
    suff[n][0] = 1.0
    for k in range(n - 1, -1, -1):
        p = probs[k]
        row, nxt = suff[k], suff[k + 1]
        for b in range(12):
            row[b] = nxt[b] * (1.0 - p)
        for b in range(11):
            row[b + 1] += nxt[b] * p
        row[11] += nxt[11] * p
    best_list = []
    best_val = suff[0][0]
    for plen in range(1, min(10, n) + 1):
        pp = probs[:plen]
        others = suff[plen]
        val = 0.0
        for mask in range(1 << plen):
            pr = 1.0
            num = 0.0
            hits = 0
            for i in range(plen):
                if mask >> i & 1:
                    pr *= pp[i]
                    num += DISC[i]
                    hits += 1
                else:
                    pr *= 1.0 - pp[i]
            if pr == 0.0 or num == 0.0:
                continue
            s = 0.0
            for b in range(12):
                if others[b] == 0.0:
                    continue
                bt = hits + b
                if bt == 0:
                    continue
                s += others[b] * num / DEN[max(plen, min(bt, 10))]
            val += pr * s
        if val > best_val:
            best_val = val
            best_list = [c[0] for c in cands[:plen]]
    return best_list


def rank_snapshot(games):
    drift = _week_drift(games)
    cands = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_BELOW:
            continue
        r = _analyze(g)
        future = _project(r)
        future *= math.exp(W_DRIFT * (drift - 1.0))
        if future > 0 and r["need"] > 0:
            p = _norm_cdf((math.log(future) - math.log(r["need"])) / SIGMA)
        else:
            p = 0.0
        p = min(max(p, 1e-6), 0.999)
        ratio = future / r["need"] if r["need"] > 0 else 0.0
        cands.append((g["id"], p, ratio))
    cands.sort(key=lambda t: (-t[1], -t[2], t[0]))
    return _select([(c, p) for c, p, _ in cands], drift)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap.get("games") or [])
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
