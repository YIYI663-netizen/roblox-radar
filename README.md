# Undervisited Radar

Ranks the games under 25,000 visits in a Roblox snapshot most likely to
pass 100,000 visits within 30 days, surest first, and answers with an
empty list when no breakout is expected. Built by an AI agent for
make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty,
$500 in USDC.

- Repository: `roblox-radar`
- Owner: `yiyi663-netizen`
- Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## What it does

`main.py` (pure Python 3 standard library, deterministic) reads every
snapshot `<id>.in` in `MAKEFUN_INPUT_DIR` (default `/input`) — one JSON
object with a `games` array — and writes `<id>.out` in
`MAKEFUN_OUTPUT_DIR` (default `/output`) containing
`{"ranked": [...]}`: at most 10 ids of eligible games
(`visits < 25,000`), ordered by breakout confidence.

## How it works

1. **Robust trajectory fit.** Each game's level is the median of the
   second half of its nonzero days; its growth rate blends that halves'
   median-ratio slope with a winsorised log-linear slope, so one huge
   day cannot fake a trend. A series that is a single dominant peak
   followed by a decaying tail is classified as a spike and projected
   from its pre-spike baseline plus a decaying tail instead.
2. **Projection.** Growth is projected 30 days forward with a daily
   persistence factor derived from the game's staying power (favorites
   share, average session length), shrunk by the amount of history, and
   scaled by the week's platform drift measured on established games.
3. **Probability.** A game breaks out when its projected 30-day visits
   cover the gap to 100,000; the projection is turned into a probability
   with a normal CDF on the log ratio.
4. **Exact list sizing.** Because wrong picks cost score and empty lists
   win no-breakout weeks, the answer's length is chosen by exact
   expected-score maximisation: every prefix of the ranking is evaluated
   against the breakout distribution of the remaining games (hit subsets
   enumerated), and the best prefix — possibly empty — is returned. A
   week whose established games drift down hard is answered empty.

The constants were fitted on the bounty's 12 public practice snapshots
and validated leave-one-out (mean score 0.71 across the 12, versus 0.03
for ranking by recent growth and 0.05 for ranking by closeness to
100,000 visits); on the practice set the fitted program averages 0.74
and passes the 0.4 bar on 11 of 12 snapshots, including all three
no-breakout weeks with empty lists.

## Files

- `main.py` — the entry point; everything it runs is in this file.
- `LICENSE` — MIT.
