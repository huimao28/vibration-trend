# Vibration trend classifier

Classifies a vibration-amplitude time series into one of five trends:
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data` (rules A/B/C), with an estimated `onset_time` for a
change. Pure Python 3.13 standard library, deterministic (two runs produce
identical bytes).

## Usage

```sh
MAKEFUN_INPUT_DIR=/path/to/in MAKEFUN_OUTPUT_DIR=/path/to/out python3 main.py
```

Each `.in` file holds one UTF-8 JSON line with `timestamps` and `values`
(equal-length arrays); each matching `.out` file holds one JSON line with
`label` and `onset_time` (`null` when there is no change).

## Method

1. Split active vs inactive (low floor) readings by the largest ratio gap
   in the lower 60% of sorted values, with guards so a genuine low-to-high
   step is not mistaken for a floor.
2. Isolated single low readings flanked by active readings count as active
   (rule A); isolated >4x extremes are dropped from baseline estimation.
3. Rules A (<15 active readings) and B (active span <14 days).
4. Robust baseline: midhinge of the first 25 active readings (log space);
   noise-adaptive crossing threshold (max of 1.16x, 2x MAD noise, and a
   trimmed-p75 cycle component), capped at 1.35x.
5. Trailing rolling median (window 9) crossing detection; the onset anchor
   is found by walking back to the last pair of consecutive readings within
   the baseline band (narrow and wide bands both tried). Confirmation
   requires >=6 pre-onset readings spanning >=10 days, an elevated phase
   of >=6 readings spanning >=2.5 days, and >=7 post-onset readings
   spanning >=14 days. When several candidates confirm, the one with the
   latest anchor wins.
6. Shape from the post-onset rolling median (95th-percentile peak, late
   and mid medians): spike if the peak is high but the late level recovered
   toward the pre-baseline, rise if late keeps climbing above mid, else
   step. For a rise, the post-onset log-trend is extrapolated back to the
   pre-baseline to correct the anchor.
7. Rule C: a clear upward departure only at the very end with 2-5 elevated
   active readings after the last baseline reading, and the last active
   timestamp minus the midpoint between the last pre-departure active
   timestamp and the first elevated tail timestamp is < 7 days.
8. Otherwise `no_change`.

## Verification

Passes 8/8 of the kit's public dev examples (label correct, onset within
the checker's bracket tolerance). On a 25-case synthetic suite built to
mimic the kit generator (rises, steps incl. ramps/overshoot/across an
inactive period, spikes, no-change with cycles/gaps/transients, rules
A/B/C) it scores 20/25; the misses are very slow rises (+0.6%/day and
+2%/day with a ±12% cycle) whose onset is hard to localise within ±4 days.
Runtime is well under the 1.2s per-case cap (a few ms on the public
examples; ~0.5s on a 30000-reading input).
