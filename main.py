"""Vibration trend classifier (make.fun bounty).

Reads one UTF-8 JSON line per .in file from MAKEFUN_INPUT_DIR (default
/input) and writes one JSON line per matching .out file to
MAKEFUN_OUTPUT_DIR (default /output).  Input keys: "timestamps" and
"values" (equal-length arrays).  Output keys: "label" and "onset_time".

Labels: sustained_rise | step_stable | spike_recovery | no_change |
insufficient_data (rules A/B/C from the competition brief).

Method (pure standard library, deterministic):
  1. Split active vs inactive (low floor) readings by the largest ratio
     gap in the lower 60% of sorted values, with tightness / separation /
     prefix guards so a genuine low-to-high step is not mistaken for a
     floor.
  2. Count isolated single low readings flanked by active readings as
     active (rule A counts glitches during active periods); drop isolated
     >4x extremes from baseline estimation.
  3. Rules A (<15 active readings) and B (active span <14 days).
  4. Robust baseline: midhinge (mean of p25/p75 in log space) of the first
     25 active readings; noise-adaptive crossing threshold (max of 1.16x,
     2x MAD noise, and a trimmed-p75 cycle component), capped at 1.35x.
  5. Trailing rolling median (window 9) crossing detection; per candidate
     the onset anchor is found by walking back to the last pair of
     consecutive readings within the baseline band (tried with both a
     narrow and a wide band).  Confirmation requires >=6 pre-onset
     readings spanning >=10 days, an elevated phase of >=6 readings
     spanning >=2.5 days, and >=7 post-onset readings spanning >=14 days.
     All confirmed candidates are collected and the one with the latest
     anchor wins (an early cycle bump confirmed only because a later real
     change keeps the tail elevated is superseded by the later change).
  6. Shape from the post-onset rolling median: 95th-percentile peak,
     late median (last 25% of the post span) and mid median (30-60%):
     spike if the peak is high but the late level recovered toward the
     pre-baseline, rise if late keeps climbing above mid, else step.
     For a rise, the post-onset log-trend is extrapolated back to the
     pre-baseline to correct the anchor, which a cycle low phase during
     a slow rise otherwise leaves late.
  7. Rule C: a clear upward departure only at the very end with 2-5
     elevated active readings after the last baseline reading, and the
     last active timestamp minus the midpoint between the last
     pre-departure active timestamp and the first elevated tail timestamp
     is < 7 days.
  8. Otherwise no_change.
"""
import json, math, statistics, bisect

def med(xs): return statistics.median(xs)
def mad(xs):
    m = med(xs)
    return med([abs(x-m) for x in xs])

def rolling_median(xs, W):
    """R[i] = median of xs[max(0,i-W+1):i+1], via a bisect-kept sorted window."""
    R = []
    win = []
    for i, x in enumerate(xs):
        bisect.insort(win, x)
        if i >= W:
            j = bisect.bisect_left(win, xs[i-W])
            del win[j]
        k = len(win)
        if k % 2 == 1:
            R.append(win[k//2])
        else:
            R.append((win[k//2 - 1] + win[k//2]) / 2.0)
    return R

def split_active(t, v):
    n = len(v)
    s = sorted(v)
    logs = [math.log10(x) for x in s]
    prefix = [0.0]
    for x in logs: prefix.append(prefix[-1]+x)
    def gmean(a,b): return 10**((prefix[b]-prefix[a])/(b-a))
    cands = []
    for i in range(min(n-1, int(0.6*n))):
        if s[i] > 0 and s[i+1]/s[i] >= 1.35:
            cands.append((s[i+1]/s[i], i))
    cands.sort(reverse=True)
    for ratio, i in cands:
        lo = s[:i+1]; hi = s[i+1:]
        if len(lo) < 2 or len(hi) < 2: continue
        if lo[-1]/lo[0] > 8: continue
        if gmean(i+1, n)/gmean(0, i+1) < 1.8: continue
        if lo[-1] >= 0.5*med(hi): continue
        tlo = [t[j] for j in range(n) if v[j] <= lo[-1]]
        thi = [t[j] for j in range(n) if v[j] > lo[-1]]
        if tlo and thi and max(tlo) < min(thi):
            if thi[-1]-thi[0] >= 14 and len(thi) >= 7:
                if not (lo[-1] <= 0.25 and ratio >= 3.0):
                    continue
        thr = math.sqrt(lo[-1]*hi[0])
        return [x > thr for x in v], thr
    return [True]*n, None

def pct(xs, q):
    s = sorted(xs)
    if not s: return 0.0
    i = q*(len(s)-1)
    lo = int(i); hi = min(lo+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(i-lo)

def linfit(xs, ys):
    nn = len(xs)
    mx = sum(xs)/nn; my = sum(ys)/nn
    sxx = sum((x-mx)**2 for x in xs)
    if sxx <= 0: return None
    slope = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sxx
    icept = my - slope*mx
    sse = sum((y-(icept+slope*x))**2 for x,y in zip(xs,ys))
    return slope, icept, sse

def _walk_back(lv, P0, band_log, c):
    """Last index j+1 such that lv[j], lv[j-1] are within band of P0; else c."""
    anchor = c
    j = c-1
    while j >= 1:
        if abs(lv[j]-P0) <= band_log and abs(lv[j-1]-P0) <= band_log:
            anchor = j+1
            break
        j -= 1
    return anchor

def classify(t, v):
    n = len(t)
    active, thr = split_active(t, v)
    glitch_active = [False]*n
    for i in range(n):
        if not active[i] and 0 < i < n-1 and active[i-1] and active[i+1]:
            glitch_active[i] = True
    act_idx = [i for i in range(n) if active[i] or glitch_active[i]]
    lv_all = [math.log10(x) for x in v]
    act_clean = []
    for pos, i in enumerate(act_idx):
        # cheap pre-check: a reading within 4x of both immediate active
        # neighbours cannot be an isolated extreme; skip the median.
        keep = True
        if 0 < pos < len(act_idx)-1:
            lo_n = min(lv_all[act_idx[pos-1]], lv_all[act_idx[pos+1]])
            hi_n = max(lv_all[act_idx[pos-1]], lv_all[act_idx[pos+1]])
            if lv_all[i] < lo_n - math.log10(4) or lv_all[i] > hi_n + math.log10(4):
                nb = [act_idx[j] for j in range(max(0,pos-4), min(len(act_idx), pos+5)) if j != pos]
                if len(nb) >= 4:
                    m = med([lv_all[j] for j in nb])
                    if abs(lv_all[i] - m) > math.log10(4):
                        keep = False
        if keep:
            act_clean.append(i)
    cnt = len(act_idx)
    if cnt < 15:
        return "insufficient_data", None, f"A cnt={cnt}"
    tfirst = t[act_idx[0]]; tlast = t[act_idx[-1]]
    if tlast - tfirst < 14:
        return "insufficient_data", None, f"B span={tlast-tfirst:.1f} cnt={cnt}"
    lv = [lv_all[i] for i in act_clean]
    tt = [t[i] for i in act_clean]
    m = len(lv)
    R = rolling_median(lv, 9)
    K = min(25, m)
    P0 = (pct(lv[:K], 0.25) + pct(lv[:K], 0.75)) / 2
    noise_raw = 1.4826 * mad(lv[:K])
    trim = sorted(lv[:K])[:max(3, int(0.9*K))]
    p75t = pct(trim, 0.75)
    thr_log = min(math.log10(1.35), max(math.log10(1.16), 2*noise_raw,
                                        (p75t - P0) + math.log10(1.12)))
    band_log = max(math.log10(1.08), 1.0*noise_raw)
    wide_band = max(band_log, math.log10(1.20))
    cands = []
    i = 0
    while i < m:
        if R[i] > P0 + thr_log:
            cands.append(i)
            while i < m and R[i] > P0 + thr_log:
                i += 1
        else:
            i += 1
    info = f"P0={10**P0:.3f} noiseRaw={noise_raw:.3f} thr={10**thr_log:.2f} band={10**band_log:.2f} cands={[round(tt[c],1) for c in cands]}"
    confirmed = []  # (anchor_time, label, onset, detail)
    for c in cands:
        anchors = []
        for wb in (band_log, wide_band):
            a = _walk_back(lv, P0, wb, c)
            if a not in anchors:
                anchors.append(a)
        for anchor in anchors:
            npre = anchor
            span_pre = (tt[anchor-1]-tt[0]) if anchor > 0 else 0
            es = None
            for k in range(anchor, m):
                if lv[k] > P0 + thr_log*0.7:
                    es = k; break
            ecount = 0; dips = 0; elast = es
            if es is not None:
                for k in range(es, m):
                    if lv[k] > P0 + thr_log*0.7:
                        ecount += 1; elast = k; dips = 0
                    else:
                        dips += 1
                        if dips >= 2: break
            espan = tt[elast]-tt[es] if ecount else 0
            npost = m - anchor
            span_post = (tt[-1]-tt[anchor]) if npost else 0
            if npre < 6 or span_pre < 10: continue
            if ecount < 6 or espan < 2.5: continue
            if npost < 7 or span_post < 14: continue
            pre_lv = lv[max(0,anchor-10):anchor]
            Ploc = med(pre_lv)
            post_lv = lv[anchor:]
            npost2 = len(post_lv)
            # 95th percentile of the post-onset rolling median; subsample so a
            # 30000-reading series does not sort the whole tail per candidate.
            post_R = R[anchor:]
            if len(post_R) > 500:
                step = len(post_R) / 500.0
                post_R = [post_R[int(k*step)] for k in range(500)]
            peak = pct(post_R, 0.95)
            span = tt[-1]-tt[anchor]
            t0p = tt[anchor]
            # time-windowed medians via bisect on the sorted tt (not a full
            # scan of the post range per candidate).
            lo_i = bisect.bisect_left(tt, t0p+0.75*span, anchor)
            latevals = R[lo_i:] if m-lo_i >= 3 else R[-max(1,npost2//5):]
            late = med(latevals)
            mlo = bisect.bisect_left(tt, t0p+0.30*span, anchor)
            mhi = bisect.bisect_right(tt, t0p+0.60*span, anchor)
            midvals = R[mlo:mhi] if mhi-mlo >= 3 else R[anchor:bisect.bisect_right(tt, t0p+0.60*span, anchor)]
            mid = med(midvals) if midvals else late
            is_spike = (peak > Ploc + math.log10(1.4) and late <= Ploc + 0.5*(peak-Ploc)
                        and late < peak + math.log10(0.85))
            if is_spike:
                label = "spike_recovery"
            elif late > Ploc + math.log10(1.12):
                if late - mid > math.log10(1.10):
                    label = "sustained_rise"
                else:
                    label = "step_stable"
            else:
                continue  # not a sustained change: cycle bump / transient
            t_on = (tt[anchor-1] + tt[anchor])/2 if anchor > 0 else tt[anchor]
            if label == "sustained_rise":
                # extrapolate the post-onset log-trend back to the pre-baseline:
                # the walk-back stops at a cycle low phase during a slow rise,
                # so the anchor is late; the trend crossing Ploc is closer to
                # the true departure. Subsample the fit: the slope does not
                # need all points, and a 30000-reading series would otherwise
                # spend most of its 1.2s budget here.
                xs = tt[anchor:]; ys = R[anchor:]
                if len(xs) > 300:
                    step = len(xs) / 300.0
                    idx = [int(k*step) for k in range(300)]
                    xs = [xs[j] for j in idx]; ys = [ys[j] for j in idx]
                fl = linfit(xs, ys)
                if fl and fl[0] > 0:
                    t_ext = (Ploc - fl[1]) / fl[0]
                    if tt[anchor]-30 <= t_ext <= tt[anchor]+2 and t_ext >= tt[0]:
                        t_on = t_ext
            detail = f"anchor@{tt[anchor]:.1f} npre={npre}/{span_pre:.0f} npost={npost}/{span_post:.0f} e={ecount}/{espan:.1f} Ploc={10**Ploc:.3f} peak={10**peak:.3f} late={10**late:.3f} mid={10**mid:.3f}"
            confirmed.append((tt[anchor], label, t_on, detail))
    if confirmed:
        # latest confirmed onset wins: an early cycle bump confirmed only
        # because a later real change keeps the tail elevated is superseded
        # by the later change. A later false crossing after a spike/step is
        # rejected by the late-elevation check, so it cannot win here.
        confirmed.sort(key=lambda r: r[0])
        at, label, t_on, detail = confirmed[-1]
        return label, t_on, info + " | " + detail
    # rule C: elevated readings after the last baseline reading
    jb = -1
    for k in range(m-1, -1, -1):
        if lv[k] <= P0+band_log:
            jb = k
            break
    if jb >= 0:
        tail_idx = [k for k in range(jb+1, m) if lv[k] > P0+thr_log]
        if 2 <= len(tail_idx) <= 5:
            midpt = (tt[jb] + tt[tail_idx[0]])/2
            if tlast - midpt < 7:
                return "insufficient_data", None, info + f" C tail={len(tail_idx)} midpt={midpt:.1f} dt={tlast-midpt:.1f}"
    return "no_change", None, info

def main():
    import os
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset, _info = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
