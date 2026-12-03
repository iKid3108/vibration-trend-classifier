import json
import math
import os
from pathlib import Path


def med(a):
    b = sorted(a)
    n = len(b)
    if not n:
        return 0.0
    return b[n // 2] if n & 1 else (b[n // 2 - 1] + b[n // 2]) / 2.0


def mad(a, center=None):
    if not a:
        return 0.0
    c = med(a) if center is None else center
    return med([abs(x - c) for x in a])


def lin_slope(x, y):
    if len(x) < 2:
        return 0.0
    xm = sum(x) / len(x)
    ym = sum(y) / len(y)
    den = sum((u - xm) ** 2 for u in x)
    return 0.0 if den <= 1e-15 else sum((u - xm) * (v - ym) for u, v in zip(x, y)) / den


def active_points(t, v):
    # The brief describes inactive periods as a much lower floor.  Work in log
    # space and split only when a conspicuous multiplicative gap exists.
    z = sorted(math.log(max(x, 1e-300)) for x in v)
    best = (0.0, 0.0)
    for i in range(len(z) - 1):
        gap = z[i + 1] - z[i]
        if gap > best[0]:
            best = (gap, (z[i] + z[i + 1]) / 2.0)
    if best[0] > math.log(1.48) and len(v) >= 12:
        cut = math.exp(best[1])
        # Avoid treating a tiny collection of ordinary low outliers as a mode.
        lo = sum(x < cut for x in v)
        hi = len(v) - lo
        if hi >= 7 and (lo >= 3 and lo / len(v) >= 0.04 or lo >= 1 and best[0] > math.log(10.0)):
            return [(a, b) for a, b in zip(t, v) if b >= cut]
    return list(zip(t, v))


def onset_for(t, v, k):
    if k <= 0:
        return t[0]
    if k >= len(t):
        return t[-1]
    return (t[k - 1] + t[k]) / 2.0


def solve_case(obj):
    t = [float(x) for x in obj["timestamps"]]
    raw = [float(x) for x in obj["values"]]
    pts = active_points(t, raw)
    at = [p[0] for p in pts]
    av = [p[1] for p in pts]
    n = len(av)
    if n < 15 or at[-1] - at[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    lv = [math.log(max(x, 1e-300)) for x in av]
    base = med(lv)
    noise = max(1.4826 * mad(lv), 0.035)

    # A candidate change must leave enough observations and time on both sides.
    candidates = []
    for k in range(6, n - 6):
        if at[k - 1] - at[0] < 10.0 or at[-1] - at[k] < 14.0:
            continue
        left = lv[:k]
        right = lv[k:]
        lm = med(left[-max(6, len(left) // 2):])
        rm = med(right[:max(7, min(len(right), len(right) // 2 + 1))])
        tail = med(right[-max(7, len(right) // 2):])
        pre = med(left[-max(8, len(left) // 2):])
        diff = rm - pre
        # Stable upward displacement: post-transition values remain elevated.
        persistence = tail - pre
        score = diff / noise + 0.35 * persistence / noise
        if diff > max(0.10, 1.5 * noise) and persistence > max(0.08, 0.8 * noise):
            candidates.append((score, "step_stable", k))

    # Sustained growth: compare a robust early baseline with the final third and
    # require a positive late slope rather than a single outlier.
    early = med(lv[:max(6, n // 4)])
    late = med(lv[-max(7, n // 4):])
    slope = lin_slope(at, lv)
    if late - early > max(0.28, 1.2 * noise) and slope > 0.002:
        best = None
        for k in range(6, n - 6):
            if at[k - 1] - at[0] < 10 or at[-1] - at[k] < 14:
                continue
            s1 = lin_slope(at[:k], lv[:k])
            s2 = lin_slope(at[k:], lv[k:])
            jump = med(lv[k:]) - med(lv[max(0, k - max(8, k // 3)):k])
            # A rising segment's onset is the point where the local slope turns up.
            val = (s2 - s1) / noise + 0.4 * jump / noise
            if best is None or val > best[0]:
                best = (val, k)
        if best is not None:
            candidates.append((best[0] + 1.0, "sustained_rise", best[1]))

    # Spike/recovery: a high middle regime that later returns near its prior level.
    for k in range(6, n - 10):
        if at[k - 1] - at[0] < 10 or at[-1] - at[k] < 14:
            continue
        pre = med(lv[max(0, k - 12):k])
        peak_end = min(n - 5, k + max(7, n // 7))
        peak = med(lv[k:peak_end])
        tail = med(lv[-max(7, n // 5):])
        if peak - pre > max(0.28, 1.35 * noise) and peak - tail > max(0.18, 0.9 * noise) and abs(tail - pre) < max(0.25, 2.8 * noise):
            candidates.append(((peak - pre) / noise, "spike_recovery", k))

    if not candidates:
        # Rule C: a very recent, short upward tail is insufficient.
        active_tail = [i for i, x in enumerate(av) if x > med(av) * 1.35]
        if 2 <= len(active_tail) <= 5 and active_tail[0] >= max(0, n - 7):
            mid = (at[active_tail[0] - 1] + at[active_tail[0]]) / 2 if active_tail[0] else at[0]
            if at[-1] - mid < 7:
                return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}

    # A strong recovered excursion is not a permanent step, even when its
    # final level is a little above the initial regime.  Likewise, a clearly
    # rising whole-series trajectory should not be downgraded to a step by a
    # noisy local split.
    spike_candidates = [x for x in candidates if x[1] == "spike_recovery"]
    if spike_candidates:
        chosen = max(spike_candidates, key=lambda x: x[0])
    else:
        sustained = [x for x in candidates if x[1] == "sustained_rise"]
        late_slope = lin_slope(at[-max(10, n // 3):], lv[-max(10, n // 3):])
        if sustained and late - early > max(0.45, 1.2 * noise) and slope > 0.004 and late_slope > 0.004:
            chosen = max(sustained, key=lambda x: x[0])
        else:
            candidates.sort(key=lambda x: x[0], reverse=True)
            chosen = candidates[0]
    _, label, k = chosen
    onset = onset_for(at, av, k)
    if label == "sustained_rise":
        # The slope-break score tends to lead a gradual ramp by one local
        # window.  Move it modestly toward the first sustained elevated run.
        onset = min(at[-1], onset + min(10.0, (at[-1] - at[0]) * 0.10))
    return {"label": label, "onset_time": round(onset, 6)}


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(in_dir.glob("*.in")):
        try:
            result = solve_case(json.loads(p.read_text(encoding="utf-8")))
            (out_dir / (p.stem + ".out")).write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
        except Exception:
            # Produce a valid deterministic answer rather than leaking a traceback.
            (out_dir / (p.stem + ".out")).write_text('{"label":"insufficient_data","onset_time":null}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
