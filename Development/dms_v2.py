"""Candidate v2: noise-gated, multi-scale, scale-invariant features (evaluated against v1).

Changes from v1 (dms_system.py), all causal and label-free at run time:
  * Noise gate: a causal noise estimate (1.4826 x median over 30 frames of the absolute
    second difference / sqrt 6, insensitive to blinks) blends EAR with its trailing
    5-frame median. The gate opens above the 95th percentile of that estimate on the
    development drivers' EAR (fitted per outer fold, never on the test driver).
  * Three tiers per frame: < 30 frames since reset -> 4-feature fallback; 30-179 ->
    30 raw EAR values (as v1); >= 180 -> 30 raw values + 19 multi-scale features over
    trailing 60/120/180 frames (spread, IQR, coefficient of variation, mean |delta|,
    EAR relative to the trailing 90th percentile, low-EAR share, trend). Long features
    exist only once their full window does, so window fill never encodes elapsed time.
  * Training augmentation: one noisy copy (sigma 0.015) of each training driver;
    validation folds are always clean and never contain noisy copies.
Threshold tuning, population reference, calibrator, adaptation selection, alarm logic
and the predict-then-update order are those of v1.

Pre-registered decision (written before any held-out replay): adopt v2 only if, over the
12 development inner validations, mean macro F1 is higher, mean FPR is not higher, and
development cold-start detections within 2 s are not fewer than v1.

Run: .\\.python311\\tools\\python.exe Development/dms_v2.py [--output DIR]
"""
import argparse
import json
import math
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import f1_score, recall_score
from threadpoolctl import threadpool_limits

from check_environment import make_baselines
from dms_system import (FORCED, SCALES, SETTINGS, UNCERTAIN, Corpus, choose, rates, replay, uncertainty)
from scenarios import build as build_v1
from score_replay import metrics, read_csv, score
from train_baselines import RESULTS, THRESHOLDS, write_rows

SEED = 2026
LONG = 180
AUG_SIGMA = 0.015
GATE_QUANTILE = 0.95
NOISE_LEVELS = (0.01, 0.02, 0.04)
# 19 long-window statistics; True = scales linearly with EAR (multiplied by the calibration scale).
STAT_NAMES = ["s60", "s120", "s180", "iqr60", "iqr120", "iqr180", "cv60", "cv120", "cv180", "ad15", "ad60",
              "ad120", "rel_ear", "rel_m15", "rel_drop", "trend", "plow60", "plow120", "spread80"]
STAT_SCALES = [True, True, True, True, True, True, False, False, False, True, True, True, False, False, True,
               True, False, False, True]
LONG_SCALE_MASK = np.array([True] * 30 + STAT_SCALES)


def noise_sigma(e):
    m = len(e)
    d2 = np.full(m, np.nan)
    if m > 2:
        d2[2:] = np.abs(e[2:] - 2 * e[1:-1] + e[:-2]) / math.sqrt(6)
    win = sliding_window_view(np.r_[np.full(29, np.nan), d2], 30)
    count = np.sum(~np.isnan(win), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
    return np.where(count >= 5, 1.4826 * np.nan_to_num(med), 0.0)


def segment_features(raw, lo):
    """Causal features for one continuous segment (history starts at its first frame)."""
    m = len(raw)
    sigma = noise_sigma(raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med5 = np.nanmedian(sliding_window_view(np.r_[np.full(4, np.nan), raw], 5), axis=1)
    gate = np.clip((sigma - lo) / (0.5 * lo), 0, 1) if lo > 0 else np.zeros(m)
    e = (1 - gate) * raw + gate * med5
    cs = np.r_[0.0, np.cumsum(e)]
    k = np.arange(1, m + 1)
    x = np.zeros((m, 4))
    x[:, 0] = e
    x[1:, 1] = e[1:] - e[:-1]
    for col, span in ((2, 5), (3, 15)):
        start = np.maximum(0, k - span)
        x[:, col] = (cs[k] - cs[start]) / (k - start)
    w = np.full((m, 30), np.nan)
    if m >= 30:
        w[29:] = sliding_window_view(e, 30)
    L = np.full((m, 30 + len(STAT_NAMES)), np.nan)
    if m >= LONG:
        sw = sliding_window_view(e, LONG)                     # row r ends at frame r + 179
        i = np.arange(LONG - 1, m)
        w120, w60 = sw[:, -120:], sw[:, -60:]
        q = {n: np.percentile(win, [10, 25, 75, 90], axis=1) for n, win in (("60", w60), ("120", w120), ("180", sw))}
        s = {n: win.std(axis=1) for n, win in (("60", w60), ("120", w120), ("180", sw))}
        mu = {n: win.mean(axis=1) for n, win in (("60", w60), ("120", w120), ("180", sw))}
        cd = np.r_[0.0, np.cumsum(np.abs(np.diff(e)))]       # cd[i] = sum of |delta| up to frame i
        ad = {span: (cd[i] - cd[i - span]) / span for span in (15, 60, 120)}
        q90 = q["120"][3]
        m15 = (cs[i + 1] - cs[i - 14]) / 15
        denom = np.maximum(q90, 0.05)
        stats = [s["60"], s["120"], s["180"], q["60"][2] - q["60"][1], q["120"][2] - q["120"][1], q["180"][2] - q["180"][1],
                 s["60"] / np.maximum(mu["60"], 0.05), s["120"] / np.maximum(mu["120"], 0.05), s["180"] / np.maximum(mu["180"], 0.05),
                 ad[15], ad[60], ad[120], e[i] / denom, m15 / denom, q90 - m15, m15 - mu["120"],
                 (w60 < 0.85 * q90[:, None]).mean(axis=1), (w120 < 0.85 * q90[:, None]).mean(axis=1), q90 - q["120"][0]]
        L[LONG - 1:] = np.column_stack([sw[:, -30:], *stats])
    return x, w, L, gate


def build_v2(ear, new, gap, lo):
    new = np.asarray(new, bool)
    reset = new | np.asarray(gap, bool)
    n = len(ear)
    x, w = np.zeros((n, 4)), np.full((n, 30), np.nan)
    L, gate = np.full((n, LONG_SCALE_MASK.size), np.nan), np.zeros(n)
    starts = np.flatnonzero(reset)
    for a, b in zip(starts, np.r_[starts[1:], n]):
        x[a:b], w[a:b], L[a:b], gate[a:b] = segment_features(np.asarray(ear[a:b], float), lo)
    ready = np.isfinite(w[:, 0])
    ready180 = np.isfinite(L[:, 0])
    stat = np.full(n, np.nan)
    stat[ready] = np.percentile(w[ready], 80, axis=1)
    tier = np.where(ready180, 2, np.where(ready, 1, 0))
    return SimpleNamespace(x=x, w=w, L=L, ready=ready, ready180=ready180, stat=stat, new=new, reset=reset,
                           tier=tier, gate=gate)


def dev_noise_level(corpus, drivers):
    values = []
    for d in drivers:
        idx = np.flatnonzero(corpus.drivers == d)
        reset = corpus.reset[idx]
        ear = corpus.x[idx, 0]
        starts = np.flatnonzero(reset)
        for a, b in zip(starts, np.r_[starts[1:], len(idx)]):
            values.append(noise_sigma(ear[a:b])[29:])
    return float(np.quantile(np.concatenate(values), GATE_QUANTILE))


class Models:
    def __init__(self, fallback, window, long_):
        self.fallback, self.window, self.long = fallback, window, long_

    def tables(self, st, scales=SCALES, spread=False, scale_of_frame=None):
        n = len(st.new)
        probs = np.full((len(scales), n), np.nan)
        for k, s in enumerate(scales):
            for model, data, mask, vec in self._parts(st, s):
                if mask.any():
                    probs[k, mask] = model.predict_proba(data[mask] * vec)[:, 1]
        return probs

    def _parts(self, st, s):
        return ((self.fallback, st.x, st.tier == 0, s), (self.window, st.w, st.tier == 1, s),
                (self.long, st.L, st.tier == 2, np.where(LONG_SCALE_MASK, s, 1.0)))

    def spreads(self, st, scale_per_frame):
        out = np.zeros(len(st.new))
        for s in np.unique(scale_per_frame):
            for model, data, mask, vec in self._parts(st, s):
                m = mask & (scale_per_frame == s)
                if not m.any():
                    continue
                inputs = data[m] * vec
                total, square = np.zeros(m.sum()), np.zeros(m.sum())
                for tree in model.estimators_:
                    p = tree.predict_proba(inputs)[:, 1]
                    total += p
                    square += p * p
                nt = len(model.estimators_)
                out[m] = np.sqrt(np.maximum(square / nt - (total / nt) ** 2, 0))
        return out


def fit_models(streams):
    """streams: list of feature namespaces with .y; returns fitted tier models."""
    X = np.vstack([s.x for s in streams])
    W = np.vstack([s.w for s in streams])
    Lg = np.vstack([s.L for s in streams])
    y = np.concatenate([s.y for s in streams])
    r30 = np.concatenate([s.ready for s in streams])
    r180 = np.concatenate([s.ready180 for s in streams])
    fb = make_baselines()["forest"].fit(X, y)
    win = make_baselines()["forest"].fit(W[r30], y[r30])
    lg = make_baselines()["forest"].fit(Lg[r180], y[r180])
    return Models(fb, win, lg)


def tune_tiers(val_sets):
    """val_sets: list of (stream, models) on clean validation drivers. Same rule as train_baselines.tune."""
    chosen = {}
    for tier, (attr, mask_attr) in enumerate((("x", None), ("w", "ready"), ("L", "ready180"))):
        preds = []
        for st, mdl in val_sets:
            model = (mdl.fallback, mdl.window, mdl.long)[tier]
            mask = np.ones(len(st.y), bool) if mask_attr is None else getattr(st, mask_attr)
            preds.append((st.y[mask], model.predict_proba(getattr(st, attr)[mask])[:, 1]))
        scores = []
        for thr in THRESHOLDS:
            f1s = [f1_score(t, p >= thr, average="macro") for t, p in preds]
            recs = [recall_score(t, p >= thr) for t, p in preds]
            scores.append((float(np.mean(f1s)), float(np.mean(recs)), -abs(thr - 0.5), thr))
        chosen[tier] = max(scores)[3]
    return chosen


def frame_thresholds(st, thr):
    return np.select([st.tier == 2, st.tier == 1], [thr[2], thr[1]], thr[0])


def two_frame(st, probs, thr, prior=1.0, bound=0.0, rate=0.0, gated=True):
    idx = np.arange(len(st.new))
    return replay(st, idx, probs, frame_thresholds(st, thr), prior, bound, rate, gated=gated)


def eligible_mean(st, probs1, thr):
    idx = np.arange(len(st.new))
    return Corpus.eligible_statistics(st, idx, probs1, frame_thresholds(st, thr))


def drowsy_runs_arr(y, reset, min_len=30):
    runs, start = [], None
    for i in range(len(y)):
        cont = start is not None and y[i] == 1 and not reset[i]
        if y[i] == 1 and not cont:
            if start is not None and i - start >= min_len:
                runs.append((start, i))
            start = i
        elif y[i] != 1 and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(y) - start >= min_len:
        runs.append((start, len(y)))
    return runs


def timely_cold_starts(ear, y, reset, predict):
    """Cold start at each drowsy run; count runs warned within 60 frames (2 s)."""
    hits = total = 0
    for a, b in drowsy_runs_arr(y, reset):
        warn = predict(ear[a:b])
        total += 1
        on = np.flatnonzero(warn[:60])
        hits += int(len(on) > 0)
    return hits, total


def run(out):
    corpus = Corpus()
    raw_thr = {r["driver"]: float(r["threshold"]) for r in read_csv(RESULTS / "EAR_Window_30/comparison.csv") if r["variant"] == "raw30"}
    warm_thr = {r["driver"]: float(r["forest_threshold"]) for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    from baseline_inputs import driver_splits
    drivers_all = sorted(set(corpus.drivers))

    def stream_v2(d, lo, noise=None, rng=None):
        idx = np.flatnonzero(corpus.drivers == d)
        ear = corpus.x[idx, 0].copy()
        if noise:
            ear = np.clip(ear + rng.normal(0, noise, len(ear)), 0.01, None)
        new = corpus.new[idx]
        st = build_v2(ear, new, corpus.reset[idx] & ~new, lo)
        st.y = corpus.y[idx]
        st.ear = ear
        return st

    dev_rows, fold_info, decisions_inputs = [], [], []
    held_payload = []
    for fold, dev, test, inner in driver_splits(corpus.drivers):
        t0 = time.perf_counter()
        lo = dev_noise_level(corpus, dev)
        rng = np.random.default_rng(SEED + int(fold))
        clean = {d: stream_v2(d, lo) for d in dev}
        noisy = {d: stream_v2(d, lo, AUG_SIGMA, rng) for d in dev}
        # ---- inner loop: v2 models, v1 models, threshold tuning ----
        inner_v2, inner_v1 = [], []
        for train, val in inner:
            mdl = fit_models([clean[d] for d in train] + [noisy[d] for d in train])
            inner_v2.append((train, val, mdl))
            w1, f1 = corpus.fit(train)
            inner_v1.append((train, val, w1, f1))
        thr = tune_tiers([(clean[val], mdl) for _, val, mdl in inner_v2])
        v1_thr = {"window": raw_thr[test], "fallback": warm_thr[test]}
        # ---- development comparison (fixed arm, two-frame alarm) ----
        prior_values = []
        dev_scores = {s: [] for s in SETTINGS}
        for (train, val, mdl), (_, _, w1, f1) in zip(inner_v2, inner_v1):
            st = clean[val]
            probs = mdl.tables(st)
            prior_values += eligible_mean(st, probs[SCALES.index(1.0)], thr)
            rec = two_frame(st, probs, thr)
            m2 = metrics([(int(t), r["warning"], float(r["probability"])) for t, r in zip(st.y, rec)])
            idx = np.flatnonzero(corpus.drivers == val)
            p1 = np.full((len(SCALES), len(idx)), np.nan)
            p1[SCALES.index(1.0)] = corpus.tables(idx, w1, f1, scales=[1.0])[0][0]
            thr1 = np.where(corpus.ready[idx], v1_thr["window"], v1_thr["fallback"])
            rec1 = replay(corpus, idx, p1, thr1, 1.0, 0.0, 0.0)
            m1 = metrics([(int(t), r["warning"], float(r["probability"])) for t, r in zip(corpus.y[idx], rec1)])
            # cold starts on the development validation driver
            def pred_v2(e, mdl=mdl):
                s2 = build_v2(e, np.r_[True, np.zeros(len(e) - 1, bool)], np.zeros(len(e), bool), lo)
                pr = np.full((len(SCALES), len(e)), np.nan)
                pr[SCALES.index(1.0)] = mdl.tables(s2, scales=[1.0])[0]
                return np.array([r["warning"] for r in two_frame(s2, pr, thr)])

            def pred_v1(e, w1=w1, f1=f1):
                s1 = build_v1(e, np.r_[True, np.zeros(len(e) - 1, bool)], np.zeros(len(e), bool))
                ii = np.arange(len(e))
                pr = np.full((len(SCALES), len(e)), np.nan)
                pr[SCALES.index(1.0)] = Corpus.tables(s1, ii, w1, f1, scales=[1.0])[0][0]
                t1 = np.where(s1.ready, v1_thr["window"], v1_thr["fallback"])
                return np.array([r["warning"] for r in replay(s1, ii, pr, t1, 1.0, 0.0, 0.0)])

            c2 = timely_cold_starts(st.ear, st.y, st.reset, pred_v2)
            c1 = timely_cold_starts(corpus.x[idx, 0], corpus.y[idx], corpus.reset[idx], pred_v1)
            dev_rows.append(dict(fold=fold, held_out=test, validation=val, v1_macro_f1=m1["macro_f1"], v2_macro_f1=m2["macro_f1"],
                                 v1_fpr=m1["fpr"], v2_fpr=m2["fpr"], v1_recall=m1["recall"], v2_recall=m2["recall"],
                                 v1_auroc=m1["auroc"], v2_auroc=m2["auroc"], v1_cold_2s=c1[0], v2_cold_2s=c2[0], cold_runs=c2[1]))
            # adaptation candidates (prior from cross-fitting inside the training pair, as in v1)
            vals = []
            for held in train:
                other = [d for d in train if d != held]
                mm = fit_models([clean[d] for d in other] + [noisy[d] for d in other])
                vals += eligible_mean(clean[held], mm.tables(clean[held], scales=[1.0])[0], thr)
            inner_prior = float(np.mean(vals))
            for bound, rate in SETTINGS:
                r = two_frame(st, probs, thr, inner_prior, bound, rate)
                dev_scores[bound, rate].append(rates(st.y, [x["warning"] for x in r], st.reset))
            print(f"  fold {fold} val {val}: v1 mF1 {m1['macro_f1']:.4f} fpr {m1['fpr']:.4f} | v2 mF1 {m2['macro_f1']:.4f} "
                  f"fpr {m2['fpr']:.4f} | cold 2s v1 {c1[0]} v2 {c2[0]} of {c2[1]}", flush=True)
        means = {s: {k: float(np.mean([v[k] for v in vs])) for k in vs[0]} for s, vs in dev_scores.items()}
        setting = choose(means)
        prior = float(np.mean(prior_values))
        final = fit_models([clean[d] for d in dev] + [noisy[d] for d in dev])
        fold_info.append(dict(fold=fold, held_out=test, noise_gate_level=lo, thr_fallback=thr[0], thr_window=thr[1],
                              thr_long=thr[2], prior=prior, bound=setting[0], rate=setting[1], seconds=time.perf_counter() - t0))
        held_payload.append((fold, dev, test, lo, thr, prior, setting, final))
        print(f"fold {fold} ({test}): lo {lo:.5f} thr {thr} prior {prior:.4f} setting {setting} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---- pre-registered decision on development data only ----
    v1f = np.mean([r["v1_macro_f1"] for r in dev_rows]); v2f = np.mean([r["v2_macro_f1"] for r in dev_rows])
    v1p = np.mean([r["v1_fpr"] for r in dev_rows]); v2p = np.mean([r["v2_fpr"] for r in dev_rows])
    c1 = sum(r["v1_cold_2s"] for r in dev_rows); c2 = sum(r["v2_cold_2s"] for r in dev_rows)
    decision = dict(rule="adopt v2 iff dev mean macro F1 higher AND dev mean FPR not higher AND dev cold-start 2 s detections not fewer",
                    dev_macro_f1=dict(v1=v1f, v2=v2f), dev_fpr=dict(v1=v1p, v2=v2p),
                    dev_recall=dict(v1=float(np.mean([r["v1_recall"] for r in dev_rows])), v2=float(np.mean([r["v2_recall"] for r in dev_rows]))),
                    dev_auroc=dict(v1=float(np.mean([r["v1_auroc"] for r in dev_rows])), v2=float(np.mean([r["v2_auroc"] for r in dev_rows]))),
                    dev_cold_start_2s=dict(v1=int(c1), v2=int(c2), runs=int(sum(r["cold_runs"] for r in dev_rows))),
                    adopt=bool(v2f > v1f and v2p <= v1p and c2 >= c1), decided_before_heldout=True)
    write_rows(out / "development_comparison.csv", dev_rows)
    (out / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print("DECISION:", json.dumps(decision), flush=True)

    # ---- held-out replay (reported regardless of the decision) ----
    (out / "models").mkdir()
    fixed_rows, adaptive_rows, forced_rows, scen_rows = [], [], [], []
    for fold, dev, test, lo, thr, prior, setting, final in held_payload:
        st = stream_v2(test, lo)
        probs = final.tables(st)
        idx_test = np.flatnonzero(corpus.drivers == test)
        arms = {"fixed": two_frame(st, probs, thr, prior, 0.0, 0.0), "selected": two_frame(st, probs, thr, prior, *setting),
                "forced_on": two_frame(st, probs, thr, prior, *FORCED)}
        for name, rec in arms.items():
            sp = final.spreads(st, np.array([r["scale"] for r in rec]))
            for r, s_, ready in zip(rec, sp, st.ready):
                r["uncertainty"] = uncertainty(r["probability"], r["threshold"], s_, ready)
                r["uncertain"] = int(r["uncertainty"] >= UNCERTAIN)
        for i, f, a, o, tier in zip(idx_test, arms["fixed"], arms["selected"], arms["forced_on"], st.tier):
            fixed_rows.append(dict(row_id=int(i) + 1, fold=fold, probability=f["probability"], warning=f["warning"],
                                   uncertainty=f["uncertainty"], uncertain=f["uncertain"], tier=int(tier)))
            adaptive_rows.append(dict(row_id=int(i) + 1, fold=fold, **a, tier=int(tier)))
            forced_rows.append(dict(row_id=int(i) + 1, fold=fold, **o, tier=int(tier)))
        joblib.dump(dict(fallback=final.fallback, window=final.window, long=final.long, noise_gate_level=lo, thresholds=thr,
                         prior=prior, bound=setting[0], rate=setting[1], development=dev, held_out=test),
                    out / "models" / f"fold_{fold}.joblib", compress=3)
        # D07 noise and D02 cold starts on the held-out driver, v1 (Final models) vs v2, identical noisy input
        b1 = joblib.load(RESULTS / "Final" / "models" / f"fold_{fold}.joblib")
        rng = np.random.default_rng(SEED + 1000 + int(fold))
        ear0 = corpus.x[idx_test, 0]
        new0 = corpus.new[idx_test]
        gap0 = corpus.reset[idx_test] & ~new0
        y0 = corpus.y[idx_test]
        for sigma in (0.0, *NOISE_LEVELS):
            ear = ear0 if sigma == 0 else np.clip(ear0 + rng.normal(0, sigma, len(ear0)), 0.01, None)
            s2 = build_v2(ear, new0, gap0, lo)
            p2 = np.full((len(SCALES), len(ear)), np.nan)
            p2[SCALES.index(1.0)] = final.tables(s2, scales=[1.0])[0]
            w2 = np.array([r["warning"] for r in two_frame(s2, p2, thr)])
            s1 = build_v1(ear, new0, gap0)
            ii = np.arange(len(ear))
            p1 = np.full((len(SCALES), len(ear)), np.nan)
            p1[SCALES.index(1.0)] = Corpus.tables(s1, ii, b1["window_model"], b1["fallback_model"], scales=[1.0])[0][0]
            t1 = np.where(s1.ready, b1["window_threshold"], b1["fallback_threshold"])
            w1 = np.array([r["warning"] for r in replay(s1, ii, p1, t1, 1.0, 0.0, 0.0)])
            for name, warn, pr in (("v1", w1, p1[SCALES.index(1.0)]), ("v2", w2, p2[SCALES.index(1.0)])):
                m = metrics([(int(t), int(w), float(p)) for t, w, p in zip(y0, warn, pr)])
                scen_rows.append(dict(fold=fold, held_out=test, scenario="D07_noise" if sigma else "D01_clean", sigma=sigma,
                                      version=name, recall=m["recall"], fpr=m["fpr"], macro_f1=m["macro_f1"], auroc=m["auroc"],
                                      gate_share=float((s2.gate > 0.5).mean()) if name == "v2" else None))
        print(f"held-out fold {fold} ({test}) done", flush=True)

    for rows, name in ((fixed_rows, "fixed"), (adaptive_rows, "adaptive"), (forced_rows, "forced_on")):
        rows.sort(key=lambda r: r["row_id"])
        write_rows(out / f"{name}_predictions.csv", rows)
    write_rows(out / "fold_settings.csv", fold_info)
    write_rows(out / "noise_scenarios.csv", scen_rows)
    for name, path in (("comparison_v1_vs_v2_fixed.json", (RESULTS / "Final" / "fixed_predictions.csv", out / "fixed_predictions.csv")),
                       ("comparison.json", (out / "fixed_predictions.csv", out / "adaptive_predictions.csv")),
                       ("comparison_forced_on.json", (out / "fixed_predictions.csv", out / "forced_on_predictions.csv"))):
        (out / name).write_text(json.dumps(score(*path), indent=2, allow_nan=False), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(dict(seed=SEED, long=LONG, aug_sigma=AUG_SIGMA, gate_quantile=GATE_QUANTILE,
                                                     stats=STAT_NAMES, noise_levels=NOISE_LEVELS, settings=SETTINGS, forced=FORCED),
                                                indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=RESULTS / "Final_v2")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        run(stage)
        stage.rename(dest)
