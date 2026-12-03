"""DMS-01 online driver monitor with bounded, gated self-calibration.

Every frame is handled in the same order: build causal inputs, predict with the
state held before this frame, issue the warning, then decide whether the personal
reference may update for the next frame. Labels never enter the online loop.

Model:  Random Forest on the last 30 raw EAR values; a 4-feature forest covers the
        first 29 frames of a recording or after a gap. A warning needs two
        consecutive scores at or above the fold threshold and clears below it.
Calibration: a personal open-eye level (80th percentile of the 30-frame window)
        is tracked with an exponential update and converted into an input scale
        prior / reference, bounded to 1 +/- bound and quantised to 0.025. The
        scale rescales the model inputs toward the training population, which
        compensates for individual eye size without touching the decision rule.
Safety: the reference starts at the training population value (no alert-start
        assumption); updates require five consecutive confidently alert frames
        and pause during warnings, near-threshold scores, warm-up, gaps and
        sustained risk; if the adapted system issues fewer than half of the base
        model's warnings over 30 s, it rolls back to the population state.

Run:  .\\.python311\\tools\\python.exe Development/dms_system.py [--output DIR]
"""
import argparse
import json
import math
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from score_replay import read_csv, score
from train_baselines import RESULTS, write_rows

WINDOW = 30
STEP = 0.025                      # scale quantum
SCALES = [round(1 + j * STEP, 3) for j in range(-6, 7)]   # 0.85 ... 1.15
# (bound, rate) candidates; (0, 0) is adaptation OFF. Fixed before any replay.
SETTINGS = [(0.0, 0.0)] + [(b, a) for b in (0.05, 0.10, 0.15) for a in (0.005, 0.02)]
STREAK = 5                        # consecutive eligible frames before an update
GATE_MARGIN = 0.10                # base score must sit this far below threshold
HORIZON = 900                     # 30 s at the nominal 30 fps
RISK_SHARE = 0.5                  # pause if base warnings cover half the horizon
ROLLBACK_MIN = 30                 # base warning frames needed to judge suppression
ROLLBACK_RATIO = 0.5              # adapted / base warning frames below this -> rollback
UNCERTAIN = 0.6                   # uncertainty score at which the state is "uncertain"
# Pre-specified comparison arm for the ON/OFF scenario (D11) and unsafe-adaptation
# analysis: the most conservative active candidate, fixed before any test replay.
FORCED = (0.05, 0.005)


class Confirmer:
    """Two consecutive scores at or above threshold raise; one below clears."""

    def __init__(self, count=2):
        self.count = count
        self.reset()

    def reset(self):
        self.on, self.run = False, 0

    def step(self, margin):
        if self.on:
            self.on = margin >= 0
        else:
            self.run = self.run + 1 if margin >= 0 else 0
            if self.run >= self.count:
                self.on, self.run = True, 0
        return self.on


class SafeCalibrator:
    """Personal open-eye reference with gating, bounds and rollback.

    gated=False is an ablation only: the same bound, rate and prior, but the reference
    updates on every frame with a full window (no streak, margin, warning, sustained-risk
    or rollback checks). It never receives labels either.
    """

    def __init__(self, prior, bound, rate, gated=True):
        self.prior, self.bound, self.rate = float(prior), float(bound), float(rate)
        self.gated = bool(gated)
        self.new_recording()

    def new_recording(self):
        self.reference = self.prior
        self.streak = self.updates = self.rollbacks = self.cooldown = 0
        self.base_hist, self.adapt_hist = deque(), deque()
        self.base_sum = self.adapt_sum = 0

    @property
    def enabled(self):
        return self.bound > 0

    def scale(self):
        if not self.enabled:
            return 1.0
        raw = min(1 + self.bound, max(1 - self.bound, self.prior / self.reference))
        return round(1 + round((raw - 1) / STEP) * STEP, 3)

    def _remember(self, base_warn, warn):
        self.base_hist.append(base_warn)
        self.adapt_hist.append(warn)
        self.base_sum += base_warn
        self.adapt_sum += warn
        if len(self.base_hist) > HORIZON:
            self.base_sum -= self.base_hist.popleft()
            self.adapt_sum -= self.adapt_hist.popleft()

    def after_frame(self, ready, base_prob, threshold, base_warn, warn, statistic):
        """Decide the update for the next frame. Returns (status, reason)."""
        self._remember(int(base_warn), int(warn))
        if not self.enabled:
            return "off", "adaptation disabled"
        if not self.gated:
            if not ready:
                return "paused", "warm-up or gap"
            return self._update(statistic)
        if self.cooldown:
            self.cooldown -= 1
            self.streak = 0
            return "paused", "rollback cooldown"
        if self.base_sum >= ROLLBACK_MIN and self.adapt_sum < ROLLBACK_RATIO * self.base_sum:
            # Adaptation is silencing the population model: restore the safe state.
            self.reference = self.prior
            self.rollbacks += 1
            self.cooldown = HORIZON
            self.streak = 0
            self.adapt_hist = deque(self.base_hist)
            self.adapt_sum = self.base_sum
            return "rolled_back", "adapted warnings fell below half of base warnings"
        if not ready:
            self.streak = 0
            return "paused", "warm-up or gap"
        if len(self.base_hist) >= WINDOW and self.base_sum > RISK_SHARE * len(self.base_hist):
            self.streak = 0
            return "paused", "sustained risk"
        if warn or base_warn:
            self.streak = 0
            return "paused", "warning active"
        if base_prob >= threshold - GATE_MARGIN:
            self.streak = 0
            return "paused", "score near threshold"
        self.streak += 1
        if self.streak < STREAK:
            return "paused", "awaiting stable alert evidence"
        return self._update(statistic)

    def _update(self, statistic):
        self.reference += self.rate * (statistic - self.reference)
        self.updates += 1
        raw = self.prior / self.reference
        if raw >= 1 + self.bound or raw <= 1 - self.bound:
            return "limited", "reference updated, scale at bound"
        return "active", "reference updated"


def uncertainty(prob, threshold, spread, ready):
    """0-1 score from threshold proximity, tree disagreement and data quality."""
    near = 1 - min(abs(prob - threshold) / 0.25, 1.0)
    value = 0.5 * near + 0.5 * min(spread / 0.4, 1.0)
    if not ready:
        value = min(1.0, value + 0.2)
    return value


@dataclass
class FrameOutput:
    probability: float
    base_probability: float
    threshold: float
    warning: int
    base_warning: int
    uncertainty: float
    uncertain: int
    model: str
    scale: float
    reference: float
    updates: int
    rollbacks: int
    adaptation_status: str
    reason: str
    latency_ms: float
    adaptation_ms: float = 0.0


class DriverMonitor:
    """Frame-by-frame monitor used by the demo and the stream equivalence check."""

    def __init__(self, window_model, fallback_model, window_threshold, fallback_threshold,
                 prior, bound, rate):
        self.window_model, self.fallback_model = window_model, fallback_model
        for model in (window_model, fallback_model):
            model.set_params(n_jobs=1)
        self.window_threshold, self.fallback_threshold = window_threshold, fallback_threshold
        self.calibrator = SafeCalibrator(prior, bound, rate)
        self.alarm, self.base_alarm = Confirmer(), Confirmer()
        self.history = deque(maxlen=WINDOW)

    @classmethod
    def from_bundle(cls, path, adaptive=True, setting=None):
        """Selected setting by default; adaptive=False gives OFF; setting=(bound, rate) overrides."""
        b = joblib.load(path)
        bound, rate = (b["bound"], b["rate"]) if adaptive else (0.0, 0.0)
        if setting is not None:
            bound, rate = setting
        return cls(b["window_model"], b["fallback_model"], b["window_threshold"],
                   b["fallback_threshold"], b["prior"], bound, rate)

    def _restart(self):
        self.history.clear()
        self.alarm.reset()
        self.base_alarm.reset()

    @staticmethod
    def _spread(model, inputs):
        trees = np.array([t.predict_proba(inputs)[0, 1] for t in model.estimators_])
        return float(trees.std())

    def step(self, ear, new_recording=False, gap=False):
        start = time.perf_counter()
        cal = self.calibrator
        if new_recording:
            cal.new_recording()
        if new_recording or gap:
            self._restart()
        if ear is None or not math.isfinite(ear) or ear <= 0:
            # Invalid observation: hold the warning, restart windows for the next frame.
            held = int(self.alarm.on)
            self._restart()
            return FrameOutput(math.nan, math.nan, math.nan, held, held, 1.0, 1, "none",
                               cal.scale(), cal.reference, cal.updates, cal.rollbacks,
                               "paused", "invalid observation",
                               1000 * (time.perf_counter() - start))
        previous = self.history[-1] if self.history else None
        self.history.append(float(ear))
        values = list(self.history)
        ready = len(values) == WINDOW
        scale = cal.scale()
        if ready:
            base = np.array([values])
            model, threshold, name = self.window_model, self.window_threshold, "window30"
            statistic = float(np.percentile(base[0], 80))
        else:
            short, long_ = values[-5:], values[-15:]
            delta = ear - previous if previous is not None else 0.0
            base = np.array([[ear, delta, sum(short) / len(short), sum(long_) / len(long_)]])
            model, threshold, name = self.fallback_model, self.fallback_threshold, "fallback4"
            statistic = math.nan
        base_prob = float(model.predict_proba(base)[0, 1])
        scaled = base * scale
        prob = base_prob if scale == 1.0 else float(model.predict_proba(scaled)[0, 1])
        spread = self._spread(model, scaled)
        base_warn = int(self.base_alarm.step(base_prob - threshold))
        warn = int(self.alarm.step(prob - threshold))
        unc = uncertainty(prob, threshold, spread, ready)
        adapt_start = time.perf_counter()
        status, reason = cal.after_frame(ready, base_prob, threshold, base_warn, warn, statistic)
        end = time.perf_counter()
        return FrameOutput(prob, base_prob, threshold, warn, base_warn, unc, int(unc >= UNCERTAIN),
                           name, scale, cal.reference, cal.updates, cal.rollbacks, status, reason,
                           1000 * (end - start), 1000 * (end - adapt_start))


# ----------------------------------------------------------------------------
# Batch replay. Scores for every quantised scale are precomputed, then the same
# Confirmer / SafeCalibrator objects run frame by frame, so the result equals the
# streaming monitor (checked by verify_stream).
# ----------------------------------------------------------------------------

class Corpus:
    def __init__(self):
        features, labels, drivers, _ = load_inputs()
        self.x = np.asarray(features)
        self.y = np.asarray(labels)
        self.drivers = np.asarray(drivers)
        self.w = make_windows(self.x[:, 0])
        self.ready = np.isfinite(self.w[:, 0])
        self.stat = np.full(len(self.y), np.nan)
        self.stat[self.ready] = np.percentile(self.w[self.ready], 80, axis=1)
        meta = list(read_csv(DATA / "frame_index.csv"))
        self.seq = np.array([int(r["sequence_id"]) for r in meta])
        self.frame = np.array([int(r["frame"]) for r in meta])
        self.new = np.r_[True, np.diff(self.seq) != 0]
        self.reset = self.new | np.r_[False, np.diff(self.frame) != 1]

    def fit(self, train_drivers):
        tr = np.isin(self.drivers, train_drivers)
        window = make_baselines()["forest"].fit(self.w[tr & self.ready], self.y[tr & self.ready])
        fallback = make_baselines()["forest"].fit(self.x[tr], self.y[tr])
        return window, fallback

    def eligible_statistics(self, idx, prob, thr):
        """Open-eye statistics on frames that the online gate would accept (no labels).

        Uses a calibrator whose reference never moves, so the scale stays 1 and the
        accepted frames are exactly those where an update would occur online.
        """
        cal, alarm = SafeCalibrator(1.0, 2 * STEP, 0.0), Confirmer()
        keep = []
        for j, i in enumerate(idx):
            if self.new[i]:
                cal.new_recording()
            if self.reset[i]:
                alarm.reset()
            warn = int(alarm.step(prob[j] - thr[j]))
            status, _ = cal.after_frame(self.ready[i], prob[j], thr[j], warn, warn, self.stat[i])
            if status in ("active", "limited"):
                keep.append(self.stat[i])
        return keep

    def tables(self, idx, window, fallback, spread=False, scales=SCALES):
        ready = self.ready[idx]
        probs = np.empty((len(scales), len(idx)))
        spreads = np.zeros_like(probs) if spread else None
        for k, s in enumerate(scales):
            for model, mask, data in ((window, ready, self.w), (fallback, ~ready, self.x)):
                if not mask.any():
                    continue
                inputs = data[idx[mask]] * s
                probs[k, mask] = model.predict_proba(inputs)[:, 1]
                if spread:
                    total = np.zeros(mask.sum())
                    square = np.zeros(mask.sum())
                    for tree in model.estimators_:
                        p = tree.predict_proba(inputs)[:, 1]
                        total += p
                        square += p * p
                    n = len(model.estimators_)
                    spreads[k, mask] = np.sqrt(np.maximum(square / n - (total / n) ** 2, 0))
        return probs, spreads


def replay(corpus, idx, probs, thresholds, prior, bound, rate, spreads=None, gated=True):
    """Run the online loop over one held-out driver. Returns per-frame records."""
    position = {s: k for k, s in enumerate(SCALES)}
    one = position[1.0]
    cal = SafeCalibrator(prior, bound, rate, gated)
    alarm, base_alarm = Confirmer(), Confirmer()
    ready, new, reset, stat = (corpus.ready[idx], corpus.new[idx], corpus.reset[idx], corpus.stat[idx])
    out = []
    for i in range(len(idx)):
        if new[i]:
            cal.new_recording()
        if reset[i]:
            alarm.reset()
            base_alarm.reset()
        scale = cal.scale()
        k = position[scale]
        thr = thresholds[i]
        p, pb = probs[k, i], probs[one, i]
        base_warn = int(base_alarm.step(pb - thr))
        warn = int(alarm.step(p - thr))
        unc = uncertainty(p, thr, spreads[k, i], ready[i]) if spreads is not None else math.nan
        status, reason = cal.after_frame(ready[i], pb, thr, base_warn, warn, stat[i])
        out.append(dict(probability=p, warning=warn, base_probability=pb, base_warning=base_warn,
                        threshold=thr, model="window30" if ready[i] else "fallback4",
                        uncertainty=unc, uncertain=int(unc >= UNCERTAIN) if spreads is not None else "",
                        scale=scale, reference=cal.reference, updates=cal.updates,
                        rollbacks=cal.rollbacks, adaptation_status=status, reason=reason))
    return out


def rates(truth, warn, reset):
    truth, warn = truth.astype(bool), np.asarray(warn, dtype=bool)
    false = warn & ~truth
    runs = int(np.sum(false & (reset | ~np.r_[False, false[:-1]])))
    return dict(recall=float(warn[truth].mean()), fpr=float(false.sum() / (~truth).sum()),
                false_runs=runs, false_per_awake_hour=runs * 108000 / float((~truth).sum()))


def choose(scores):
    """Protocol rule: keep development recall at or above OFF, then minimise FPR."""
    off = scores[SETTINGS[0]]
    eligible = [s for s in SETTINGS if scores[s]["recall"] >= off["recall"]]
    return min(eligible, key=lambda s: (scores[s]["fpr"], -scores[s]["recall"], SETTINGS.index(s)))


def verify_stream(corpus, bundle_path, idx, records, limit):
    """Replay the first recording frame by frame and compare with the batch result."""
    monitor = DriverMonitor.from_bundle(bundle_path, setting=FORCED)
    first = idx[corpus.seq[idx] == corpus.seq[idx[0]]][:limit]
    worst = mismatches = 0
    latencies = []
    for j, i in enumerate(first):
        o = monitor.step(float(corpus.x[i, 0]), new_recording=bool(corpus.new[i]),
                         gap=bool(corpus.reset[i] and not corpus.new[i]))
        r = records[j]
        worst = max(worst, abs(o.probability - r["probability"]), abs(o.uncertainty - r["uncertainty"]))
        mismatches += int(o.warning != r["warning"] or o.scale != r["scale"]
                          or o.adaptation_status != r["adaptation_status"])
        latencies.append(o.latency_ms)
    return dict(frames=len(first), max_abs_difference=worst, discrete_mismatches=mismatches,
                median_step_ms=float(np.median(latencies)), p95_step_ms=float(np.percentile(latencies, 95)))


def run(out, check_frames):
    corpus = Corpus()
    raw_thr = {r["driver"]: float(r["threshold"]) for r in
               read_csv(RESULTS / "EAR_Window_30/comparison.csv") if r["variant"] == "raw30"}
    warm_thr = {r["driver"]: float(r["forest_threshold"]) for r in
                read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    reference = {r["driver"]: r for r in read_csv(RESULTS / "Fixed_Two/comparison.csv")
                 if r["method"] == "fixed_two"}
    (out / "models").mkdir()
    fixed_rows, adaptive_rows, forced_rows, development, settings = [], [], [], [], []
    check = None
    for fold, dev, test, inner in driver_splits(corpus.drivers):
        t0 = time.perf_counter()

        def thresholds(idx):
            return np.where(corpus.ready[idx], raw_thr[test], warm_thr[test])

        def cross_prior(group):
            """Population open-eye level from cross-fitted, gate-accepted frames."""
            values = []
            for held in group:
                window, fallback = corpus.fit([d for d in group if d != held])
                idx = np.flatnonzero(corpus.drivers == held)
                prob = corpus.tables(idx, window, fallback, scales=[1.0])[0][0]
                values += corpus.eligible_statistics(idx, prob, thresholds(idx))
            return float(np.mean(values))

        scores = {s: [] for s in SETTINGS}
        outer_values = []
        for train, val in inner:
            prior = cross_prior(train)
            window, fallback = corpus.fit(train)
            idx = np.flatnonzero(corpus.drivers == val)
            probs, _ = corpus.tables(idx, window, fallback)
            thr = thresholds(idx)
            outer_values += corpus.eligible_statistics(idx, probs[SCALES.index(1.0)], thr)
            for bound, rate in SETTINGS:
                rec = replay(corpus, idx, probs, thr, prior, bound, rate)
                scores[bound, rate].append(rates(corpus.y[idx], [r["warning"] for r in rec],
                                                 corpus.reset[idx]))
        means = {s: {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} for s, vals in scores.items()}
        for (bound, rate), m in means.items():
            development.append(dict(fold=fold, held_out=test, bound=bound, rate=rate, **m))
        bound, rate = choose(means)

        prior = float(np.mean(outer_values))   # development drivers, each scored out-of-driver
        window, fallback = corpus.fit(dev)
        idx = np.flatnonzero(corpus.drivers == test)
        probs, spreads = corpus.tables(idx, window, fallback, spread=True)
        thr = thresholds(idx)
        bundle = out / "models" / f"fold_{fold}.joblib"
        joblib.dump(dict(window_model=window, fallback_model=fallback, window_threshold=raw_thr[test],
                         fallback_threshold=warm_thr[test], prior=prior, bound=bound, rate=rate,
                         development=dev, held_out=test, settings=SETTINGS), bundle, compress=3)
        fixed = replay(corpus, idx, probs, thr, prior, 0.0, 0.0, spreads)
        adaptive = replay(corpus, idx, probs, thr, prior, bound, rate, spreads)
        forced = replay(corpus, idx, probs, thr, prior, *FORCED, spreads)
        base = rates(corpus.y[idx], [r["warning"] for r in fixed], corpus.reset[idx])
        for key in ("recall", "fpr"):
            if not np.isclose(base[key], float(reference[test][key])):
                raise AssertionError(f"Fixed replay differs from Fixed_Two for driver {test}: {key}")
        for i, f, a, o in zip(idx, fixed, adaptive, forced):
            fixed_rows.append(dict(row_id=int(i) + 1, fold=fold, probability=f["probability"],
                                   warning=f["warning"], uncertainty=f["uncertainty"],
                                   uncertain=f["uncertain"], model=f["model"]))
            adaptive_rows.append(dict(row_id=int(i) + 1, fold=fold, **a))
            forced_rows.append(dict(row_id=int(i) + 1, fold=fold, **o))
        result = rates(corpus.y[idx], [r["warning"] for r in adaptive], corpus.reset[idx])
        on = rates(corpus.y[idx], [r["warning"] for r in forced], corpus.reset[idx])
        settings.append(dict(fold=fold, held_out=test, window_threshold=raw_thr[test],
                             fallback_threshold=warm_thr[test], prior=prior, bound=bound, rate=rate,
                             dev_recall_off=means[SETTINGS[0]]["recall"], dev_fpr_off=means[SETTINGS[0]]["fpr"],
                             dev_recall_chosen=means[bound, rate]["recall"],
                             dev_fpr_chosen=means[bound, rate]["fpr"],
                             updates=sum(1 for r in adaptive if r["reason"].startswith("reference updated")),
                             rollbacks=sum(1 for r in adaptive if r["adaptation_status"] == "rolled_back"),
                             test_recall_fixed=base["recall"], test_fpr_fixed=base["fpr"],
                             test_recall_adaptive=result["recall"], test_fpr_adaptive=result["fpr"],
                             forced_bound=FORCED[0], forced_rate=FORCED[1],
                             forced_updates=sum(1 for r in forced if r["reason"].startswith("reference updated")),
                             forced_rollbacks=sum(1 for r in forced if r["adaptation_status"] == "rolled_back"),
                             test_recall_forced=on["recall"], test_fpr_forced=on["fpr"],
                             seconds=time.perf_counter() - t0))
        if str(fold) == "1" and check_frames:
            check = verify_stream(corpus, bundle, idx, forced, check_frames)
        print(f"Fold {fold} ({test}): setting bound={bound} rate={rate} | fixed recall {base['recall']:.4f} "
              f"fpr {base['fpr']:.4f} | adaptive recall {result['recall']:.4f} fpr {result['fpr']:.4f}",
              flush=True)
    fixed_rows.sort(key=lambda r: r["row_id"])
    adaptive_rows.sort(key=lambda r: r["row_id"])
    forced_rows.sort(key=lambda r: r["row_id"])
    write_rows(out / "fixed_predictions.csv", fixed_rows)
    write_rows(out / "adaptive_predictions.csv", adaptive_rows)
    write_rows(out / "forced_on_predictions.csv", forced_rows)
    write_rows(out / "development_scores.csv", development)
    write_rows(out / "settings.csv", settings)
    for name, path in (("comparison.json", "adaptive_predictions.csv"),
                       ("comparison_forced_on.json", "forced_on_predictions.csv")):
        comparison = score(out / "fixed_predictions.csv", out / path)
        (out / name).write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    config = dict(window=WINDOW, scales=SCALES, settings=SETTINGS, forced=FORCED, streak=STREAK,
                  gate_margin=GATE_MARGIN,
                  horizon=HORIZON, risk_share=RISK_SHARE, rollback_min=ROLLBACK_MIN,
                  rollback_ratio=ROLLBACK_RATIO, uncertain=UNCERTAIN, seed=42, stream_check=check)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if check:
        print("Stream check:", json.dumps(check), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=RESULTS / "Final")
    parser.add_argument("--check-frames", type=int, default=1500,
                        help="Frames of the first held-out recording replayed through DriverMonitor (0 skips)")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        run(stage, args.check_frames)
        stage.rename(dest)
