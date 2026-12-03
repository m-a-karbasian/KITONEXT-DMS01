"""Compare confirmation and hysteresis using nested driver holdouts at nominal 30 Hz."""
from itertools import product

import numpy as np

from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from one_sided_replay import starts
from score_replay import read_csv
from train_baselines import RESULTS, write_rows


def alarms(margin, reset, confirm, band):
    output = np.zeros(len(margin), dtype=bool)
    on, count = False, 0
    for i, value in enumerate(margin):
        if reset[i]:
            on, count = False, 0
        if on:
            on = value >= -band
        else:
            count = count + 1 if value >= 0 else 0
            if count >= confirm:
                on, count = True, 0
        output[i] = on
    return output


def score(stream, confirm, band):
    return score_warnings(stream, alarms(stream[1], stream[2], confirm, band))


def score_warnings(stream, warn):
    truth, margin, reset, sequence, frames = stream
    first = starts(truth, reset)
    end = np.flatnonzero(truth & np.r_[~truth[1:] | reset[1:], True]) + 1
    episodes = []
    for a, b in zip(first, end, strict=True):
        hit = np.flatnonzero(warn[a:b])
        episodes.append(dict(sequence=sequence[a], start=frames[a], length=b-a,
                             delay=int(hit[0]) if len(hit) else None,
                             already_on=int(not reset[a] and warn[a-1] and warn[a])))
    fp = warn & ~truth
    count = len(starts(fp, reset))
    totals = dict(frames=len(truth), awake=int((~truth).sum()), false_runs=count,
                  false_per_hour=count*108000/(~truth).sum(), fpr=fp.sum()/(~truth).sum(),
                  recall=warn[truth].mean(), episodes=len(first),
                  missed=sum(e["delay"] is None for e in episodes))
    for horizon in (30, 60):
        eligible = [e for e in episodes if e["length"] >= horizon]
        totals[f"eligible_{horizon}"] = len(eligible)
        totals[f"timely_{horizon}"] = sum(e["delay"] is not None and e["delay"] < horizon for e in eligible)
    return totals, episodes


def next_methods(held, test, rows, events, late, false_runs):
    truth, margin, reset, sequence, frames = held
    fixed = alarms(margin, reset, 2, 0)
    smooth = np.empty_like(margin)
    # Trailing five-frame mean, truncated at gaps and recording starts.
    for a, b in zip(np.flatnonzero(reset), np.r_[np.flatnonzero(reset)[1:], len(reset)]):
        sums = np.r_[0., np.cumsum(margin[a:b])]
        ends = np.arange(1, b-a+1)
        begins = np.maximum(0, ends-5)
        smooth[a:b] = (sums[ends]-sums[begins]) / (ends-begins)
    for name, warn in (("fixed_two", fixed), ("mean5", smooth >= 0),
                       ("fast_override", fixed | (margin >= .10))):
        totals, episodes = score_warnings(held, warn)
        rows.append(dict(driver=test, method=name, **totals))
        events.extend(dict(driver=test, method=name, **e) for e in episodes)
        if name == "fixed_two":
            for e in episodes:
                if e["length"] >= 60 and (e["delay"] is None or e["delay"] >= 60):
                    a = np.flatnonzero((sequence == e["sequence"]) & (frames == e["start"]))[0]
                    prefix = margin[a:a+60]
                    late.append(dict(driver=test, **e, above_threshold=int(sum(prefix >= 0)),
                                     peak_margin=max(prefix), mean_margin=prefix.mean()))
    mask = fixed & ~truth
    ends = np.flatnonzero(mask & np.r_[~mask[1:] | reset[1:], True])+1
    for a, b in zip(starts(mask, reset), ends, strict=True):
        false_runs.append(dict(driver=test, sequence=sequence[a], start=frames[a],
                               length=b-a, mean_margin=margin[a:b].mean()))


def run(fixed_two=False, diagnostics=False):
    features, labels, ids, _ = load_inputs()
    x, y, drivers = map(np.asarray, (features, labels, ids))
    w = make_windows(x[:, 0])
    valid = np.isfinite(w[:, 0])
    meta = list(read_csv(DATA / "frame_index.csv"))
    seq = np.array([int(r["sequence_id"]) for r in meta])
    frame = np.array([int(r["frame"]) for r in meta])
    reset = np.r_[True, (np.diff(seq) != 0) | (np.diff(frame) != 1)]
    reference = {r["driver"]: r for r in read_csv(RESULTS / "EAR_Window_30/comparison.csv")
                 if r["variant"] == "raw30"}
    fallback = {r["driver"]: float(r["forest_threshold"])
                for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    rows, events, late, false_runs = [], [], [], []
    for _, dev, test, inner in driver_splits(ids):
        def replay(training, held):
            tr = np.isin(drivers, training)
            te = np.flatnonzero(drivers == held)
            ready = valid[te]
            margin = np.empty(len(te))
            for inputs, train, active, threshold in (
                (w, tr & valid, ready, float(reference[test]["threshold"])),
                (x, tr, ~ready, fallback[test])):
                model = make_baselines()["forest"].fit(inputs[train], y[train])
                margin[active] = model.predict_proba(inputs[te[active]])[:, 1] - threshold
            return y[te].astype(bool), margin, reset[te], seq[te], frame[te]

        held = replay(dev, test)
        if diagnostics:
            next_methods(held, test, rows, events, late, false_runs)
            continue
        development = [] if fixed_two else [replay(train, val) for train, val in inner]
        variants = [("baseline", [1], [0])]
        if fixed_two:
            variants.append(("fixed_two", [2], [0]))
        else:
            variants.extend([("confirm", [2,3,5], [0]), ("hysteresis", [1], [.025,.05,.10]),
                             ("both", [2,3,5], [.025,.05,.10])])
        for name, counts, bands in variants:
            def rank(params):
                scores = [score(s, *params)[0] for s in development]
                return (-sum(s["timely_30"] for s in scores), -sum(s["timely_60"] for s in scores),
                        sum(s["missed"] for s in scores), np.mean([s["false_per_hour"] for s in scores]),
                        np.mean([s["fpr"] for s in scores]), params)
            candidates = list(product(counts, bands))
            n, band = candidates[0] if len(candidates) == 1 else min(candidates, key=rank)
            metrics, episodes = score(held, n, band)
            if name == "baseline":
                assert all(np.isclose(metrics[k], float(reference[test][k])) for k in ("fpr","recall"))
            rows.append(dict(driver=test, method=name, confirm=n, band=band, **metrics))
            events.extend(dict(driver=test, method=name, **e) for e in episodes)
        print(test, flush=True)
    out = RESULTS / ("Alarm_Diagnostics" if diagnostics else "Fixed_Two" if fixed_two else "Alarm_Timing")
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "comparison.csv", rows)
    write_rows(out / "episodes.csv", events)
    if diagnostics:
        write_rows(out / "late.csv", late)
        write_rows(out / "false_runs.csv", false_runs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-two", action="store_true", help="Evaluate two consecutive frames on all drivers")
    parser.add_argument("--diagnostics", action="store_true", help="Test preset causal rules and audit errors")
    args = parser.parse_args()
    run(args.fixed_two, args.diagnostics)
