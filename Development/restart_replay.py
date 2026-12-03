"""Evaluate causal restarts on paired constant-label segments and observed internal gaps."""
import numpy as np

from alarm_timing import alarms
from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from score_replay import read_csv
from train_baselines import RESULTS, write_rows


def warm_features(values):
    return [[v, v-values[i-1] if i else 0., np.mean(values[max(0,i-4):i+1]),
             np.mean(values[max(0,i-14):i+1])] for i,v in enumerate(values)]


def outcome(warn):
    hits = np.flatnonzero(warn)
    return (int(hits[0]) if len(hits) else None), int(warn.sum())


def warmup_comparison(margin, standard):
    # This slice starts at reset and ends before any further discontinuity.
    revised = standard.copy()
    for i in range(1, min(29, len(revised))):
        if standard[i] and not standard[i-1] and margin[i] < 0.05:
            revised[i] = False
    assert not np.any(revised & ~standard)
    assert np.array_equal(revised[29:], standard[29:])
    return dict(standard_delay=outcome(standard)[0], revised_delay=outcome(revised)[0],
                standard_warm_on=int(standard[:29].sum()), revised_warm_on=int(revised[:29].sum()),
                warm_frames=min(29,len(margin)))


def run(check_warmup=False):
    features, labels, identities, _ = load_inputs()
    x, y, drivers = map(np.asarray, (features, labels, identities))
    windows = make_windows(x[:,0])
    valid = np.isfinite(windows[:,0])
    meta = list(read_csv(DATA / "frame_index.csv"))
    seq = np.array([int(r["sequence_id"]) for r in meta])
    frame = np.array([int(r["frame"]) for r in meta])
    raw_settings = {r["driver"]:float(r["threshold"]) for r in read_csv(RESULTS / "EAR_Window_30/comparison.csv") if r["variant"]=="raw30"}
    warm_settings = {r["driver"]:float(r["forest_threshold"]) for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    baseline = {r["driver"]:r for r in read_csv(RESULTS / "Fixed_Two/comparison.csv") if r["method"]=="fixed_two"}
    synthetic, natural = [], []
    for _, dev, test, _ in driver_splits(identities):
        tr, te = np.isin(drivers,dev), drivers==test
        warm = make_baselines()["forest"].fit(x[tr],y[tr])
        raw = make_baselines()["forest"].fit(windows[tr & valid],y[tr & valid])
        ready = valid[te]
        ear, truth, s, f = x[te,0], y[te], seq[te], frame[te]
        margin = np.empty(len(ear))
        margin[ready] = raw.predict_proba(windows[te & valid])[:,1]-raw_settings[test]
        margin[~ready] = warm.predict_proba(x[te & ~valid])[:,1]-warm_settings[test]
        reset = np.r_[True,(np.diff(s)!=0) | (np.diff(f)!=1)]
        reference = alarms(margin,reset,2,0)
        assert np.isclose(reference[truth==0].mean(),float(baseline[test]["fpr"]))
        assert np.isclose(reference[truth==1].mean(),float(baseline[test]["recall"]))
        starts = np.flatnonzero(reset | np.r_[False,np.diff(truth)!=0])
        for a,b in zip(starts,np.r_[starts[1:],len(ear)]):
            # One matched site per run, with 30 pre-cut and 60 post-return frames.
            if b-a >= 120:
                cut = a+30+(b-a-120)//2
                for gap in (0,5,15,30):
                    t = cut+gap
                    m = margin[t:t+60].copy()
                    m[:29] = warm.predict_proba(warm_features(ear[t:t+29]))[:,1]-warm_settings[test]
                    # From frame 30, the complete raw window is identical on both paths.
                    assert ready[t+29:t+60].all()
                    w = alarms(m,np.arange(60)==0,2,0)
                    delay,on = outcome(w)
                    ref_delay,ref_on = outcome(reference[t:t+60])
                    synthetic.append(dict(driver=test,sequence=s[t],cut_frame=f[cut],return_frame=f[t],
                        gap=gap,label=truth[t],delay=delay,baseline_delay=ref_delay,
                        warning_frames=on,baseline_warning_frames=ref_on,
                        baseline_on_before_cut=int(reference[cut-1])))
                    if check_warmup:
                        synthetic[-1].update(warmup_comparison(m, w))
            if a and reset[a] and s[a]==s[a-1]:
                horizon = min(60,b-a)
                delay,on = outcome(reference[a:a+horizon])
                natural.append(dict(driver=test,sequence=s[a],return_frame=f[a],gap=f[a]-f[a-1]-1,
                    previous_label=truth[a-1],label=truth[a],observed=horizon,delay=delay,
                    warning_frames=on,warning_before_gap=int(reference[a-1])))
                if check_warmup:
                    natural[-1].update(warmup_comparison(margin[a:a+horizon],reference[a:a+horizon]))
    assert len(natural)==65 and sum(r["gap"] for r in natural)==592
    out = RESULTS / ("Warmup_Confirmation" if check_warmup else "Restart_Replay")
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out / "paired.csv",synthetic)
    write_rows(out / "observed_gaps.csv",natural)


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-warmup", action="store_true")
    run(parser.parse_args().check_warmup)
