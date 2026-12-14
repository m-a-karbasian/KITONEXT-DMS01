# KITONEXT 2026 · DMS-01

Challenge 2 submission: an online, self-calibrating driver drowsiness monitor that uses only the eye aspect ratio (EAR) stream. It covers 65,929 frames from 4 drivers and 27 recordings, evaluated with nested leave-one-driver-out folds.

**Team Kinetiq:** Parham Nadimi, Shayan Arab, Mohammad Amin Karbasian.

**Technical report:** [Word](Documentation/KITONEXT_DMS01_Technical_Report_FA.docx) · [PDF](Documentation/KITONEXT_DMS01_Technical_Report_FA.pdf) (Persian, with an English abstract). **Defense deck:** [PowerPoint](Kinetiq_DMS01_Presentation.pptx) · [PDF](Kinetiq_DMS01_Presentation.pdf). **Glossary of every metric and parameter:** [Metrics_and_Parameters_Guide.pdf](Metrics_and_Parameters_Guide.pdf).

## System
- **Model.** A Random Forest scores the last 30 raw EAR values. A 4-feature forest (EAR, ΔEAR, 5- and 15-frame means) covers the first 29 frames of each recording and the frames after a gap. A warning turns on after two consecutive scores at or above the fold threshold, and turns off at the first score below it.
- **Self-calibration.** The system learns a personal open-eye reference (80th percentile of the 30-frame window) without labels. The model input is rescaled toward the training population by a factor bounded to 1 ± b.
- **Safety.**
  - The reference starts at the population value, so the system never assumes the driver is alert at startup.
  - Updates need 5 consecutive frames that the population model confidently scores as alert.
  - Learning pauses during warnings, near-threshold scores, warm-up, gaps and sustained risk.
  - If the adapted system issues fewer than half of the population model's warnings within 30 s, it rolls back to the population state.
- **Every frame outputs:** probability, uncertainty and an uncertain flag, adaptation status with its reason, the warning, and the calibration parameters.
- **Setting selection.** The adaptation setting is chosen on development drivers only. The rule keeps recall at least as high as with adaptation OFF and then minimises the false-alarm rate. It selected **OFF in every fold**. A pre-specified adaptive arm (bound 0.05, rate 0.005) is reported for the ON/OFF comparison.

## Results (equal driver weights)
| | Fixed (= selected) | Adaptation ON |
|---|---|---|
| Drowsiness recall | 43.16% | 45.13% |
| False-alarm rate | 24.31% | 28.97% |
| Macro F1 | 56.05% | 55.32% |
| Recall, last third of long drowsy runs | 43.12% | 45.39% |
| False-warning episodes | 412 | 454 |
| Long episodes warned within 2 s | 36/44 | 33/44 |
| CPU time per frame (median) | 5.3 ms | 6.7 ms |

The unsafe-adaptation score of the ON arm is −2.27 pp, meaning late-run recall did not fall. All 12 booklet scenarios are covered:

| Scenarios | Folder | Headline |
|---|---|---|
| D01–D04, D07, D08, D10–D12 | `Testing & Results/Scenarios` | Cold start (D02) detects 44/44 runs; EAR noise (D07) is the main weakness |
| D05, D06, D09 | `Testing & Results/Scenarios_Extra` | No systematic forgetting (mean −1.26 pp, worst +6.85 pp); 25–50% training data costs 4–6 pp macro F1 |
| Safety-gate ablation | `Testing & Results/Ablation_Ungated` | Without gates, late-run recall is lost (up to +5.09 pp in D04) and macro F1 falls to 51.8% |
| D12 risk coverage | `Testing & Results/Uncertainty` | Error falls from 41.5% (all frames) to 30.3% (most certain 16.9%) |

D05/D06 replays use models trained on the two other drivers only, so neither replayed driver is ever seen in training.

**Explored v2 (not submitted).** `Development/dms_v2.py` adds a causal noise gate, multi-scale scale-invariant long-window features and noise-augmented training. A rule written before any held-out replay required higher development macro F1, no higher development false-alarm rate and no fewer development cold starts warned within 2 s. v2 improved macro F1 (61.7% vs 55.7%) but raised the false-alarm rate (40.5% vs 31.0%) and had one fewer timely cold start, so v1 stays the submission. Held-out results are in `Testing & Results/Final_v2`, reported only: under EAR noise of SD 0.02, v2 keeps 67.0% recall against 16.1% for v1, while its clean false-alarm rate is 39.2% against 24.3%.

## Run on Windows
Run these from the repository root in PowerShell, with Python and pip installed on the host. The setup script installs a private CPython 3.11.9 in `.python311` with hash-pinned packages.

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/ajayioo/tut_fsati_fatigue_data/main/eye_features.csv -OutFile Datasets/eye_features.csv
python Development/prepare_data.py
.\Development\setup_environment.ps1

$py = ".\.python311\tools\python.exe"
& $py Development/dms_system.py         # Testing & Results/Final: models, per-frame predictions, nested selection (~3 min)
& $py Development/evaluate_final.py     # Final/Evaluation: booklet metrics, CPU timing, model size (~2 min)
& $py Development/scenarios.py          # Testing & Results/Scenarios (~1 min)
& $py Development/scenarios_extra.py    # Testing & Results/Scenarios_Extra: D05, D06, D09 (~6 min)
& $py Development/ablation_ungated.py   # Testing & Results/Ablation_Ungated: gated vs ungated (~30 s)
& $py Development/uncertainty_analysis.py  # Testing & Results/Uncertainty: D12 risk coverage (seconds)
& $py Development/dms_v2.py             # Testing & Results/Final_v2: explored v2 and its pre-registered decision (~10 min)
& $py Development/demo_replay.py --gif  # Testing & Results/Demo: dashboard PNG, GIF, per-frame log
& $py Development/report_figures.py     # Documentation/figures
```

The reference CSV has SHA-256 `ba60643c76d365db0f6e6d54c1ad7ed882a7527e5dce05e9c44bd5c6678490a6`. Scripts that write a result folder refuse to overwrite an existing one, so pass `--output` to write a fresh copy. Seeds are 42 for the models and 2026 for the scenarios.

### Prototype
`demo_replay.py` runs the real online monitor one frame at a time, using the fold model that never saw the replayed driver. It shows EAR, probability, driver state, uncertainty, the calibration parameters, whether learning is active or paused, and the warning history.

```powershell
& $py Development/demo_replay.py                                      # D02: cold start inside a 98 s drowsy interval
& $py Development/demo_replay.py --preset d04                         # adaptation, suppression and rollback (driver 001)
& $py Development/demo_replay.py --driver 002 --sequence 14 --arm fixed
& $py Development/demo_replay.py --noise 0.02                         # live D07 noise demo
python Development/demo_replay.py --interactive                       # live window; needs a Python with Tk and the packages above
```

The bundled Python has no Tk, so there the prototype exports files. Any Python 3.11 that has Tk and the pinned packages can open the interactive window, which has Play/Pause and a time slider.

## Layout
| Path | Content |
|---|---|
| `Development/dms_system.py` | Online system, safe calibrator, `DriverMonitor`, nested selection, final replay |
| `Development/evaluate_final.py` | Booklet metrics for the fixed, selected and adaptive arms; CPU timing |
| `Development/scenarios.py` | Scenario engine (causal feature rebuild from perturbed EAR) |
| `Development/scenarios_extra.py` | D05/D06 driver switch and return (forgetting measure), D09 limited training data |
| `Development/ablation_ungated.py` | Safety-gate ablation: the same calibrator with and without gates |
| `Development/uncertainty_analysis.py` | D12 risk-coverage curve with pre-set uncertainty cut-offs |
| `Development/dms_v2.py` | Explored v2: noise gate, multi-scale features, augmentation, pre-registered adoption rule |
| `Development/demo_replay.py` | Software prototype |
| `Development/adaptation_diagnostic.py` | Development-only AUROC analysis of adaptation |
| `Development/prepare_data.py`, `baseline_inputs.py`, `score_replay.py` | Data preparation, fold checks, scoring |
| Other `Development/*.py` | Earlier experiments: baselines, Stage 4 calibration, windows, alarm logic, blink features, restarts |
| `Documentation/` | Technical report, evaluation protocol (Persian), figures, earlier model summary |
| `Testing & Results/Final`, `Scenarios`, `Demo` | Final predictions and models, scenario results, prototype outputs |
| `Testing & Results/Scenarios_Extra`, `Ablation_Ungated`, `Uncertainty` | D05/D06/D09, safety-gate ablation, D12 risk coverage |
| `Testing & Results/Final_v2` | Explored v2: decision, development comparison, held-out predictions, noise scenarios |
| `Kinetiq_DMS01_Presentation.*`, `Metrics_and_Parameters_Guide.pdf` | Defense deck and metric glossary |
| `Testing & Results/Stage_1` … `Warmup_Confirmation` | Results of the earlier experiments cited in the report |

Data rules: file names, driver IDs and scenario names never enter the model. They are used only to rebuild frame order, split folds and score the predictions. Splits are driver-disjoint, windows are causal, and temporal state resets at recording starts and gaps.

## License

The MIT License applies only to original software source code and scripts authored by Team Kinetiq for this project, to the extent the team holds the rights necessary to grant that license.

See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for licensing terms, scope, exclusions, and third-party notices. Datasets, trained models, technical reports, presentations, figures, project documentation and experimental artifacts are excluded from the MIT License unless explicitly licensed otherwise. Existing third-party license terms remain in effect.

Kinetiq is a research prototype and is not a certified automotive safety system.
