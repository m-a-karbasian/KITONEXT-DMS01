"""DMS-01 software prototype: frame-by-frame replay of the online driver monitor.

The held-out fold model for the chosen driver (never trained on that driver) runs
through DriverMonitor one frame at a time. The dashboard shows the booklet items:
EAR over time, drowsiness probability, current driver state, prediction
uncertainty, adaptive (calibration) parameters, whether learning is active or
paused, and the warning history. Reference labels are drawn only as an evaluation
overlay; the monitor never receives them.

Examples (bundled Python has no GUI backend, so it exports files):
  .\\.python311\\tools\\python.exe Development/demo_replay.py                       # D02 preset
  .\\.python311\\tools\\python.exe Development/demo_replay.py --preset d04
  .\\.python311\\tools\\python.exe Development/demo_replay.py --driver 001 --sequence 2 --arm fixed
  .\\.python311\\tools\\python.exe Development/demo_replay.py --preset d02 --noise 0.02
With a Python that has Tk (python.org installer), add --interactive for a live window
with Play/Pause and a time slider.
"""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

from dms_system import FORCED, HORIZON, UNCERTAIN, DriverMonitor
from score_replay import PREPARED, read_csv
from train_baselines import RESULTS

FPS = 30
PRESETS = {
    # Cold start inside a 98 s drowsy interval (driver 005, frames 249-3191): D02 / D04.
    "d02": dict(driver="005", sequence=22, start_frame=249, frames=3600),
    # A recording with alternating states for the weakest driver.
    "d01": dict(driver="001", sequence=2, start_frame=None, frames=None),
    # Long drowsy interval for driver 001 (unsafe-adaptation case).
    "d04": dict(driver="001", sequence=6, start_frame=None, frames=None),
}
STATUS = ["off", "paused", "active", "limited", "rolled_back"]
STATUS_COLORS = ["#d9d9d9", "#9e9e9e", "#2e7d32", "#f9a825", "#6a1b9a"]


def load_stream(driver, sequence, start_frame, frames, noise, drift, seed):
    index = [r for r in read_csv(PREPARED / "frame_index.csv")
             if r["driver_id"] == driver and int(r["sequence_id"]) == sequence]
    if not index:
        raise SystemExit(f"No recording {sequence} for driver {driver}")
    if start_frame is not None:
        index = [r for r in index if int(r["frame"]) >= start_frame]
    if frames:
        index = index[:frames]
    wanted = {r["row_id"] for r in index}
    ear = {r["row_id"]: float(r["ear"]) for r in read_csv(PREPARED / "features.csv") if r["row_id"] in wanted}
    values = np.array([ear[r["row_id"]] for r in index])
    if drift:
        values = values * (1 + drift * np.linspace(0, 1, len(values)))
    if noise:
        values = np.clip(values + np.random.default_rng(seed).normal(0, noise, len(values)), 0.01, None)
    gaps = [int(r["gap_before"]) > 0 for r in index]
    gaps[0] = False
    labels = np.array([int(r["label"]) for r in index])
    frame_numbers = np.array([int(r["frame"]) for r in index])
    return values, np.array(gaps), labels, frame_numbers


def fold_for(driver):
    return next(r["fold"] for r in read_csv(PREPARED / "driver_folds.csv")
                if r["driver_id"] == driver and r["role"] == "test")


def run_monitor(bundle, arm, ear, gaps):
    kwargs = {"fixed": dict(adaptive=False), "selected": {}, "adaptive_on": dict(setting=FORCED)}[arm]
    monitor = DriverMonitor.from_bundle(bundle, **kwargs)
    outputs = []
    for i, (value, gap) in enumerate(zip(ear, gaps)):
        outputs.append(monitor.step(float(value), new_recording=i == 0, gap=bool(gap)))
    return monitor, outputs


def state_text(o):
    if o.warning:
        return "DROWSY - WARNING ON", "#c62828"
    if o.uncertain:
        return "UNCERTAIN - monitoring", "#ef6c00"
    return "ALERT - no warning", "#2e7d32"


class Dashboard:
    def __init__(self, title, ear, labels, frame_numbers, outputs, prior):
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        self.plt = plt
        self.n = len(outputs)
        self.t = np.arange(self.n) / FPS
        self.ear, self.labels, self.frames, self.outputs = ear, labels, frame_numbers, outputs
        get = lambda k: np.array([getattr(o, k) for o in outputs], dtype=float)
        self.prob, self.base, self.thr = get("probability"), get("base_probability"), get("threshold")
        self.unc, self.scale, self.updates = get("uncertainty"), get("scale"), get("updates")
        self.ref = get("reference")
        self.warn, self.base_warn = get("warning"), get("base_warning")
        self.status = np.array([STATUS.index(o.adaptation_status) for o in outputs], dtype=float)
        self.rollback = np.flatnonzero(self.status == STATUS.index("rolled_back"))

        fig = plt.figure(figsize=(15, 9.5))
        grid = fig.add_gridspec(7, 2, width_ratios=[4.2, 1], height_ratios=[2.2, 2.2, 1.4, 1.6, 0.5, 0.7, 0.45],
                                hspace=0.45, wspace=0.08, left=0.085, right=0.98, top=0.94, bottom=0.05)
        fig.suptitle(title, fontsize=12, fontweight="bold")
        ax = [fig.add_subplot(grid[0, 0])]
        ax += [fig.add_subplot(grid[i, 0], sharex=ax[0]) for i in range(1, 6)]
        self.fig, self.ax = fig, ax
        end = self.t[-1] if self.n > 1 else 1
        for a in ax:
            a.set_xlim(0, end)
            a.grid(alpha=0.25)
            a.tick_params(labelsize=8)
        for a in ax[:-1]:
            a.tick_params(labelbottom=False)
        ax[-1].set_xlabel("time since start of replay [s] (nominal 30 fps)", fontsize=9)

        # Reference labels: evaluation overlay only.
        for a in ax[:4]:
            a.fill_between(self.t, 0, 1, where=labels == 1, transform=a.get_xaxis_transform(),
                           color="#7e57c2", alpha=0.08, lw=0, step="post")

        self.l_ear, = ax[0].plot([], [], color="#1565c0", lw=0.7, label="EAR (input)")
        self.l_ref, = ax[0].plot([], [], color="#00897b", lw=1.6, label="personal open-eye reference")
        ax[0].axhline(prior, color="#00897b", ls=":", lw=1, label="population reference")
        ax[0].set_ylim(0, max(0.45, np.nanmax(ear) * 1.05))
        ax[0].set_ylabel("EAR", fontsize=9)
        ax[0].legend(loc="upper right", fontsize=7, ncol=3)

        self.l_prob, = ax[1].plot([], [], color="#c62828", lw=1.0, label="drowsiness probability (system)")
        self.l_base, = ax[1].plot([], [], color="#616161", lw=0.7, ls="--", label="population model (no adaptation)")
        self.l_thr, = ax[1].plot(self.t, self.thr, color="black", lw=0.8, drawstyle="steps-post", label="warning threshold")
        ax[1].set_ylim(0, 1)
        ax[1].set_ylabel("probability", fontsize=9)
        ax[1].legend(loc="upper right", fontsize=7, ncol=3)

        self.l_unc, = ax[2].plot([], [], color="#ef6c00", lw=0.8, label="uncertainty score")
        ax[2].axhline(UNCERTAIN, color="#ef6c00", ls=":", lw=1, label=f"uncertain at {UNCERTAIN}")
        ax[2].set_ylim(0, 1)
        ax[2].set_ylabel("uncertainty", fontsize=9)
        ax[2].legend(loc="upper right", fontsize=7, ncol=2)

        self.l_scale, = ax[3].plot([], [], color="#00897b", lw=1.4, drawstyle="steps-post", label="input scale (prior / reference)")
        ax[3].set_ylim(0.83, 1.17)
        ax[3].set_ylabel("calibration", fontsize=9)
        right = ax[3].twinx()
        right.tick_params(labelsize=8)
        self.l_upd, = right.plot([], [], color="#5e35b1", lw=1.0, label="reference updates (count)")
        right.set_ylim(0, max(10, self.updates.max() * 1.1))
        self.rb_marks = ax[3].scatter([], [], marker="v", color="#6a1b9a", s=40, zorder=5, label="rollback")
        lines = [self.l_scale, self.l_upd, self.rb_marks]
        ax[3].legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7, ncol=3)

        cmap = ListedColormap(STATUS_COLORS)
        extent = (0, end, 0, 1)
        self.status_img = ax[4].imshow(np.full((1, self.n), np.nan), aspect="auto", cmap=cmap, vmin=-0.5,
                                       vmax=len(STATUS) - 0.5, extent=extent, interpolation="nearest")
        ax[4].set_yticks([])
        ax[4].set_ylabel("learning", fontsize=9, rotation=0, ha="right", va="center")
        warn_cmap = ListedColormap(["#eceff1", "#c62828"])
        self.warn_img = ax[5].imshow(np.full((2, self.n), np.nan), aspect="auto", cmap=warn_cmap, vmin=0, vmax=1,
                                     extent=extent, interpolation="nearest")
        ax[5].set_yticks([0.25, 0.75], ["population", "system"], fontsize=7)
        ax[5].set_ylabel("warnings", fontsize=9, rotation=0, ha="right", va="center")
        self.cursors = [a.axvline(0, color="black", lw=0.8, alpha=0.6) for a in ax]

        legend_ax = fig.add_subplot(grid[6, 0])
        legend_ax.axis("off")
        from matplotlib.patches import Patch
        handles = [Patch(color=c, label=f"learning {s}") for s, c in zip(STATUS, STATUS_COLORS)]
        handles += [Patch(color="#c62828", label="warning on"),
                    Patch(color="#7e57c2", alpha=0.25, label="reference label = drowsy (evaluation only)")]
        legend_ax.legend(handles=handles, loc="center", ncol=7, fontsize=7, frameon=False)

        self.panel = fig.add_subplot(grid[0:6, 1])
        self.panel.axis("off")
        self.state = self.panel.text(0.02, 0.97, "", fontsize=13, fontweight="bold", va="top")
        self.details = self.panel.text(0.02, 0.88, "", fontsize=8.5, va="top", family="monospace")
        self.history = self.panel.text(0.02, 0.40, "", fontsize=8, va="top", family="monospace")

    def warning_log(self, upto):
        on = self.warn[:upto] == 1
        starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        lines = []
        for s in starts[-8:]:
            stop = s
            while stop + 1 < upto and self.warn[stop + 1] == 1:
                stop += 1
            lines.append(f"{self.t[s]:7.1f}s  {(stop - s + 1) / FPS:5.1f}s")
        return "Warning history (last 8)\n  start   length\n" + ("\n".join(lines) if lines else "  none yet")

    def draw(self, k):
        """Show the replay up to frame k (inclusive)."""
        k = int(np.clip(k, 0, self.n - 1))
        upto = k + 1
        t = self.t[:upto]
        self.l_ear.set_data(t, self.ear[:upto])
        self.l_ref.set_data(t, self.ref[:upto])
        self.l_prob.set_data(t, self.prob[:upto])
        self.l_base.set_data(t, self.base[:upto])
        self.l_unc.set_data(t, self.unc[:upto])
        self.l_scale.set_data(t, self.scale[:upto])
        self.l_upd.set_data(t, self.updates[:upto])
        rb = self.rollback[self.rollback <= k]
        self.rb_marks.set_offsets(np.c_[self.t[rb], self.scale[rb]] if len(rb) else np.empty((0, 2)))
        status = np.full((1, self.n), np.nan)
        status[0, :upto] = self.status[:upto]
        self.status_img.set_data(status)
        warn = np.full((2, self.n), np.nan)
        warn[0, :upto] = self.warn[:upto]       # image row 0 is drawn at the top
        warn[1, :upto] = self.base_warn[:upto]
        self.warn_img.set_data(warn)
        for c in self.cursors:
            c.set_xdata([self.t[k], self.t[k]])
        o = self.outputs[k]
        text, color = state_text(o)
        self.state.set_text(text)
        self.state.set_color(color)
        recent = self.warn[max(0, upto - HORIZON):upto].mean()
        self.details.set_text(
            f"time            {self.t[k]:8.2f} s\n"
            f"frame           {self.frames[k]:8d}\n"
            f"EAR             {self.ear[k]:8.3f}\n"
            f"probability     {o.probability:8.3f}\n"
            f"threshold       {o.threshold:8.3f}\n"
            f"uncertainty     {o.uncertainty:8.3f}\n"
            f"model           {o.model:>8}\n\n"
            f"ADAPTATION\n"
            f"status          {o.adaptation_status:>8}\n"
            f"  {o.reason[:34]}\n"
            f"input scale     {o.scale:8.3f}\n"
            f"reference EAR   {o.reference:8.4f}\n"
            f"updates         {o.updates:8d}\n"
            f"rollbacks       {o.rollbacks:8d}\n\n"
            f"warning share 30s {recent:6.1%}\n"
            f"step latency    {o.latency_ms:6.2f} ms")
        self.history.set_text(self.warning_log(upto))
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="d02")
    parser.add_argument("--driver", help="Held-out driver (001, 002, 005, 006); overrides the preset")
    parser.add_argument("--sequence", type=int, help="Recording sequence_id from frame_index.csv")
    parser.add_argument("--start-frame", type=int, help="Cold start at this frame number (empty history)")
    parser.add_argument("--frames", type=int, help="Maximum frames to replay")
    parser.add_argument("--arm", choices=["adaptive_on", "selected", "fixed"], default="adaptive_on",
                        help="adaptive_on: pre-specified adaptation; selected: nested choice (OFF); fixed: OFF")
    parser.add_argument("--noise", type=float, default=0.0, help="Add Gaussian EAR noise (D07 demo)")
    parser.add_argument("--drift", type=float, default=0.0, help="Linear EAR scale drift over the replay (D03 demo)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--final", type=Path, default=RESULTS / "Final")
    parser.add_argument("--output", type=Path, default=RESULTS / "Demo")
    parser.add_argument("--gif", action="store_true", help="Also export an animated GIF")
    parser.add_argument("--gif-step", type=int, default=15, help="Frames advanced per GIF image")
    parser.add_argument("--interactive", action="store_true", help="Open a live window (needs a GUI backend)")
    args = parser.parse_args()

    preset = dict(PRESETS[args.preset])
    if args.driver:
        preset = dict(driver=args.driver, sequence=args.sequence, start_frame=args.start_frame, frames=args.frames)
    for key in ("sequence", "start_frame", "frames"):
        if getattr(args, key) is not None:
            preset[key] = getattr(args, key)
    if preset["sequence"] is None:
        parser.error("--sequence is required with --driver")

    if not args.interactive:
        matplotlib.use("Agg")
    ear, gaps, labels, frame_numbers = load_stream(preset["driver"], preset["sequence"], preset["start_frame"],
                                                   preset["frames"], args.noise, args.drift, args.seed)
    fold = fold_for(preset["driver"])
    bundle = args.final / "models" / f"fold_{fold}.joblib"
    monitor, outputs = run_monitor(bundle, args.arm, ear, gaps)
    prior = monitor.calibrator.prior

    start = preset["start_frame"] if preset["start_frame"] is not None else int(frame_numbers[0])
    extras = "".join(f", {k} {v}" for k, v in (("noise", args.noise), ("drift", args.drift)) if v)
    title = (f"DMS-01 online replay | driver {preset['driver']} (held out, fold {fold}) | recording {preset['sequence']} "
             f"from frame {start} (cold start) | arm: {args.arm}{extras}")
    name = f"{args.preset if not args.driver else 'custom'}_driver{preset['driver']}_seq{preset['sequence']}_{args.arm}"
    if args.noise:
        name += f"_noise{args.noise}"
    if args.drift:
        name += f"_drift{args.drift}"
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / f"{name}_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "time_s", "ear", "reference_label_eval_only",
                                               *asdict(outputs[0]).keys()])
        writer.writeheader()
        for i, o in enumerate(outputs):
            writer.writerow(dict(frame=int(frame_numbers[i]), time_s=i / FPS, ear=float(ear[i]),
                                 reference_label_eval_only=int(labels[i]), **asdict(o)))

    board = Dashboard(title, ear, labels, frame_numbers, outputs, prior)
    board.draw(len(outputs) - 1)
    board.fig.savefig(args.output / f"{name}.png", dpi=110)
    warned = [o.warning for o in outputs]
    print(f"Replayed {len(outputs)} frames ({len(outputs) / FPS:.1f} s): warning on {np.mean(warned):.1%} of frames, "
          f"updates {outputs[-1].updates}, rollbacks {outputs[-1].rollbacks}, "
          f"median step {np.median([o.latency_ms for o in outputs]):.2f} ms")
    print("Saved", args.output / f"{name}.png", "and", args.output / f"{name}_log.csv")

    if args.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        steps = list(range(0, len(outputs), args.gif_step)) + [len(outputs) - 1]
        anim = FuncAnimation(board.fig, board.draw, frames=steps, blit=False)
        anim.save(args.output / f"{name}.gif", writer=PillowWriter(fps=10), dpi=70)
        print("Saved", args.output / f"{name}.gif", f"({args.gif_step / FPS * 10:.0f}x real time)")

    if args.interactive:
        from matplotlib.widgets import Button, Slider
        plt = board.plt
        board.fig.subplots_adjust(bottom=0.1)
        slider_ax = board.fig.add_axes([0.17, 0.012, 0.6, 0.022])
        button_ax = board.fig.add_axes([0.085, 0.006, 0.07, 0.034])
        slider = Slider(slider_ax, "time [s]", 0, board.t[-1], valinit=0)
        button = Button(button_ax, "Play / Pause")
        state = dict(playing=False)
        slider.on_changed(lambda v: (board.draw(int(v * FPS)), board.fig.canvas.draw_idle()))
        button.on_clicked(lambda _: state.update(playing=not state["playing"]))
        timer = board.fig.canvas.new_timer(interval=100)

        def tick():
            if state["playing"]:
                nxt = slider.val + 3 * 0.1   # 3x real time
                slider.set_val(min(nxt, board.t[-1]))
                if nxt >= board.t[-1]:
                    state["playing"] = False

        timer.add_callback(tick)
        timer.start()
        board.draw(0)
        plt.show()


if __name__ == "__main__":
    main()
