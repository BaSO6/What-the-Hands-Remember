"""Show the original DEV opportunity grid without hiding replay disagreements."""
from collections import defaultdict
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
EXPORT = Path("/home/ma-user/modelarts/user-job-dir/robot/exports/gct_icml_audit_20261120")


def main():
    with (OUT / "opportunity_checkpoint.csv").open() as stream:
        points = list(csv.DictReader(stream))
    worlds = sorted({r["episode"] for r in points if r["oracle"] == "1"})
    alarms = defaultdict(list)
    with (EXPORT / "metadata/WARNING_JOINT_OOF_WITH_ACTUAL_BUDGET_ALARMS.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["alarm_fired"] == "1":
                alarms[r["episode"]].append(int(r["step"]))
    events = defaultdict(list)
    with (OUT / "opportunity_failure_event_onsets.csv").open() as stream:
        for r in csv.DictReader(stream):
            events[r["world_id"]].append(int(r["step"]))
    fig, ax = plt.subplots(figsize=(11, 7))
    for y, ep in enumerate(worlds):
        for r in (r for r in points if r["episode"] == ep):
            x = int(r["cut"])
            if r["oracle"] == "1":
                ax.scatter(x, y, s=45, edgecolors="#348b6b", linewidths=1.5,
                           facecolors="#348b6b" if r["original_agrees"] == "True" else "none")
            else:
                ax.scatter(x, y, s=40, c="#a9b2bb", marker="x")
        for t in alarms[ep]:
            ax.plot([t, t], [y - .25, y + .25], color="#c8693d", lw=1.5)
        for t in events[ep]:
            ax.plot([t, t], [y + .14, y + .32], color="#71618c", alpha=.55, lw=1.2)
    ax.set_yticks(range(len(worlds)))
    ax.set_yticklabels([x.replace("v21_dev_", "") for x in worlds], fontsize=8)
    ax.set(xlabel="Control step", title="Sampled DEV opportunities and replay agreement")
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor="#348b6b", markeredgecolor="#348b6b", label="Rescuable; source agrees with NOOP"),
               Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor="#348b6b", label="Rescuable; source and NOOP disagree"),
               Line2D([], [], marker="x", color="#a9b2bb", linestyle="none", label="No rescue observed at sampled point")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    fig.text(.03, -.01,
             "Orange: two_heads_ewma_early alarm. Purple: labelled acquisition-miss / grasp-loss onset.\n"
             "20 canonical rescuable points; 10 survive source/NOOP agreement. Opportunity widths remain unknown.", fontsize=8)
    dest = OUT / "figures_v2"
    dest.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(dest / ("figure1_opportunity_replay_status." + suffix), bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
