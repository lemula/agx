"""Plot a YardDriver CSV, including incomplete runs, without using Unity or ROS."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt, patches
from matplotlib.ticker import MaxNLocator
import numpy as np


INK, MUTED, GRID = "#183646", "#506876", "#dbe5ea"
TEAL, OCHRE, BLUE = "#007b70", "#ba6006", "#245d9b"
TRAVEL = ("ExitBay", "EnterDock", "ExitDock", "EnterBay")


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        rows = list(reader)
    if not rows:
        raise ValueError("No samples in YardDriver log")
    d = {field: np.array([r[field] for r in rows], dtype=str if field == "stage" else float)
         for field in reader.fieldnames}
    d["t"] = d["tick"] * .01
    if np.any(np.diff(d["t"]) < 0):
        raise ValueError("Time regressed in log")
    d["travel"] = np.isin(d["stage"], TRAVEL)
    return d


def groups(mask):
    """Return slices of contiguous samples, keeping stationary gaps blank."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        yield slice(start, stop)


def frame(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=.65)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(axis="both", labelsize=9, length=0, pad=6, colors=MUTED)


def yard(ax, d):
    frame(ax)
    ax.set(xlim=(-7.3,17.8), ylim=(-14.9,13.8), xlabel="X  (m)", ylabel="Z  (m)")
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_yticks([-10,-5,0,5,10])

    ax.plot([-6,-6,6,6], [0,12.65,12.65,0], color="#788f99", lw=3)
    ax.add_patch(patches.Rectangle((-4.6,2.2), 9.2,9.4, fc="#f9e9c9", ec="#dfb679"))
    ax.text(0,7.2,"S02\n干砂舱", ha="center", va="center", weight="bold", color="#835524")
    ax.add_patch(patches.Rectangle((12.8,-10),3.4,4.4,fc="#cdebe6",ec=TEAL,lw=1.6))
    ax.text(14.5,-6.65,"H03", weight="bold", ha="center", va="center", color=TEAL)

    valid = d["stage"] != "Fault"
    ax.plot(d["lip_x"][valid], d["lip_z"][valid], lw=1.45, color=OCHRE, label="斗刃实测")
    ax.plot(d["x"][valid], d["y"][valid], lw=3.5, color=BLUE, label="后轴实测")
    for i, sl in enumerate(groups(d["travel"])):
        ax.plot(d["ref_x"][sl], d["ref_y"][sl], lw=1.2, ls=(0,(3,2)),
                color="#c7edff", label="后轴参考" if not i else None)
    for stage, label, shift, align in [
        ("Scan","起点",(-34,0),"right"), ("EnterDock","换向",(10,-1),"left"),
        ("Raise","举升",(-5,16),"right"), ("Tip","卸料",(0,-20),"center")
    ]:
        indices = np.flatnonzero(d["stage"] == stage)
        if len(indices):
            i = indices[0]
            p = (d["x"][i], d["y"][i])
            ax.scatter(*p, s=35, fc="white", ec=BLUE, lw=1.5, zorder=5)
            ax.annotate(label, p, xytext=shift, textcoords="offset points", va="center",
                        ha=align, fontsize=9, color=INK)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=1.,
              edgecolor="white", borderpad=.6, labelspacing=.8, fontsize=9)


def timelines(mass, error, d):
    t = d["t"]
    for ax in (mass, error):
        frame(ax)
        ax.set_xlim(0, max(1., t[-1]))
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for sl in groups(d["stage"] == "Tip"):
            ax.axvspan(t[sl][0], t[sl][-1], facecolor="#f8e8cc", alpha=.7)
    mass.tick_params(labelbottom=False)
    mass.plot(t, d["bucket_kg"], color=OCHRE, lw=1.75, label="AGX 斗腔内质量")
    mass.plot(t, d["scale_kg"], color=TEAL, lw=1.9, label="H03 称重净载荷")
    mass.fill_between(t, 0., d["scale_kg"], color=TEAL, alpha=.065)
    mass.set_ylabel("质量  (kg)")
    top = max(100., d["bucket_kg"].max(), d["scale_kg"].max())
    mass.set_ylim(min(-.04*top, d["scale_kg"].min()), 1.25*top)
    mass.legend(loc="lower right", bbox_to_anchor=(1.02,1.08), frameon=False,
                ncol=2, handlelength=2., columnspacing=1.4, fontsize=9)

    # Each gain is the controller's settled scale increment after retracting.
    for cycle in np.unique(d["cycle"].astype(int)):
        if cycle < 1:
            continue
        same = d["cycle"] == cycle
        weigh = np.flatnonzero(same & (d["stage"] == "Weigh"))
        if len(weigh):
            sample = weigh[-20:]
            kg = float(d.get("carried_kg", d["bucket_kg"])[sample].mean())
            origin = max(kg, d["scale_kg"][weigh[-1]]) if abs(kg-d["scale_kg"][weigh[-1]]) < .15*top else kg
            mass.annotate(f"第 {cycle} 斗   {kg:.0f}", (t[weigh[-1]], origin),
                          xytext=(0,9), textcoords="offset points", ha="center",
                          fontsize=9, color=OCHRE, weight="bold")
        gain = np.flatnonzero(same & (d["delivered"] == cycle))
        if len(gain):
            j = gain[0]
            mass.scatter(t[j], d["scale_kg"][j], s=22, color=TEAL, zorder=4, clip_on=False)
            mass.annotate(f"+{d['delta_kg'][j]:.0f}", (t[j], d["scale_kg"][j]),
                          xytext=(-5,9), textcoords="offset points", ha="right",
                          fontsize=10, color=TEAL, weight="bold")

    error.axhline(0., color="#a6bac3", lw=.8)
    for sl in groups(d["travel"]):
        error.plot(t[sl], 100*d["error_m"][sl], color=BLUE, lw=1.6)
        error.fill_between(t[sl], 0., 100*d["error_m"][sl], color=BLUE, alpha=.11)
    error.set(xlabel="仿真时间  (s)", ylabel="横向误差  (cm)")
    if np.any(d["travel"]):
        cm = 100*d["error_m"][d["travel"]]
        bound = max(2., 1.16*abs(cm).max())
        error.set_ylim(-bound, bound)
        error.text(1., 1.10, f"RMSE   {np.sqrt(np.mean(cm**2)):.2f} cm      绝对峰值   {abs(cm).max():.2f} cm",
                   transform=error.transAxes, ha="right", color=BLUE, fontsize=10, weight="bold")


def report(source, output):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
                             "Microsoft YaHei", "PingFang SC", "SimHei") if f in fonts), None)
    if not face:
        raise RuntimeError("Install a CJK font, e.g. fonts-noto-cjk")
    mpl.rcParams.update({"font.family":face, "text.color":INK, "axes.labelcolor":MUTED,
                         "axes.unicode_minus":False, "axes.labelpad":8})
    d = load(source)
    fig = plt.figure(figsize=(15,8.7), facecolor="white")
    fig.text(.046,.928,"山推电缸装载机  /  干砂铲运", fontsize=22, weight="bold")
    fig.text(.046,.88,"S02 干砂舱  →  H03 固定料斗       Unity + AGX    ·    ROS 2    ·    LPV-MPC",
             fontsize=11, color=MUTED)
    for x, label, number in [
        (.58,"已复核入料",f"{int(d['delivered'].max())} 斗"),
        (.704,"H03 末帧净载荷",f"{d['scale_kg'][-1]:,.1f} kg"),
        (.867,"仿真时长",f"{d['t'][-1]:.1f} s"),
    ]:
        fig.text(x,.937,label,fontsize=10,color=MUTED)
        fig.text(x,.889,number,fontsize=17,weight="bold",color=TEAL)
    fig.add_artist(plt.Line2D([.046,.967],[.847,.847],color=GRID,lw=1.2))
    fig.text(.046,.791,"作业轨迹",fontsize=14,weight="bold")
    fig.text(.454,.791,"每斗铲取与入料",fontsize=14,weight="bold")
    fig.text(.454,.397,"LPV-MPC 后轴跟踪误差",fontsize=14,weight="bold")
    yard(fig.add_axes([.081,.168,.32,.585]), d)
    timelines(fig.add_axes([.454,.488,.51,.266]), fig.add_axes([.454,.168,.51,.207]), d)
    fig.add_artist(plt.Line2D([.046,.967],[.073,.073],color=GRID,lw=.9))
    fig.text(.046,.032,"橙线为斗腔读数，橙色数字为离堆后含堆尖的总载荷，绿色数字为料斗净增。浅黄色为翻斗阶段。横向误差仅统计往返运输段。",
             color=MUTED,fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render S02 to H03 haul telemetry.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    report(args.csv, args.png)
