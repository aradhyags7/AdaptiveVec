"""Generate monochrome vector figures and tables from preserved measurements."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence"
FIG=HERE/"figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
    "font.size":9.5,"axes.labelsize":10,"xtick.labelsize":9,"ytick.labelsize":9.5,
    "legend.fontsize":9,"text.color":"black","axes.edgecolor":"black","pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})

def read(name):
    return json.loads((DATA/f"{name}.json").read_text(encoding="utf-8"))

def save(fig,name,rect=None):
    fig.tight_layout(pad=.85,rect=rect)
    fig.savefig(FIG/f"{name}.pdf",metadata={"CreationDate":None})
    plt.close(fig)

def horizontal_bars(ax, labels, values, unit, limit, number_format, highlight=None, inside=False):
    fills = ["black" if label == highlight else "white" for label in labels]
    bars = ax.barh(labels, values, height=.61, color=fills, edgecolor="black", linewidth=.9)
    ax.invert_yaxis()
    ax.set(xlabel=unit, xlim=(0, limit))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(axis="y", length=0)
    annotations = ax.bar_label(bars, labels=[format(value, number_format) for value in values],
                               padding=-5 if inside else 4)
    if inside:
        for annotation, label in zip(annotations, labels):
            annotation.set_horizontalalignment("right")
            if label == highlight:
                annotation.set_color("white")

def paired_bars(ax, labels, left, right, series, unit, limit):
    positions = np.arange(len(labels))
    ax.bar(positions-.19, left, width=.38, color="black", edgecolor="black", label=series[0])
    ax.bar(positions+.19, right, width=.38, color="white", edgecolor="black", label=series[1])
    ax.set_xticks(positions, labels)
    ax.set(ylabel=unit, ylim=(0, limit))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.legend(frameon=False, loc="upper right")

geometry=read("phase_6_1_geometry_reproduction")["configurations"][:5]
transfer=read("phase_5_3_cross_dataset_validation")["results"]
external=read("phase_6_4_external_comparisons")["matched_recall_sweep"]
churn=read("phase_6_4_dynamic_maintenance_investigation")["scenarios"]
streaming=read("phase_6_4_streaming_budget_audit")["geometry_aware_phases"]
fresh=read("precision_summary")
cal=read("calibration")
modes=("fp32","sq8","sq4")
assert cal["has_candidate"] and cal["selection_range"][1]==cal["evaluation_range"][0]
for mode in modes:
    for repeat in range(1,4):
        trial=read(f"{mode}_{repeat}")
        assert trial["precision"]==mode
        if mode!="fp32":
            assert trial["resident_fp32_bytes"]==0

fig, axes = plt.subplots(1, 2, figsize=(7, 2.40))
labels = ["Uniform", "Exponential", "Quantile", "Shuffled", "Reversed"]
horizontal_bars(axes[0], labels, [row["qps"] for row in geometry],
                "Queries/s", 3700, ",.0f", "Exponential")
horizontal_bars(axes[1], labels, [row["p95_latency_ms"] for row in geometry],
                "P95 search latency (ms)", .99, ".3f", "Exponential")
save(fig, "geometry")

fig, ax = plt.subplots(figsize=(3.46, 1.75))
pairs = [geometry[:2], transfer[:2], transfer[2:4]]
changes = [100 * (proposed["qps"] / uniform["qps"] - 1) for uniform, proposed in pairs]
bars = ax.barh(["SIFT-100K", "SIFT-500K", "Transformer"], changes, height=.61,
               color=["black", "black", "white"], edgecolor="black", linewidth=.9)
ax.axvline(0, color="black", linewidth=.75)
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set(xlabel="Throughput change vs. uniform (%)", xlim=(-48, 42), xticks=[-40, -20, 0, 20, 40])
ax.bar_label(bars, labels=[f"{value:+.1f}%" for value in changes], padding=3)
save(fig, "transfer")

fig, axes = plt.subplots(1, 2, figsize=(7, 2.26))
positions = np.arange(len(external))
widths = [row["requested_ef_search"] for row in external]
for ax, metric, label, limits in zip(
    axes, ["qps", "recall_10"], ["Queries/s", "Recall@10"], [(0, 17500), (.80, 1.01)]
):
    ax.scatter(positions-.11, [row[f"adaptivevec_{metric}"] for row in external], s=22,
               color="black", label="AdaptiveVec (uniform)")
    ax.scatter(positions+.11, [row[f"hnswlib_{metric}"] for row in external], s=22,
               marker="s", facecolors="white", edgecolors="black", label="hnswlib")
    ax.set_xticks(positions, widths)
    ax.set(xlabel="Search width", ylabel=label, ylim=limits, xlim=(-.45, len(positions)-.55))
axes[0].set_yticks([0, 5000, 10000, 15000])
axes[1].set_yticks([.80, .85, .90, .95, 1.00])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False)
save(fig, "external", rect=(0, 0, 1, .88))

def mean(mode, key):
    return fresh[mode][key]["mean"]

labels = [mode.upper() for mode in modes]
fig, axes = plt.subplots(1, 2, figsize=(7, 1.94))
horizontal_bars(axes[0], labels, [mean(mode, "recall_at_10") for mode in modes],
                "Mean Recall@10", 1, ".4f", "SQ8", inside=True)
axes[0].set_xticks([0, .25, .50, .75, 1.0])
horizontal_bars(axes[1], labels, [mean(mode, "qps") for mode in modes],
                "Mean queries/s", 8800, ",.0f", "SQ8")
save(fig, "precision")

fig, ax = plt.subplots(figsize=(3.46, 1.62))
horizontal_bars(ax, labels, [mean(mode, "total_index_owned_mb") for mode in modes],
                "Index-owned memory (MiB)", 98, ".2f", "SQ8")
save(fig, "storage")

compacted = [row["record_2_fixed_ef_compacted_candidate"] for row in churn]
rebuilt = [row["record_4_fresh_reconstruction"] for row in churn]
deleted = [f"{row['churn_ratio']:.0%}" for row in churn]
positions = np.arange(len(churn))
fig, axes = plt.subplots(1, 2, figsize=(7, 2.25))
axes[0].scatter(positions-.11, [row["recall"] for row in compacted], color="black", s=25, label="Compacted")
axes[0].scatter(positions+.11, [row["recall"] for row in rebuilt], marker="s", s=25,
                facecolors="white", edgecolors="black", label="Rebuilt")
axes[0].axhline(.98, color="black", linestyle="--", linewidth=.85, label="0.980 target")
axes[0].set(xlim=(-.45, 2.45), ylim=(.969, .998), ylabel="Mean Recall@10", yticks=[.970, .980, .990])
axes[0].legend(frameon=False, ncols=3, loc="upper center", columnspacing=.9, handletextpad=.35)
memory = [row["peak_replacement_memory_mb"] for row in compacted]
bars = axes[1].bar(positions, memory, width=.55, color="white", edgecolor="black", linewidth=.9)
axes[1].bar_label(bars, labels=[f"{value:.1f}" for value in memory], label_type="center")
axes[1].axhline(120, color="black", linestyle="--", linewidth=.85, label="120 MiB limit")
axes[1].legend(frameon=False, loc="upper right")
axes[1].set(ylabel="Two-index memory (MiB)", ylim=(0, 193), yticks=[0, 40, 80, 120, 160])
for ax in axes:
    ax.set_xticks(positions, deleted)
    ax.set_xlabel("Deleted fraction")
save(fig, "maintenance")

fig, ax = plt.subplots(figsize=(3.46, 1.86))
paired_bars(ax, deleted, [row["compaction_time_sec"] for row in compacted],
            [row["rebuild_time_sec"] for row in rebuilt], ("Compaction", "Rebuild"), "Build time (s)", 10)
ax.set_xlabel("Deleted fraction")
save(fig, "maintenance_time")

fig, axes = plt.subplots(1, 2, figsize=(7, 2.22))
stages = ["Initial", "Insert", "Delete", "Compact"]
paired_bars(axes[0], stages, [row["assigned_forward_budget"]/1000 for row in streaming],
            [row["realized_directed_edges"]/1000 for row in streaming],
            ("Assigned quota", "Directed edges"), "Count (thousands)", 520)
horizontal_bars(axes[1], stages, [row["graph_memory_mb"] for row in streaming],
                "Graph allocation (MiB)", 4.6, ".2f", "Compact")
save(fig, "streaming")

fig, ax = plt.subplots(figsize=(3.46, 1.65))
partitions = ("evaluation", "selected")
values = np.array([cal[f"{partition}_mean"] for partition in partitions])
lower = np.array([cal[f"{partition}_low"] for partition in partitions])
upper = np.array([cal[f"{partition}_high"] for partition in partitions])
ax.errorbar(values, [0, 1], xerr=[values-lower, upper-values], color="black",
            marker="o", markersize=4, capsize=3, linestyle="none")
ax.axvline(.92, color="black", linestyle="--", linewidth=.85)
ax.set_yticks([0, 1], ["Held-out queries", "Selection score"])
ax.set_xticks([.92, .94, .96, .98, 1.0])
ax.set(xlabel="Recall@10 (95% interval)", xlim=(.911, 1.007), ylim=(-.45, 1.45))
save(fig, "calibration")

reduction=100*(1-mean("sq8","total_index_owned_mb")/mean("fp32","total_index_owned_mb"))
with (HERE/"metrics.tex").open("w",encoding="ascii") as out:
    for name,value in {
        "MemorySaved":f"{reduction:.1f}\\%",
        "FpRecall":f"{mean('fp32','recall_at_10'):.4f}",
        "SqRecall":f"{mean('sq8','recall_at_10'):.4f}",
        "SqFourRecall":f"{mean('sq4','recall_at_10'):.4f}",
        "FpOwned":f"{mean('fp32','total_index_owned_mb'):.2f}",
        "SqOwned":f"{mean('sq8','total_index_owned_mb'):.2f}",
        "SqFourOwned":f"{mean('sq4','total_index_owned_mb'):.2f}",
        "PrecisionLoss":f"{100*(mean('fp32','recall_at_10')-mean('sq8','recall_at_10')):.2f}",
        "CalChoice":f"$M={cal['m']}$, $e_c={cal['ef_construction']}$, $e_s={cal['ef_search']}$, {cal['precision']}",
        "CalSearchControl":"on" if cal["adaptive_search"] else "off",
        "CalMean":f"{cal['evaluation_mean']:.4f}",
        "CalLower":f"{cal['evaluation_low']:.4f}",
        "CalUpper":f"{cal['evaluation_high']:.4f}",
        "CalOwned":f"{cal['owned_mib']:.3f}",
        "CalPninety":f"{cal['p99_ms']:.3f}",
        "CalQps":f"{cal['qps']:.0f}",
    }.items():
        out.write(r"\newcommand" + "{\\" + name + "}{" + value + "}\n")
with (HERE/"precision_rows.tex").open("w",encoding="ascii") as out:
    out.write(r"\newcommand{\PrecisionRows}{%"+"\n")
    for m in modes:
        rc=fresh[m]["recall_at_10"];qps=fresh[m]["qps"]
        nums=[m.upper(),"$"+f"{rc['mean']:.4f}\\pm{rc['sd']:.4f}"+"$",
              "$"+f"{qps['mean']:.0f}\\pm{qps['sd']:.0f}"+"$"]
        nums += [f"{mean(m,k):.2f}" for k in ("logical_compressed_mb","total_index_owned_mb","process_working_set_mb","peak_working_set_mb")]
        out.write(" & ".join(nums)+r" \\%"+"\n")
    out.write("}\n")
files=sorted(DATA.glob("*.json"))
(HERE/"evidence_sha256.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+"\n")
