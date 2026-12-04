import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

plt.rc("text", usetex=True)
plt.rc("font", family="serif", size=8.5)
mpl.rcParams.update({
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 0.7,
})
B = (4 / 256, 87 / 256, 172 / 256)
G = (55 / 256, 189 / 256, 121 / 256)
SLATE = (122 / 256, 166 / 256, 214 / 256)

R, OUT = Path("results"), Path("report")
base = json.load(open(R / "baselines.json"))
cvt = json.load(open(R / "cv_time_clamped.json"))
bins = json.load(open(R / "eval_bins.json"))
mudist = json.load(open(R / "mu_dist.json"))


def load_synth(name):
    rows = [r for r in map(json.loads, open(R / name / "synth.jsonl")) if r["lut"] > 0]
    rows.sort(key=lambda r: r["lut"])
    return rows


def val_front(rows):
    front, best = [], float("inf")
    for r in rows:
        if r["val_rmse"] < best:
            best = r["val_rmse"]
            front.append(r)
    return front


def pick_lut(name, lut):
    return next(r for r in load_synth(name) if r["lut"] == lut)


def load_flt(name):
    return json.load(open(R / name / "result.json"))["best"]


f_hgq1 = val_front(load_synth("hgq_main_k48_s1"))
f_lut1 = val_front(load_synth("hgqlut_main_w8_k32_s1"))

flt = load_flt("float_main")["test_rmse"]
lim = base["main"]["oracle_train_prior"]["rmse"]
npv_lin = base["main"]["npv_linear"]["rmse"]
npv_lut = base["main"]["npv_lut"]["rmse"]

fig, ax = plt.subplots(figsize=(5.5, 2.30))
ax.axhspan(3.65, lim, color="0.93", lw=0, zorder=0)
ax.axhline(npv_lin, ls="--", c="0.35", lw=0.9, zorder=1)
ax.axhline(flt, ls="--", c=G, lw=1.1, zorder=1)
ax.axhline(lim, ls=":", c="0.2", lw=0.9, zorder=1)
ax.text(8.5e4, npv_lin - 0.02, rf"vertex counting, linear ({npv_lin:.2f})", ha="right", va="top", fontsize=6.8, color="0.35")
ax.text(65, flt - 0.015, rf"full-precision DeepSets ({flt:.2f})", ha="left", va="top", fontsize=6.8, color=G)
ax.text(65, lim + 0.015, rf"Poisson limit, train prior ({lim:.2f})", ha="left", va="bottom", fontsize=6.8, color="0.2")

ax.plot([r["lut"] for r in f_hgq1], [r["test_rmse"] for r in f_hgq1], "o-", c=B, ms=4.0, lw=1.5, zorder=3,
        label=r"HGQ \texttt{QDense} ($w{=}16, K{=}48$)")
ax.plot([r["lut"] for r in f_lut1], [r["test_rmse"] for r in f_lut1], "s-", c=G, ms=4.2, lw=1.6, zorder=4,
        label=r"HGQ-LUT \texttt{QDenseT} ($w{=}8, K{=}32$)")
ax.plot(77, npv_lut, "D", c="0.25", ms=5.2, mec="k", mew=0.5, zorder=5,
        label=r"$E[\mu\,|\,N_\mathrm{PV}]$ LUT (77 LUTs)")

annots = [
    (77, npv_lut, r"77 LUT, 5\,ns, 34\,pJ", (6, 9), "left", "bottom"),
    (1676, pick_lut("hgqlut_main_w8_k32_s1", 1676)["test_rmse"], r"1.7k, 15\,ns, 80\,pJ", (-16, -6), "right", "top"),
    (6793, pick_lut("hgqlut_main_w8_k32_s1", 6793)["test_rmse"], r"6.8k, 20\,ns, 685\,pJ", (0, -20), "center", "top"),
    (39790, pick_lut("hgq_main_k48_s1", 39790)["test_rmse"], r"40k, 25\,ns", (-2, 16), "right", "bottom"),
]
for x, y, txt, off, ha, va in annots:
    ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, ha=ha, va=va, color="0.15",
                arrowprops=dict(arrowstyle="-", lw=0.45, color="0.45"))

ax.set_xscale("log")
ax.set_xlim(55, 1.0e5)
ax.set_ylim(3.72, 5.15)
ax.tick_params(which="major", length=3.5)
ax.tick_params(which="minor", length=1.8)
ax.set_xlabel(r"FPGA cost (LUTs, Yosys \texttt{synth\_xilinx}, 0 DSPs)")
ax.set_ylabel(r"test RMSE on $\mu$ (collisions)")
ax.legend(fontsize=6.6, loc="upper right", frameon=False, ncol=1, labelspacing=0.35, handlelength=1.8)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_pareto.pdf", bbox_inches="tight")
plt.close(fig)

fig, ax1 = plt.subplots(figsize=(3.9, 1.75))
sc_x = [4, 7, 14, 28, 63, 126]
sc_r = [load_flt(n) for n in ["float_scale4", "float_scale7", "float_scale14", "float_scale28", "float_scale63", "float_main"]]
ys = [d["test_rmse"] for d in sc_r]
lo = [d["test_rmse"] - d["test_ci"][0] for d in sc_r]
hi = [d["test_ci"][1] - d["test_rmse"] for d in sc_r]
ax1.axhline(npv_lin, ls="--", c="0.4", lw=0.9)
ax1.axhline(lim, ls=":", c="0.2", lw=0.9)
ax1.errorbar(sc_x, ys, yerr=[lo, hi], fmt="o-", c=B, ms=4.0, lw=1.4, capsize=2.5, elinewidth=0.85)
lbl_offs = [(0, -11), (0, 8), (0, -11), (0, -11), (0, -11), (-4, -11)]
for x, y, off in zip(sc_x, ys, lbl_offs):
    ax1.annotate(f"{y:.2f}", (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=6.5, color=B)
ax1.text(145, npv_lin + 0.03, r"$N_\mathrm{PV}$ linear (4.66)", ha="right", va="bottom", fontsize=6.5, color="0.4")
ax1.text(145, lim + 0.02, r"Poisson limit (3.81)", ha="right", va="bottom", fontsize=6.5, color="0.2")
ax1.set_xscale("log")
ax1.set_xticks(sc_x)
ax1.set_xticklabels(["4\n(1M)", "7\n(1.6M)", "14\n(3.6M)", "28\n(7.2M)", "63\n(15M)", "126\n(29M)"], fontsize=6.8)
ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax1.set_xlim(3.1, 165)
ax1.set_ylim(3.75, 5.18)
ax1.set_xlabel(r"training runs (events)")
ax1.set_ylabel(r"test RMSE on $\mu$")
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_scaling.pdf", bbox_inches="tight")
plt.close(fig)

hw_main = pick_lut("hgqlut_main_w8_k32_s1", 2567)
hw_time = pick_lut("hgqlut_time_w8_k32", 3371)
hw_time_rev = pick_lut("hgqlut_time_rev_w8_k32", 2782)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.42), gridspec_kw={"width_ratios": [1.0, 1.38]}, sharey=True)

m_labels = [
    r"$N_\mathrm{PV}$" "\n" r"lin.",
    r"$n_\mathrm{trk}$" "\n" r"only",
    r"$(z,$" "\n" r"$n_\mathrm{trk})$",
    r"$(x,y,$" "\n" r"$n_\mathrm{trk})$",
    r"all" "\n" r"feat.",
    r"Pois." "\n" r"limit",
]
m_vals = [
    npv_lin,
    load_flt("float_ablate_ntrk")["test_rmse"],
    load_flt("float_ablate_zntrk")["test_rmse"],
    load_flt("float_ablate_xyntrk")["test_rmse"],
    flt,
    lim,
]
m_cis = [
    base["main"]["npv_linear"]["ci"],
    load_flt("float_ablate_ntrk")["test_ci"],
    load_flt("float_ablate_zntrk")["test_ci"],
    load_flt("float_ablate_xyntrk")["test_ci"],
    load_flt("float_main")["test_ci"],
    base["main"]["oracle_train_prior"]["ci"],
]
m_lo = [v - c[0] for v, c in zip(m_vals, m_cis)]
m_hi = [c[1] - v for v, c in zip(m_vals, m_cis)]
m_cols = ["0.52", SLATE, SLATE, B, B, "0.18"]

x1 = np.arange(len(m_labels))
ax1.bar(x1, m_vals, width=0.58, color=m_cols, alpha=0.95, yerr=[m_lo, m_hi],
        capsize=2.0, error_kw={"lw": 0.75, "ecolor": "0.2"}, zorder=2)
ax1.axhline(npv_lin, ls="--", c="0.58", lw=0.65, zorder=1)
ax1.axhline(lim, ls=":", c="0.30", lw=0.75, zorder=1)
for xi, v, hi in zip(x1, m_vals, m_hi):
    ax1.text(xi, v + hi + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="0.10",
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.92), zorder=5)
ax1.set_xticks(x1)
ax1.set_xticklabels(m_labels, fontsize=6.1)
ax1.set_ylabel(r"test RMSE on $\mu$ (collisions)")
ax1.set_title(r"(a) Feature ablation (main split)", fontsize=8.0, pad=4)

groups = [r"Early $\to$ Late" "\n" r"($+4.7\,\mu$ shift)", r"Late $\to$ Early" "\n" r"($-4.7\,\mu$ shift)"]
x2 = np.array([0.0, 1.24])
w = 0.175
step = 0.238
offsets = [-1.5 * step, -0.5 * step, 0.5 * step, 1.5 * step]

models = [
    (r"$N_\mathrm{PV}$ linear",     "0.52", npv_lin,              [base["time"]["npv_linear"]["rmse"],         base["time_rev"]["npv_linear"]["rmse"]]),
    (r"HGQ-LUT ($\sim$3k)",         G,      hw_main["test_rmse"], [hw_time["test_rmse"],                       hw_time_rev["test_rmse"]]),
    (r"Float DeepSets",             B,      flt,                  [cvt["time"]["rmse"],                        cvt["time_rev"]["rmse"]]),
    (r"Poisson limit",              "0.18", lim,                  [base["time"]["oracle_train_prior"]["rmse"], base["time_rev"]["oracle_train_prior"]["rmse"]]),
]

for off, (lbl, col, orig, shifted) in zip(offsets, models):
    xs = x2 + off
    ax2.bar(xs, [orig, orig], width=w, color=col, alpha=0.95, edgecolor="none", label=lbl, zorder=2)
    deltas = [s - orig for s in shifted]
    tint = tuple(c * 0.20 + 0.80 for c in mpl.colors.to_rgb(col))
    ax2.bar(xs, deltas, bottom=[orig, orig], width=w, facecolor=tint, edgecolor=col,
            linestyle="--", linewidth=0.95, hatch="////", zorder=3)
    for xi, s, d in zip(xs, shifted, deltas):
        ax2.text(xi, s + 0.08, f"+{d:.2f}", ha="center", va="bottom", fontsize=5.4, color="0.10",
                 bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.9), zorder=5)

drift_patch = mpatches.Patch(facecolor="0.90", edgecolor="0.35", linestyle="--", linewidth=0.9,
                             hatch="////", label=r"$+\Delta$ vs.\ main")
handles, labels_leg = ax2.get_legend_handles_labels()
handles.append(drift_patch)
labels_leg.append(r"$+\Delta$ vs.\ main")

ax2.set_xticks(x2)
ax2.set_xticklabels(groups, fontsize=6.9)
ax2.set_xlim(-0.56, 1.80)
ax2.set_ylim(3.0, 6.65)
ax2.set_title(r"(b) Chronological 90/90 time drift", fontsize=8.0, pad=4)

fig.legend(handles=handles, labels=labels_leg, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=5, fontsize=5.8, frameon=False, columnspacing=0.8, handlelength=1.3, handletextpad=0.35)

fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.3)
fig.savefig(OUT / "fig_ablation_chrono.pdf", bbox_inches="tight")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.18))
curves = [
    ("npv_lut",            r"$N_\mathrm{PV}$ LUT (77)", "0.35", "--"),
    ("hgqlut_2567",        r"HGQ-LUT (2.6k)",           G,      "-"),
    ("float_main",         r"Float DeepSets",           B,      "-"),
    ("oracle_train_prior", r"Poisson limit",            "0.05", ":"),
]
for key, lbl, col, ls in curves:
    b = bins[key]["bins"]
    xs = [lo + 1.0 for lo, v in zip(b["lo"], b["rmse"]) if v is not None]
    rs = [v for v in b["rmse"] if v is not None]
    ax1.plot(xs, rs, ls=ls, c=col, lw=1.45, label=lbl)

ax1.set_xlabel(r"true pileup $\mu$")
ax1.set_ylabel(r"bin RMSE on $\mu$ (collisions)")
ax1.set_xlim(10, 44.5)
ax1.set_ylim(2.4, 10.9)
ax1.set_yticks([3, 4, 5, 6, 7, 8, 9, 10])
ax1.set_title(r"(a) Per-bin RMSE vs.\ $\mu$", fontsize=8.0, pad=3)

kx = mudist["kde_x"]
ax2.fill_between(kx, 0, mudist["kde"]["actual"], color="0.88", edgecolor="0.62", lw=0.75, zorder=1,
                 label=r"Actual test $\mu$")
dist_curves = [
    ("npv_lut",     "0.35", "--", 1.35),
    ("hgqlut_2567", G,      "-",  1.45),
    ("float_main",  B,      "-",  1.45),
    ("oracle",      "0.05", ":",  1.75),
]
for key, col, ls, lw in dist_curves:
    ax2.plot(kx, mudist["kde"][key], ls=ls, c=col, lw=lw, zorder=3)

ax2.set_xlim(10, 44.5)
ax2.set_ylim(0, 0.088)
ax2.set_xlabel(r"pileup $\mu$ or predicted $\hat\mu$")
ax2.set_ylabel(r"probability density")
ax2.set_title(r"(b) Actual vs.\ predicted $\mu$ distributions", fontsize=8.0, pad=3)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
fig.legend(h2 + h1, l2 + l1, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=5, fontsize=5.9, frameon=False, columnspacing=0.9, handlelength=1.5, handletextpad=0.4)

fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.3, w_pad=1.0)
fig.savefig(OUT / "fig_error_mu.pdf", bbox_inches="tight")
plt.close(fig)
