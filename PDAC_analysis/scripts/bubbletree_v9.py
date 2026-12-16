"""Report-focused scBubbleTree for the CS223 PDAC project.

Final visualization panels:
  tree | cell type | patient density | mean expression |
% expressing | predicted compound efficacy

Compound efficacy uses the existing Step 2 signature-reversal heuristic; it is
not a direct per-bubble pharmacologic response measurement.
Needs step 2 files in the same folder: compound_signatures.csv, liana_results.csv, differential_expression.csv

Run:
  python bubbletree_v9.py --step 1
  python bubbletree_v9.py --step 3
"""

import gc
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "processed_data/dataset_3_immune_celltypist.h5ad": dict(title="PDAC (dataset_3)", step2=True),
    "processed_data/human_cell_landscape_immune_celltypist.h5ad": dict(title="Human single cell (pancreas subset)", patient="donor_id"),
    "processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad": dict(title="Pancreas atlas (islet)", patient="donor_id"),
}
DEFAULTS = dict(celltype="cell_type_immune_refined", patient="Patient", condition="CONDITION", step2=False)

STEP = 3
K = 20
N_PCS = 30
MAX_DIAM = 18
MIN_PATIENT_FRAC = 0.05
SHOW_PATIENT_DENSITY = True
SHOW_PATIENT_WITHIN = False

LINEAGE_GENES = ["KRT19", "EPCAM", "COL1A1", "CD3E", "CD8A", "FOXP3", "CD68", "ITGAX"]
STEP3_TARGETS = ["S100P", "CLDN18", "CEACAM6", "TFF1", "MUC1"]
REFERENCE_ANTIGENS = ["GPC1"]   # named in the project brief (MUC1 is in STEP3_TARGETS)

# Step 2 inputs. Searched in output/step2, output/step3 and next to this script.
STEP2_FILES = dict(liana="liana_results.csv", de="differential_expression.csv", compounds="compound_signatures.csv")
CHECKPOINT_PAIRS = [("CD274", "PDCD1"), ("LGALS9", "HAVCR2"), ("HMGB1", "HAVCR2"), ("NECTIN2", "TIGIT"),
                    ("CDH1", "KLRG1"), ("HLA-DRA", "LAG3"), ("CD47", "SIRPA"), ("CD86", "CTLA4")]
LIANA_SENDERS = ["Malignant epithelial", "TAM"]
LIANA_RECEIVERS = ["CD8 T cell", "Treg", "TAM"]
TOP_COMPOUNDS = 5     # compounds carried into the bubble summary
MIN_DE_CELLS = 30     # warn if either side of the DE comparison has fewer cells
MALIGNANT_LABEL = "Malignant epithelial"
OFF_TARGET_LOG2 = 1.0

NORMAL_REF_PATHS = [
    ROOT / "output" / "step3" / "candidate_comparison.csv",
    Path(__file__).with_name("candidate_comparison.csv"),
]
NORMAL_COLS = {
    "HCL": "adult_hcl_max_pct_normal_supported",
    "Dev": "developmental_pancreas_max_pct_normal_supported",
}

GROUPS = {
    "CD8 T cell": ["Tcm/Naive cytotoxic T cells", "Tem/Temra cytotoxic T cells", "Tem/Trm cytotoxic T cells", "Trm cytotoxic T cells"],
    "CD4 T cell": ["Tcm/Naive helper T cells", "Tem/Effector helper T cells", "Tem/Effector helper T cells PD1+", "Follicular helper T cells", "Type 1 helper T cells", "Type 17 helper T cells", "Memory CD4+ cytotoxic T cells"],
    "Treg": ["Regulatory T cells", "Treg(diff)"],
    "TAM": ["Macrophages", "Alveolar macrophages", "Intermediate macrophages", "Intestinal macrophages", "Kidney-resident macrophages", "Kupffer cells", "Hofbauer cells", "Erythrophagocytic macrophages"],
    "Dendritic cell": ["DC", "DC1", "DC2", "DC3", "pDC", "Migratory DCs", "Transitional DC", "Cycling DCs"],
    "Dendritic precursor": ["DC precursor", "pDC precursor"],
    "B cell": ["B cells", "Age-associated B cells", "Cycling B cells", "Follicular B cells", "Germinal center B cells", "Memory B cells", "Naive B cells", "Proliferative germinal center B cells", "Transitional B cells", "Large pre-B cells", "Small pre-B cells", "Pre-pro-B cells", "Pro-B cells"],
    "NK cell": ["NK cells", "CD16+ NK cells", "CD16- NK cells", "Cycling NK cells", "Transitional NK"],
    "Monocyte": ["Monocytes", "Classical monocytes", "Non-classical monocytes", "Cycling monocytes"],
    "Monocyte-macrophage": ["Mono-mac"],
    "gamma-delta T cell": ["gamma-delta T cells", "CRTAM+ gamma-delta T cells", "Cycling gamma-delta T cells"],
    "MAIT cell": ["MAIT cells"], "NKT cell": ["NKT cells"], "Cycling T cell": ["Cycling T cells"],
    "Plasma cell": ["Plasma cells", "Plasmablasts"],
    "Ductal cell": ["Ductal cell type 1", "Ductal cell type 2", "Epithelial cells"],
    "Fibroblast": ["Fibroblast cell", "Fibroblasts"],
    "Endothelial cell": ["Endothelial cell", "Endothelial cells"],
    "Rare lymphoid": ["ETP", "Early lymphoid/T lymphoid", "Double-positive thymocytes", "ILC", "ILC3"],
    "Other myeloid": ["MNP", "Mast cells", "Myelocytes", "Megakaryocyte precursor"],
}
LABEL_TO_GROUP = {x: group for group, labels in GROUPS.items() for x in labels}
KEY_COLORS = {
    "Malignant epithelial": "#d62728", "CAF": "#1f77b4", "CD8 T cell": "#2ca02c",
    "Treg": "#9467bd", "TAM": "#ff7f0e", "Dendritic cell": "#e377c2",
    "Uncertain": "#b0b0b0", "Unassigned": "#b0b0b0",
}


def out_dir():
    return ROOT / "output" / f"bubbletree_v9_step{STEP}"


def get_expression(adata, genes):
    src = adata.raw if adata.raw is not None else adata
    genes = list(dict.fromkeys(genes))
    present = [g for g in genes if g in src.var_names]
    missing = [g for g in genes if g not in present]
    if missing:
        print(f"  [warn] genes not found: {missing}")
    if not present:
        return pd.DataFrame(index=range(adata.n_obs))
    x = src[:, present].X
    x = (x.toarray() if hasattr(x, "toarray") else np.asarray(x)).astype(float)
    head = src.X[:200]
    head = head.toarray() if hasattr(head, "toarray") else np.asarray(head)
    if head.min() >= 0 and np.allclose(head, np.round(head)):
        total = np.asarray(src.X.sum(axis=1)).ravel()
        x = np.log1p(x * (1e4 / np.maximum(total, 1))[:, None])
    return pd.DataFrame(x, columns=present)

def build_bubbles(embedding):
    raw = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(embedding)
    by_size = pd.Series(raw).value_counts().index
    labels = pd.Series(raw).map({old: new for new, old in enumerate(by_size)}).to_numpy()
    centroids = np.vstack([embedding[labels == b].mean(axis=0) for b in range(len(by_size))])
    return labels, dendrogram(linkage(centroids, method="ward"), no_plot=True)

def find_file(name):
    search_dirs = (
        ROOT / "output" / "step2a" / "dataset_3",
        ROOT / "output" / "step2b" / "dataset_3" / "sigcom_lincs",
        ROOT / "output" / "step2b" / "dataset_3",
        ROOT / "output" / "step3b" / "normal_reference_screening",
        
        Path(__file__).parent,
    )
    for d in search_dirs:
        if (d / name).exists():
            return d / name
    print(f"  [warn] {name} not found; the matching Step 2 outputs are skipped")

def load_signature(path):
    """Up/down gene lists from differential_expression.csv; warns when the DE groups are tiny."""
    de = pd.read_csv(path)
    sel = de[de["passes_signature_filters"]]
    up = sel.loc[sel.selected_direction == "up", "gene"].tolist()
    down = sel.loc[sel.selected_direction == "down", "gene"].tolist()
    n = lambda c, f: (de[c] / de[f]).replace([np.inf, -np.inf], np.nan).median()
    n_t, n_n = n("n_expressed_T", "fraction_expressed_T"), n("n_expressed_N", "fraction_expressed_N")
    print(f"  signature: {len(up)} up / {len(down)} down genes, ~{n_t:.0f} tumor vs ~{n_n:.0f} normal cells")
    if min(n_t, n_n) < MIN_DE_CELLS:
        print(f"  [warn] one DE group has < {MIN_DE_CELLS} cells; treat the signature as unreliable")
    return up, down

def signature_scores(expr, labels, idx, up, down):
    """Per-bubble mean z-score (z over all cells) of the up and down genes; net = up - down."""
    up, down = [g for g in up if g in expr.columns], [g for g in down if g in expr.columns]
    genes = up + down
    z = (expr[genes].groupby(labels).mean().reindex(idx) - expr[genes].mean()) / expr[genes].std().replace(0, np.nan)
    sig = pd.DataFrame({"up genes": z[up].mean(axis=1), "down genes": z[down].mean(axis=1)})
    sig["net (up-down)"] = sig["up genes"] - sig["down genes"]
    return sig, z, up, down

def compound_benefit(net, path):
    """Heuristic bubble x compound table: scaled positive net signature score x compound reversal score.
    It ranks bubbles by how much of the target signature they carry; it is not a per-bubble L1000 query."""
    c = pd.read_csv(path).sort_values("reversal_rank").drop_duplicates("pert_desc").head(TOP_COMPOUNDS)
    w = net.clip(lower=0)
    w = w / w.max() if w.max() > 0 else w
    return pd.DataFrame({f"benefit: {r.pert_desc} ({r.cell_id})": w * r.score for r in c.itertuples()})


def panel_width(n, per_col, minimum=0.8):
    return max(minimum, per_col * n)


def draw_tiles(ax, frac, title, scale=False):
    v = frac.to_numpy(float) * 100
    vmax = max(5, float(np.ceil(v.max() / 5) * 5)) if scale else 100
    im = ax.imshow(v, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=vmax)
    if frac.shape[1] <= 30:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=5)
    ax.set_xticks(range(frac.shape[1]))
    ax.set_xticklabels(frac.columns, rotation=90, fontsize=6)
    ax.set_title(title, fontsize=9, pad=16)
    cb = plt.colorbar(im, cax=ax.inset_axes([0.1, 1.01, 0.8, 0.012]), orientation="horizontal")
    cb.set_ticks([0, vmax / 2, vmax]); cb.ax.tick_params(labelsize=5); cb.ax.xaxis.set_ticks_position("top")
    ax.tick_params(left=False, labelleft=False)


def draw_heat(ax, df, title, pct=False):
    v = df.to_numpy(float)
    if pct:
        scaled = np.clip(v / 100, 0, 1)
    else:
        lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
        scaled = (v - lo) / np.where(hi - lo == 0, 1, hi - lo)
    ax.imshow(scaled, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if not np.isnan(v[i, j]):
                txt = f"{v[i, j]:.1f}" if pct else f"{v[i, j]:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5,
                        color="white" if scaled[i, j] < 0.6 else "black")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels(df.columns, rotation=90, fontsize=6)
    ax.set_title(title, fontsize=9)
    ax.tick_params(left=False, labelleft=False)


def palette(types):
    spare = iter(plt.get_cmap("Set3").colors * 3)
    return {t: KEY_COLORS.get(t) or next(spare) for t in types}


def plot_tree(tree, counts, majority, panels, title):
    order = tree["leaves"]
    widths = [3] + [p["width"] for p in panels]
    fig, axes = plt.subplots(1, len(widths), sharey=True, squeeze=False,
                             gridspec_kw=dict(width_ratios=widths, wspace=0.08),
                             figsize=(sum(widths) * 1.15 + 4, max(7, 0.3 * len(counts) + 3)))
    axes = axes[0]
    ax = axes[0]
    dmax = max(max(x) for x in tree["dcoord"])
    for ic, dc in zip(tree["icoord"], tree["dcoord"]):
        ax.plot(dc, (np.array(ic) - 5) / 10, color="black", lw=0.8)
    n_order = counts.loc[order].to_numpy()
    diam = lambda n: MAX_DIAM * n / n_order.max()
    pal = palette(sorted(set(majority)))
    ax.scatter(np.zeros(len(counts)), range(len(counts)), s=diam(n_order) ** 2,
               c=[pal[majority[b]] for b in order], edgecolors="black", linewidths=0.8, zorder=3)
    pct = 100 * counts / counts.sum()
    for i, b in enumerate(order):
        ax.text(-0.13 * dmax, i, f"{b} ({counts[b]}, {pct[b]:.1f}%)", va="center", fontsize=7)
    ax.set_xlim(dmax * 1.03, -0.6 * dmax); ax.set_ylim(len(counts) - 0.5, -0.5)
    ax.set_title("Bubble tree\n(radius proportional to #cells)", fontsize=9, pad=16)
    ax.set_xlabel("Ward distance (centroids)", fontsize=8); ax.tick_params(left=False, labelleft=False)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)

    for ax, p in zip(axes[1:], panels):
        if p["kind"] == "tiles":
            draw_tiles(ax, p["data"].loc[order], p["title"], p.get("scale", False))
        else:
            draw_heat(ax, p["data"].loc[order], p["title"], p.get("pct", False))

    w, h = fig.get_size_inches(); fig.suptitle(title, fontsize=13, y=1 - 0.15 / h)
    fig.legend(handles=[Patch(color=c, label=n) for n, c in pal.items()], loc="center right",
               fontsize=7, title="majority cell type", frameon=False)
    refs = [float(f"{n_order.max() * f:.2g}") for f in (0.25, 0.5, 1)]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="black",
                               markersize=diam(r), label=f"{int(r)}") for r in refs],
               title="Cells", loc="lower left", ncol=3, bbox_to_anchor=(0.02, 0.005), frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.01, right=1 - 2.4 / w, top=1 - 1.5 / h, bottom=2.6 / h)
    return fig


def run(path):
    stem = path.stem
    cfg = {**DEFAULTS, "title": stem, **next((v for p, v in FILES.items() if Path(p).stem == stem), {})}
    print(f"\n=== {stem} ===")
    adata = sc.read_h5ad(path); obs = adata.obs
    if cfg["celltype"] not in obs.columns:
        raise ValueError(f"obs column '{cfg['celltype']}' missing")

    # Bubble-tree engine: low-dimensional embedding -> bubbles -> Ward dendrogram.
    fine = obs[cfg["celltype"]].astype(str)
    group = fine.map(LABEL_TO_GROUP).fillna(fine).to_numpy()
    key = next((k for k in ("X_pca_harmony", "X_pca") if k in adata.obsm), None)
    if key is None:
        raise ValueError("Neither X_pca_harmony nor X_pca found")
    labels, tree = build_bubbles(np.asarray(adata.obsm[key])[:, :N_PCS])
    idx = range(int(labels.max()) + 1)
    counts = pd.Series(labels).value_counts().reindex(idx)

    # Cell-type context is retained because it makes each response niche interpretable.
    cats = {"cell type": group}
    if cfg["patient"] in obs.columns:
        cats["patient"] = obs[cfg["patient"]].astype(str).to_numpy()
    tabs = {n: pd.crosstab(labels, v).reindex(idx, fill_value=0) for n, v in cats.items()}
    fracs = {n: t.div(t.sum(axis=1), axis=0) for n, t in tabs.items()}
    majority = fracs["cell type"].idxmax(axis=1)
    purity = fracs["cell type"].max(axis=1)

    panels = [
        dict(
            kind="tiles",
            data=fracs["cell type"],
            title="Cell type [%]\nof each bubble",
            width=panel_width(fracs["cell type"].shape[1], 0.20),
        )
    ]

    # Patient density: for each patient, what percentage of that patient's cells fall in each bubble?
    n_patients = np.full(len(counts), np.nan)
    if "patient" in tabs:
        t = tabs["patient"]
        t = t[t.sum().sort_values(ascending=False).index]
        within = t.div(t.sum(axis=1), axis=0)
        share = t.div(t.sum(axis=0), axis=1)
        share = share.rename(columns=lambda c: f"{c} (n={t[c].sum()})")
        n_patients = (within >= MIN_PATIENT_FRAC).sum(axis=1).to_numpy()
        panels.append(
            dict(
                kind="tiles",
                data=share,
                scale=True,
                title="Patient cell density [%]\nof each patient's cells",
                width=panel_width(t.shape[1], 0.10, 2.2),
            )
        )

    # Add condition metadata
    if cfg["condition"] in obs.columns:
        cats["condition"] = obs[cfg["condition"]].astype(str).to_numpy()

    tabs = {
        n: pd.crosstab(labels, v).reindex(idx, fill_value=0)
        for n, v in cats.items()
    }
    fracs = {
        n: t.div(t.sum(axis=1), axis=0)
        for n, t in tabs.items()
    }

    # Add condition panel
    if "condition" in fracs:
        panels.append(
            dict(
                kind="tiles",
                data=fracs["condition"],
                title="Condition [%]\nof each bubble",
                width=panel_width(
                    fracs["condition"].shape[1],
                    0.24,
                    1.2,
                ),
            )
        )

    # Add checkpoint-pair co-expression panel
    if STEP == 3:
        checkpoint_genes = sorted({
            gene
            for pair in CHECKPOINT_PAIRS
            for gene in pair
        })

        checkpoint_expr = get_expression(adata, checkpoint_genes)
        checkpoint_pairs = {}

        for ligand, receptor in CHECKPOINT_PAIRS:
            if (
                ligand in checkpoint_expr.columns
                and receptor in checkpoint_expr.columns
            ):
                pair_name = f"{ligand}/{receptor}"

                pair_values = np.minimum(
                    checkpoint_expr[ligand].to_numpy(),
                    checkpoint_expr[receptor].to_numpy(),
                )

                checkpoint_pairs[pair_name] = (
                    pd.Series(pair_values, index=labels)
                    .groupby(level=0)
                    .mean()
                    .reindex(idx)
                )

        if checkpoint_pairs:
            checkpoint_panel = pd.DataFrame(
                checkpoint_pairs,
                index=idx,
            )

            panels.append(
                dict(
                    kind="heat",
                    data=checkpoint_panel,
                    title=(
                        "Checkpoint-pair co-expression proxy\n"
                        "min ligand/receptor log-norm expression"
                    ),
                    width=panel_width(
                        checkpoint_panel.shape[1],
                        0.42,
                        1.8,
                    ),
                )
            )

    # report targets is which genes are included in the bubbletree
    report_targets = ["MUC1", "GPC1", "CLDN18", "CEACAM6",]
    step2 = STEP == 3 and cfg["step2"]
    de_path = find_file(STEP2_FILES["de"]) if step2 else None
    up, down = load_signature(de_path) if de_path else ([], [])
    expr = get_expression(adata, report_targets + up + down)
    target_genes = [g for g in report_targets if g in expr.columns]
    available_targets = [g for g in report_targets if g in expr.columns]

    missing_targets = [g for g in report_targets if g not in expr.columns]
    if missing_targets:
        print(f"  [warn] report targets not found: {missing_targets}")

    if not available_targets:
        raise ValueError("No report target genes available for plotting")

    target_expr = expr[available_targets]
    means = (target_expr.groupby(labels).mean().reindex(idx))

    pct_on = ((target_expr > 0).groupby(labels).mean().mul(100).reindex(idx))

    if target_genes:
        panels.append(
            dict(
                kind="heat",
                data=means[available_targets],
                title="Target antigens\nmean log-norm expr.",
                width=panel_width(len(target_genes), 0.45, 1.5),
            )
        )

    # Normal-reference concern computed from Step 3b's gene-level screen
    # and weighted by each bubble's target-antigen expression.
    normal_risk = None
    if step2:
        reference_path = find_file("candidate_comparison.csv")
        if reference_path:
            reference = pd.read_csv(reference_path)
            reference_cols = [c for c in NORMAL_COLS.values() if c in reference.columns]
            if "gene" in reference and reference_cols:
                normal_by_gene = reference.set_index("gene")[reference_cols].max(axis=1)
                risk_genes = [g for g in available_targets if g in normal_by_gene.index]
                if risk_genes:
                    weights = pct_on[risk_genes].to_numpy(float)
                    risks = normal_by_gene.reindex(risk_genes).to_numpy(float)
                    denominator = weights.sum(axis=1)
                    values = np.divide(
                        (weights * risks[None, :]).sum(axis=1),
                        denominator,
                        out=np.full(len(weights), np.nan),
                        where=denominator > 0,
                    )
                    normal_risk = pd.DataFrame(
                        {"weighted normal detection [%]": values}, index=idx
                    )
                    panels.append(
                        dict(
                            kind="heat",
                            data=normal_risk,
                            pct=True,
                            title="Normal-reference detection\nweighted by target expression",
                            width=1.35,
                        )
                    )
    if target_genes:    
        panels.append(
            dict(
                kind="heat",
                data=pct_on[available_targets],
                pct=True,
                title="Target antigens\n% cells expressing",
                width=panel_width(len(available_targets), 0.45, 1.5),
            )
        )

    # compound efficacy panel uses the existing Step 2 reversal-score heuristic:
    # positive bubble signature burden x compound reversal score.
    sig = None
    compound_scores = None
    if up or down:
        signature_expr = expr[up + down]
        sig, z, up, down = signature_scores(signature_expr, labels, idx, up, down)
        comp_path = find_file(STEP2_FILES["compounds"])
        if comp_path:
            compound_scores = compound_benefit(sig["net (up-down)"], comp_path)
            compound_scores = compound_scores.rename(
                columns=lambda c: c.replace("benefit: ", "")
            )
            panels.append(
                dict(
                    kind="heat",
                    data=compound_scores,
                    title="Predicted compound efficacy\n(signature-reversal heuristic)",
                    width=panel_width(compound_scores.shape[1], 0.42, 2.0),
                )
            )

    output = out_dir(); output.mkdir(parents=True, exist_ok=True)
    fig = plot_tree(
        tree,
        counts,
        majority,
        panels,
        f"scBubbleTree report - {cfg['title']} ({len(counts)} bubbles, {adata.n_obs} cells)",
    )
    fig.savefig(output / f"{stem}_scBubbleTree_report.png", dpi=180)
    plt.close(fig)

    # compact summary for downstream analysis.
    summary = pd.DataFrame({
        "dataset": stem,
        "bubble_id": list(idx),
        "n_cells": counts.to_numpy(),
        "pct": (100 * counts / counts.sum()).round(1).to_numpy(),
        "majority_cell_type": majority.to_numpy(),
        "purity": purity.to_numpy(),
        "n_patients_ge5pct": n_patients,
    })
    for g in target_genes:
        summary[f"mean_{g}"] = means[g].to_numpy()
        summary[f"pct_expressing_{g}"] = pct_on[g].to_numpy()
    if normal_risk is not None:
        summary[
        "weighted_max_normal_reference_detection_pct"] = normal_risk.iloc[:, 0].to_numpy()
    if compound_scores is not None:
        for c, v in compound_scores.items():
            summary[f"predicted_efficacy: {c}"] = v.to_numpy()
    summary.to_csv(output / f"{stem}_bubble_summary_report.csv", index=False)

    # cell-level mapping for tracing a bubble back to cells.
    pd.DataFrame({
        "barcode": adata.obs_names,
        "bubble": labels,
        "cell_type": fine.to_numpy(),
        "cell_group": group,
        **({"patient": cats["patient"]} if "patient" in cats else {}),
    }).to_csv(output / f"{stem}_cell_to_bubble.csv", index=False)

    print(f"  saved report outputs to {output}")
    return summary


def main():
    global STEP
    args = sys.argv[1:]
    if "--step" in args:
        i = args.index("--step"); STEP = int(args[i + 1]); del args[i:i + 2]
    if STEP not in (1, 3): sys.exit("STEP must be 1 or 3")
    files = [Path(p) for p in args] or [ROOT / p for p in FILES]
    if missing := [str(f) for f in files if not f.exists()]: sys.exit(f"Missing input files: {missing}")
    summaries = []
    for f in files:
        try: summaries.append(run(f))
        except Exception:
            print(f"[ERROR] {f.name}"); traceback.print_exc()
        finally:
            plt.close("all"); gc.collect()
    if summaries:
        out_dir().mkdir(parents=True, exist_ok=True)
        pd.concat(summaries, ignore_index=True).to_csv(out_dir() / f"all_datasets_bubble_summary_step{STEP}.csv", index=False)


if __name__ == "__main__":
    main()
