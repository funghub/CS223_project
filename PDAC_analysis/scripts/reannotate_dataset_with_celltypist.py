"""Reannotate immune candidates in any or all three datasets with CellTypist.

Run: python code/reannotate_dataset3_immune_celltypist.py
Only the other two: add --datasets human_cell_landscape pancreas
Inspect inputs without predicting or writing: add --dry-run
Existing output H5ADs are skipped unless --overwrite is supplied.
Original labels, expression matrices, embeddings, and the source file are kept.
The first run downloads only the named public model; expression is never uploaded.
Requires: celltypist, anndata, h5py, numpy, pandas, scipy, matplotlib.
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "Immune_All_Low.pkl"
# Use broad ORIGINAL identities, not the earlier inferred CD8 cluster labels.
DATASETS = {
    "dataset_3": {
         "input_stem": "dataset_3", "output_stem": "dataset_3",
         "immune_labels": {"T cell", "B cell", "Macrophage cell"},
     },
    "human_cell_landscape": {
        "input_stem": "human_cell_landscape_at single_cell_level",
        "output_stem": "human_cell_landscape",
        "immune_labels": {
            "innate lymphoid cell", "myeloid cell", "thymocyte", "microglial cell",
            "professional antigen presenting cell", "hematopoietic cell",
            "hematopoietic stem cell"},
     },
    "pancreas": {
        "input_stem": "Pancreas_Automatic_cell_type",
        "output_stem": "Pancreas_Automatic_cell_type",
        "immune_labels": {"Macrophages"},
     },
}
PREVIOUS_IMMUNE_LABELS = {"CD8 T cell", "T cell", "Treg", "TAM", "Macrophage", "Dendritic cell", "B cell"}
MIN_CONFIDENCE = 0.5
PANELS = {
    "T": ["CD3D", "CD3E", "CD3G", "CD2", "CD7", "CD247", "LCK"],
    "CD8": ["CD8A", "CD8B"],
    "CD4_Treg": ["CD4", "FOXP3", "IL2RA", "CTLA4"],
    "NK": ["NKG7", "GNLY", "KLRD1", "FCGR3A"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN"],
    "Myeloid": ["LYZ", "LST1", "TYROBP", "CD68", "C1QA", "CD1C", "FCER1A"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1"],
    "Acinar": ["PRSS1", "CPA1", "CTRB1", "CTRB2", "REG1A", "AMY2A"],
}
NOTES = (
    "Per-cell best-match predictions; majority voting is disabled. Original "
    "dataset-specific immune/hematopoietic labels select candidates, so cells missed by those "
    "original labels are not automatically recovered. Confidence is the maximum "
    "CellTypist sigmoid score, not a guarantee of correctness. Review flags and "
    "the 0.5 confidence cutoff are descriptive heuristics, not validated QC filters. "
    "Absence of a marker can reflect dropout; pancreatic marker signal does not "
    "distinguish ambient RNA from doublets. No cells are removed. Suppression or "
    "exhaustion is not established by this reannotation."
)


def save_json(output_dir, name, value):
    (output_dir / name).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def save_figure(fig, name, output_dir):
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def load_model(name):
    os.environ.setdefault("CELLTYPIST_FOLDER", str(ROOT / "output" / "step1" / "celltypist_models"))
    try:
        import celltypist
        from celltypist import models
    except ModuleNotFoundError as exc:
        raise SystemExit("Install dependencies in this Python environment: python -m pip install celltypist") from exc
    path = Path(name)
    if not path.is_file():
        path = Path(models.get_model_path(name))
        if not path.is_file():
            logging.info("Downloading public model %s (no expression data are uploaded).", name)
            models.download_models(model=name)
    if not path.is_file():
        raise FileNotFoundError(f"Model not available: {path}. Retry with internet access or pass --model PATH.")
    # An explicit POSIX path avoids CellTypist's download-all-models fallback.
    model = models.Model.load(model=path.resolve().as_posix())
    return celltypist, model, path


def marker_evidence(immune):
    genes = [g for panel in PANELS.values() for g in panel if g in immune.var_names]
    x = immune[:, genes].X
    marker_log = pd.DataFrame(x.toarray() if sparse.issparse(x) else x,
                              index=immune.obs_names, columns=genes)
    evidence = pd.DataFrame(index=immune.obs_names)
    for label, panel in PANELS.items():
        present = [g for g in panel if g in marker_log]
        evidence[f"marker_{label}_n"] = marker_log[present].gt(0).sum(axis=1)
        evidence[f"marker_{label}_mean"] = marker_log[present].mean(axis=1)
    core = [g for g in ("CD3D", "CD3E", "CD3G") if g in marker_log]
    evidence["marker_CD3_n"] = marker_log[core].gt(0).sum(axis=1)
    return marker_log, evidence


def make_review_flags(table):
    reasons = pd.Series("", index=table.index, dtype=object)

    def flag(mask, text):
        reasons.loc[mask] = reasons.loc[mask] + text + ";"

    label = table["celltypist_label"]
    t_cell = label.str.contains(r"T cells|Treg|T\(agonist\)|MAIT|CD8a", case=False, regex=True)
    cd8 = label.str.contains(r"cytotoxic T|CD8", case=False, regex=True)
    flag(table["celltypist_confidence"].lt(MIN_CONFIDENCE), "low_confidence")
    flag(table["celltypist_probability_margin"].lt(0.1), "similar_top_two_scores")
    flag(t_cell & table["marker_CD3_n"].eq(0), "T_prediction_without_detected_CD3")
    flag(cd8 & table["marker_CD8_n"].eq(0), "cytotoxic_or_CD8_prediction_without_detected_CD8")
    flag(table["marker_Epithelial_n"].ge(3) & table["marker_Epithelial_mean"].ge(0.5), "epithelial_marker_signal")
    flag(table["marker_Acinar_n"].ge(3) & table["marker_Acinar_mean"].ge(0.5), "acinar_marker_signal")
    flag(label.isin(["Epithelial cells", "Endothelial cells", "Fibroblasts"]), "nonimmune_model_prediction")
    return reasons.str.rstrip(";")


def plot_results(coords, table, marker_log, output_dir, dataset_name):
    labels = table["celltypist_label_filtered"]
    common = labels.value_counts().head(20).index
    overview_labels = labels.where(labels.isin(common), "Other predictions (plot only)")
    counts = pd.crosstab(overview_labels, table["CONDITION"])
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(11, max(5, len(counts) * 0.28)))
    counts.plot.barh(stacked=True, ax=ax, colormap="tab10")
    ax.set(xlabel="Number of cells", ylabel="", title="CellTypist labels by condition (top 20; remaining labels pooled)")
    ax.legend(title="CONDITION", loc="lower right")
    save_figure(fig, "celltypist_counts_by_condition", output_dir)

    # Marker dotplot uses unmodified log-normalized expression captured BEFORE prediction.
    means = marker_log.groupby(labels, observed=True).mean()
    fractions = marker_log.gt(0).groupby(labels, observed=True).mean()
    fig, ax = plt.subplots(figsize=(17, max(5, len(means) * 0.32)))
    xx, yy = np.meshgrid(np.arange(len(means.columns)), np.arange(len(means)))
    dots = ax.scatter(xx.ravel(), yy.ravel(), c=means.to_numpy().ravel(),
                      s=fractions.to_numpy().ravel() * 120, cmap="viridis", vmin=0, vmax=3)
    ax.set_xticks(range(len(means.columns)), means.columns, rotation=90)
    ax.set_yticks(range(len(means)), means.index, fontsize=8)
    ax.set_ylim(len(means) - 0.5, -0.5)
    ax.set_title("Marker review by CellTypist label (dot area = fraction detected)")
    fig.colorbar(dots, ax=ax, label="Mean log1p expression (display capped at 3)", fraction=0.025)
    save_figure(fig, "celltypist_marker_dotplot", output_dir)

    if coords is not None:
        fig, ax = plt.subplots(figsize=(11, 8))
        unique = overview_labels.value_counts().index.tolist()
        colours = plt.get_cmap("tab20")(np.arange(20))
        colour_index = 0
        for label in unique:
            if label == "Uncertain":
                colour = "lightgrey"
            elif label == "Other predictions (plot only)":
                colour = "black"
            else:
                colour = colours[colour_index % len(colours)]
                colour_index += 1
            mask = overview_labels.eq(label).to_numpy()
            ax.scatter(coords[mask, 0], coords[mask, 1], s=4, color=colour, label=label,
                       alpha=0.7, linewidths=0, rasterized=True)
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2", title=f"Immune candidates on the existing {dataset_name} UMAP")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, markerscale=3)
        save_figure(fig, "immune_celltypist_umap", output_dir)



def prepare_metadata(source_obs):
    """Add common audit fields without changing any existing metadata."""
    obs = source_obs.copy(deep=True)
    for column in ("cell_type_original", "cluster_cell_type"):
        if column not in obs:
            raise ValueError(f"Required metadata column missing: {column}")
    if not obs.index.is_unique:
        raise ValueError("Cell IDs must be unique.")
    if "Patient" not in obs:
        if "donor_id" not in obs or obs["donor_id"].isna().any():
            raise ValueError("A complete donor_id column is required when Patient is absent.")
        obs["Patient"] = obs["donor_id"].astype(str)
    if "CONDITION" not in obs:
        if "disease" not in obs:
            raise ValueError("A disease column is required when CONDITION is absent.")
        disease = obs["disease"].astype("string").fillna("Unknown").str.strip()
        # Trisomy 18 and other diagnoses remain separate; they are not tumors.
        obs["CONDITION"] = disease.mask(disease.str.casefold().eq("normal"), "N")
    return obs


def load_candidates(input_path, immune_labels):
    """Read metadata and selected raw rows, avoiding the full atlas matrices."""
    with h5py.File(input_path, "r") as handle:
        source_obs = ad.io.read_elem(handle["obs"])
        obs = prepare_metadata(source_obs)
        if "raw" not in handle or "X" not in handle["raw"]:
            raise ValueError("A full-gene log-normalized .raw matrix is required.")
        var = ad.io.read_elem(handle["raw/var"])
        if not var.index.is_unique:
            raise ValueError("Unique gene symbols in .raw are required.")
        selected = obs["cell_type_original"].astype(str).isin(immune_labels).to_numpy()
        if not selected.any():
            actual_labels = sorted(
                 obs["cell_type_original"]
                .dropna()
                .astype(str)
                .unique()
            )
        
            raise ValueError(
                "No cells matched the dataset's configured original immune labels.\n"
                f"Configured labels: {sorted(immune_labels)}\n"
                f"Actual cell_type_original labels: {actual_labels}"
            )
        raw = handle["raw/X"]
        matrix = ad.io.sparse_dataset(raw) if isinstance(raw, h5py.Group) else raw
        x = matrix[np.flatnonzero(selected), :]
        if sparse.issparse(x):
            x = x.tocsr()
        immune = ad.AnnData(X=x, obs=obs.loc[selected].copy(), var=var)
        coords = None
        if "obsm" in handle and "X_umap" in handle["obsm"]:
            coords = np.asarray(ad.io.read_elem(handle["obsm/X_umap"]))[selected]
    return source_obs, obs, selected, immune, coords


def validate_expression(immune):
    """Require the same log1p(CP10K) input as the original dataset 3 run."""
    rows = np.linspace(0, immune.n_obs - 1, min(100, immune.n_obs), dtype=int)
    sample = immune.X[rows].copy()
    values = sample.data if sparse.issparse(sample) else sample
    if (not np.isfinite(values).all() or
            (values.size and (values.min() < 0 or values.max() > np.log1p(10000) + 0.01))):
        raise ValueError(".raw does not look like nonnegative log1p(CP10K) expression.")
    if sparse.issparse(sample):
        sample.data = np.expm1(sample.data)
    else:
        sample = np.expm1(sample)
    if not np.allclose(np.asarray(sample.sum(axis=1)).ravel(), 10000, rtol=0.02):
        raise ValueError(".raw row totals are not approximately 10,000 after expm1; review normalization.")


def merge_annotations(obs, selected, table):
    """Preserve old labels and add predictions plus a combined atlas label."""
    obs["celltypist_selected"] = selected
    for column in ("celltypist_label", "celltypist_label_filtered", "celltypist_alternative_label"):
        obs[column] = "Not assessed"
        obs.loc[table.index, column] = table[column]
    for column in ("celltypist_confidence", "celltypist_probability_margin"):
        obs[column] = np.nan
        obs.loc[table.index, column] = table[column]
    obs["celltypist_review_reason"] = ""
    obs.loc[table.index, "celltypist_review_reason"] = table["celltypist_review_reason"]
    obs["celltypist_review_required"] = False
    obs.loc[table.index, "celltypist_review_required"] = table["celltypist_review_required"]
    previous_immune = obs["cluster_cell_type"].astype(str).isin(PREVIOUS_IMMUNE_LABELS)
    excluded = previous_immune & ~selected
    obs.loc[excluded, "celltypist_review_required"] = True
    obs.loc[excluded, "celltypist_review_reason"] = "previous_immune_label_but_original_nonimmune;not_assessed"
    merged = obs["cluster_cell_type"].astype(str).copy()
    merged.loc[excluded] = obs.loc[excluded, "cell_type_original"].astype(str)
    merged.loc[table.index] = table["celltypist_label_filtered"]
    obs["cell_type_immune_refined"] = pd.Categorical(merged)
    return excluded


def write_annotated_copy(input_path, final, obs, run_metadata):
    """Copy the atlas on disk and replace only obs and this run's uns entry."""
    temporary = final.with_name(final.stem + ".tmp.h5ad")
    if input_path.resolve() in (final.resolve(), temporary.resolve()):
        raise ValueError("The output must be separate from the input H5AD.")
    shutil.copyfile(input_path, temporary)
    with h5py.File(temporary, "r+") as handle:
        ad.io.write_elem(handle, "obs", obs, dataset_kwargs={"compression": "gzip"})
        if "uns" not in handle:
            ad.io.write_elem(handle, "uns", {})
        ad.io.write_elem(handle["uns"], "immune_celltypist_run", run_metadata)
    temporary.replace(final)


def process_dataset(dataset_name, config, input_path, output_dir, final, args):
    logging.info("Reading %s", input_path)
    source_obs, obs, selected, immune, coords = load_candidates(input_path, config["immune_labels"])
    validate_expression(immune)
    logging.info("%s: %s / %s cells selected from %s genes.",
                 dataset_name, immune.n_obs, len(obs), immune.n_vars)
    logging.info("Original candidate labels: %s", immune.obs["cell_type_original"].value_counts().loc[lambda x: x.gt(0)].to_dict())
    logging.info("Candidate conditions: %s", immune.obs["CONDITION"].value_counts().loc[lambda x: x.gt(0)].to_dict())
    if config.get("developmental_reference"):
        logging.info("Fetal/developing immune reference: all predictions will carry a developmental review flag.")
    if args.dry_run:
        logging.info("Input checks passed. Would save %s", final)
        return

    marker_log, evidence = marker_evidence(immune)
    pd.crosstab(immune.obs["cell_type_original"], immune.obs["CONDITION"]).to_csv(output_dir / "immune_input_counts.csv")
    celltypist, model, model_path = load_model(args.model)
    overlap = len(set(immune.var_names).intersection(model.features))
    logging.info("Matched %s of %s model genes; running per-cell predictions.", overlap, len(model.features))
    result = celltypist.annotate(immune, model=model, mode="best match", majority_voting=False)
    probabilities = result.probability_matrix.reindex(immune.obs_names)
    predicted = result.predicted_labels["predicted_labels"].reindex(immune.obs_names)
    if predicted.isna().any() or probabilities.isna().any().any():
        raise ValueError("Predictions do not align with the input cell IDs.")
    predicted = predicted.astype(str)
    audit_columns = ["Patient", "CONDITION", "cell_type_original", "cluster_cell_type",
                     "leiden", "donor_id", "disease", "tissue", "development_stage"]
    table = immune.obs[[c for c in audit_columns if c in immune.obs]].copy()
    table["celltypist_label"] = predicted
    order = np.argsort(probabilities.to_numpy(), axis=1)
    table["celltypist_confidence"] = probabilities.max(axis=1)
    table["celltypist_alternative_label"] = probabilities.columns.to_numpy()[order[:, -2]]
    sorted_prob = np.take_along_axis(probabilities.to_numpy(), order[:, -2:], axis=1)
    table["celltypist_probability_margin"] = sorted_prob[:, 1] - sorted_prob[:, 0]
    table["celltypist_label_filtered"] = predicted.where(table["celltypist_confidence"].ge(MIN_CONFIDENCE), "Uncertain")
    table = table.join(evidence)
    table["celltypist_review_reason"] = make_review_flags(table)
    if "development_stage" in table.columns:
        if "development_stage" in table.columns:
            stage = (table["development_stage"].astype("string").fillna("").str.strip())
            developmental = (stage.ne("")& ~stage.str.contains("adult", case=False, na=False))
            table.loc[developmental, "celltypist_review_reason"] = (
                table.loc[developmental, "celltypist_review_reason"]
                + ";developmental_reference_requires_review"
            ).str.lstrip(";")
    table["celltypist_review_required"] = table["celltypist_review_reason"].ne("")
    table.index.name = "cell_id"
    table.to_csv(output_dir / "immune_cell_predictions.csv")
    probabilities.to_csv(output_dir / "celltypist_probabilities.csv.gz", index_label="cell_id", compression="gzip")
    pd.crosstab(table["celltypist_label_filtered"], table["CONDITION"]).to_csv(output_dir / "celltypist_counts_by_condition.csv")
    pd.crosstab(table["cell_type_original"], table["celltypist_label_filtered"]).to_csv(output_dir / "original_vs_celltypist.csv")
    table.groupby(["Patient", "CONDITION", "celltypist_label_filtered"], observed=True).size().rename("n_cells").to_csv(output_dir / "celltypist_counts_by_patient.csv")

    excluded = merge_annotations(obs, selected, table)
    new_columns = [c for c in obs if c not in source_obs]
    for column in new_columns:
        if obs[column].dtype.kind in "OU" or isinstance(obs[column].dtype, pd.StringDtype):
            obs[column] = obs[column].astype("category")
    pd.testing.assert_frame_equal(obs[source_obs.columns], source_obs)
    obs.loc[excluded, ["Patient", "CONDITION", "cell_type_original", "cluster_cell_type", "cell_type_immune_refined"]].to_csv(output_dir / "previous_immune_labels_not_assessed.csv", index_label="cell_id")
    old_normal_cd8 = source_obs["cluster_cell_type"].astype(str).eq("CD8 T cell") & obs["CONDITION"].astype(str).eq("N")
    review_columns = list(dict.fromkeys(["Patient", "CONDITION", "cell_type_original", "cluster_cell_type"] + new_columns))
    obs.loc[old_normal_cd8, review_columns].to_csv(output_dir / "previous_normal_cd8_review.csv", index_label="cell_id")

    notes = NOTES
    if config.get("developmental_reference"):
        notes += " This dataset is fetal/developing tissue. Best-match immune model predictions require developmental review and do not establish adult CD8 control identities."
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    summary = {
        "status": "writing_results", "dataset": dataset_name,
        "input": str(input_path), "total_cells": len(obs), "immune_candidates": immune.n_obs,
        "selection": sorted(config["immune_labels"]), "model": str(model_path),
        "model_sha256": model_sha, "model_description": model.description,
        "model_gene_overlap": overlap, "model_genes": len(model.features), "majority_voting": False,
        "celltypist_version": version("celltypist"), "confidence_cutoff": MIN_CONFIDENCE,
        "low_confidence_cells": int(table["celltypist_label_filtered"].eq("Uncertain").sum()),
        "immune_candidates_flagged_for_review": int(table["celltypist_review_required"].sum()),
        "previous_immune_labels_not_assessed": int(excluded.sum()),
        "missing_marker_genes": {label: [g for g in panel if g not in immune.var_names] for label, panel in PANELS.items()},
        "metadata_sources": {
            "Patient": "Patient" if "Patient" in source_obs else "donor_id",
            "CONDITION": "CONDITION" if "CONDITION" in source_obs else "disease (normal -> N; other diagnoses retained)",
        },
        "developmental_reference": bool(config.get("developmental_reference")),
        "original_labels_preserved": True, "notes": notes,
        "refined_column": "cell_type_immune_refined", "output_file": final.name,
    }
    save_json(output_dir, "run_summary.json", summary)
    run_metadata = {
        "model": str(model_path), "model_sha256": model_sha,
        "celltypist_version": version("celltypist"), "majority_voting": False,
        "confidence_cutoff": MIN_CONFIDENCE, "notes": notes,
    }
    logging.info("Writing review plots and a separate annotated file.")
    plot_results(coords, table, marker_log, output_dir, dataset_name)
    write_annotated_copy(input_path, final, obs, run_metadata)
    summary["status"] = "completed"
    save_json(output_dir, "run_summary.json", summary)
    logging.info("Saved %s", final)
    logging.info("Existing labels preserved. New combined label: cell_type_immune_refined")
    logging.info("%s", notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME, help="CellTypist model name or local .pkl path")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS),
                        help="Datasets to process; default: all three, sequentially")
    parser.add_argument("--dry-run", action="store_true", help="Check selections and normalization without prediction or output writes")
    parser.add_argument("--overwrite", action="store_true", help="Recompute and replace an existing reannotation output")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = []
    for name in dict.fromkeys(args.datasets):
        config = DATASETS[name]
        stem = config["input_stem"]
        input_path = ROOT / "processed_data" / f"{stem}_annotated.h5ad"
        output_stem = config["output_stem"] + "_immune_celltypist"
        output_dir = ROOT / "output" / "step1" / output_stem
        processed_dir = ROOT / "processed_data"
        final = processed_dir / f"{output_stem}.h5ad"
        if final.is_file() and not args.overwrite and not args.dry_run:
            logging.info("Skipping existing %s output; use --overwrite to rerun.", name)
            continue
        handler = None
        try:
            if not args.dry_run:
                output_dir.mkdir(parents=True, exist_ok=True)
                processed_dir.mkdir(parents=True, exist_ok=True)
                handler = logging.FileHandler(output_dir / "reannotation.log", mode="w", encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(message)s"))
                logging.getLogger().addHandler(handler)
            process_dataset(name, config, input_path, output_dir, final, args)
        except Exception:
            logging.exception("Reannotation failed for %s", name)
            failures.append(name)
        finally:
            if handler is not None:
                logging.getLogger().removeHandler(handler)
                handler.close()
    if failures:
        raise SystemExit("Failed datasets: " + ", ".join(failures))


if __name__ == "__main__":
    main()
