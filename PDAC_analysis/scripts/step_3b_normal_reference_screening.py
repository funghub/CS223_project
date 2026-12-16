"""Step 3b: inspect strict Step 3a candidates in two normal reference atlases.

Run: python code/step_3b_normal_reference_screening.py
Uses updated annotations and full-gene log1p(CP10K) .raw matrices, read-only.
Adult and developmental references are summarized separately. No cross-study
differential-expression test, reference pooling, or automatic safety claim is
made. Candidate selection and the Step 3a files are not changed.

Dependencies: anndata, h5py, numpy, pandas, scipy, matplotlib. No network calls.
Input/output paths and review thresholds are configurable below or via CLI.
"""

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


# ------------------------------ Configuration ------------------------------
ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_PATH = ROOT / "output" / "step3a" / "candidate_antigens" / "candidate_antigens_ranked.csv"
OUTPUT_DIR = ROOT / "output" / "step3b" / "normal_reference_screening"
# Current folder names do not reflect their contents. Metadata inspection found
# adult HCL in Pancreas_Automatic... and fetal pancreas in human_cell_landscape....
REFERENCES = {
    "adult_hcl": {
        "label": "Adult Human Cell Landscape",
        "context": "adult",
        "path": ROOT / "processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad",
    },
    "developmental_pancreas": {
        "label": "Developmental pancreas",
        "context": "developmental",
        "path": ROOT / "processed_data/human_cell_landscape_immune_celltypist.h5ad",
    },
}
ANNOTATION_COLUMN = "cell_type_immune_refined"
DONOR_COLUMNS = ["Patient", "donor_id"]
NORMAL_DISEASE_LABELS = {"normal", "healthy", "healthy donor", "control"}
NORMAL_CONDITION_LABELS = {"N", "normal", "Normal"}
NORMALIZATION_TARGET = 10000.0
NORMALIZATION_RTOL = 0.02
DETECTION_CUTOFF = 0.0
CHUNK_SIZE = 2048
MIN_CELLS_PER_CELL_TYPE = 20
MIN_DONORS_PER_CELL_TYPE = 2
MIN_CELLS_PER_DONOR_CELL_TYPE = 10
DONOR_DETECTION_PCT = 20.0
# Review flags only: these are not validated off-target/toxicity thresholds.
NORMAL_DETECTION_REVIEW_PCT = 10.0
NORMAL_MEAN_REVIEW_CP10K = 1.0
TOP_GENES_TO_PLOT = 20
PLOT_DPI = 250

LIMITATIONS = (
    "Expression is descriptive across studies; matching CP10K normalization does not remove assay, "
    "donor, dissociation, ambient-RNA, tissue-sampling or developmental differences. Adult and fetal "
    "references are not pooled. An unobserved or filtered-out gene is unavailable, not unexpressed. "
    "Small groups, missing donors, uncertain annotations, and CellTypist review flags limit interpretation. "
    "Developmental immune predictions require particular caution and are not adult control identities. "
    "Cell detection is not protein detection, and donor coverage is descriptive. Observed normal "
    "expression motivates review; low expression in these pancreatic references does not establish "
    "whole-body specificity, antigen presentation, immunogenicity, or therapeutic safety."
)


def note(text, notes):
    logging.info(text)
    notes.append(str(text))


def read_matrix(node):
    return ad.io.sparse_dataset(node) if isinstance(node, h5py.Group) else node


def candidates_from_csv(path):
    table = pd.read_csv(path)
    required = {"gene", "candidate_rank", "passes_strict", "mean_normalized_expression_malignant",
                "mean_log1p_expression_malignant", "pct_malignant_expressing"}
    if not required.issubset(table):
        raise ValueError(f"Use the strict Step 3a candidate table; missing columns: {sorted(required-set(table))}")
    if table.empty:
        raise ValueError("The strict candidate list is empty; no relaxed genes will be substituted.")
    if table.gene.isna().any() or table.gene.duplicated().any():
        raise ValueError("Candidate gene symbols must be nonmissing and unique.")
    if not table.passes_strict.astype(str).str.casefold().eq("true").all():
        raise ValueError("Input contains genes not marked passes_strict=True.")
    return table.sort_values("candidate_rank", kind="stable").reset_index(drop=True)


def select_normal_metadata(obs, config, notes):
    if ANNOTATION_COLUMN not in obs:
        raise ValueError(f"Missing {ANNOTATION_COLUMN}; provide the reannotated reference H5AD.")
    donor_column = next((c for c in DONOR_COLUMNS if c in obs), None)
    if donor_column is None:
        raise ValueError(f"Missing donor metadata; expected one of {DONOR_COLUMNS}.")
    if "disease" in obs:
        disease = obs.disease.astype("string").fillna("unknown").str.strip().str.casefold()
        normal = disease.isin(NORMAL_DISEASE_LABELS)
        if "CONDITION" in obs:
            # Exclude conflicting/other diagnoses; never infer disease from donor names.
            normal &= obs.CONDITION.astype(str).isin(NORMAL_CONDITION_LABELS)
        normal_source = "disease, with CONDITION consistency check when available"
    elif "CONDITION" in obs:
        normal = obs.CONDITION.astype(str).isin(NORMAL_CONDITION_LABELS)
        normal_source = "CONDITION (disease metadata unavailable)"
    else:
        raise ValueError("Normal cells cannot be verified: disease and CONDITION are both absent.")
    if not normal.any():
        raise ValueError("No explicitly normal cells found; no other disease category will be substituted.")
    
    selected_normal = obs.loc[normal].copy()

    if "development_stage" in selected_normal:
        stage = (
            selected_normal["development_stage"]
            .astype("string")
            .fillna("")
            .str.strip()
        )
    else:
        stage = pd.Series("", index=selected_normal.index, dtype="string")

    # Developmental samples are explicitly tagged.
    developmental = stage.str.contains(
        r"post-fertilization|fetal|foetal|embry",
        case=False,
        regex=True,
        na=False,
    )

    # In these datasets, samples without a developmental tag are adult.
    adult = ~developmental

    if config["context"] == "developmental":
        keep = developmental
    elif config["context"] == "adult":
        keep = adult
    else:
        raise ValueError(f"Unknown reference context: {config['context']}")

    selected = selected_normal.loc[keep].copy()
    stage = stage.loc[keep]

    if selected.empty:
        raise ValueError(
            f"No {config['context']} normal cells found after developmental-stage filtering."
        )

    # Build a mask aligned to the complete H5AD.
    selected_mask = pd.Series(False, index=obs.index)
    selected_mask.loc[selected.index] = True

    verified = True

    note(
        f"{config['label']}: selected {len(selected):,} {config['context']} normal cells "
        f"from {len(selected_normal):,} total normal cells.",
        notes,
    )
    
    donor = selected[donor_column].astype("string").str.strip()
    donor = donor.mask(donor.str.casefold().isin(["", "nan", "none", "unknown", "na", "n/a"]))
    meta = pd.DataFrame(index=selected.index)
    meta["donor"] = donor
    meta["cell_type"] = selected[ANNOTATION_COLUMN].astype("string").fillna("Uncertain").astype(str)
    meta["tissue"] = selected.tissue.astype("string").fillna("unknown").astype(str) if "tissue" in selected else "unknown"
    meta["review_flag"] = selected.celltypist_review_required.fillna(False).astype(bool) if "celltypist_review_required" in selected else False
    summary = dict(total_cells=len(obs), normal_cells=int(len(selected)), excluded_non_normal_cells=int((~normal).sum()),
                   normal_donors=int(donor.nunique()), cells_missing_donor=int(donor.isna().sum()),
                   normal_selection_source=normal_source, donor_column=donor_column,
                   annotation_column=ANNOTATION_COLUMN, stage_context_verified=verified,
                   developmental_stages=stage.value_counts().to_dict(),
                   tissues=meta.tissue.value_counts().to_dict(), available_metadata=list(obs.columns))
    return selected_mask.to_numpy(), meta, summary


def gene_mapping(candidates, var):
    """Use stable Ensembl IDs first, then unambiguous gene symbols; no guessing."""
    symbols, ids = {}, {}
    for pos, symbol in enumerate(var.index.astype(str)):
        symbols.setdefault(symbol.casefold(), set()).add(pos)
    if "feature_name" in var:
        for pos, symbol in enumerate(var.feature_name.astype("string").fillna("")):
            if symbol:
                symbols.setdefault(symbol.casefold(), set()).add(pos)
    id_column = next((c for c in ["ENSEMBL", "ensembl_gene_id", "ensembl_or_orig_id"] if c in var), None)
    if id_column:
        for pos, identifier in enumerate(var[id_column].astype("string").fillna("")):
            identifier = identifier.split(".")[0]
            if identifier.startswith("ENSG"):
                ids.setdefault(identifier, set()).add(pos)
    rows = []
    for row in candidates.itertuples(index=False):
        identifier = getattr(row, "ensembl_gene_id", "")
        identifier = str(identifier).split(".")[0] if pd.notna(identifier) else ""
        matches = ids.get(identifier, set())
        method = "ensembl_id"
        if len(matches) != 1:
            matches = symbols.get(row.gene.casefold(), set())
            method = "gene_symbol"
        available = len(matches) == 1
        pos = next(iter(matches)) if available else np.nan
        rows.append(dict(gene=row.gene, requested_ensembl_id=identifier,
                         reference_gene=var.index[int(pos)] if available else "",
                         gene_position=pos, gene_available=available,
                         mapping_method=method if available else "unavailable",
                         mapping_status="mapped" if available else "ambiguous" if matches else "not_in_full_gene_matrix"))
    return pd.DataFrame(rows)


def make_groups(meta, columns):
    keys = pd.MultiIndex.from_frame(meta[columns])
    codes, unique = pd.factorize(keys, sort=True)
    groups = unique.to_frame(index=False)
    groups.columns = columns
    groups["n_cells"] = np.bincount(codes, minlength=len(groups))
    return codes, groups


def verify_normalized(block):
    if not np.isfinite(block.data).all() or (block.data.size and block.data.min() < 0):
        raise ValueError("Nonfinite/negative expression: .raw may be scaled or invalid.")
    if block.data.size and block.data.max() > np.log1p(NORMALIZATION_TARGET) + NORMALIZATION_RTOL:
        raise ValueError("Expression is inconsistent with expected log1p(CP10K).")
    linear = block.astype(np.float64, copy=True)
    linear.data = np.expm1(linear.data)
    totals = np.asarray(linear.sum(axis=1)).ravel()
    if not np.allclose(totals, NORMALIZATION_TARGET, rtol=NORMALIZATION_RTOL, atol=0):
        raise ValueError("Full-gene expm1 row totals are not approximately 10,000. Review normalization; do not renormalize blindly.")
    return float(totals.min()), float(totals.max())


def long_expression(groups, arrays, mapping):
    """Missing genes retain NaN expression instead of artificial zeroes."""
    mapped_rows = np.flatnonzero(mapping.gene_available.to_numpy())
    output = []
    for group_id, group in groups.iterrows():
        n = int(group.n_cells)
        data = {"gene": mapping.gene.to_numpy(), "gene_available": mapping.gene_available.to_numpy()}
        for column in groups:
            data[column] = group[column]
        for key, accumulator in arrays.items():
            values = np.full(len(mapping), np.nan)
            values[mapped_rows] = accumulator[group_id] / n
            data[key] = values
        output.append(pd.DataFrame(data))
    columns = ["gene", "gene_available"] + groups.columns.tolist() + list(arrays)
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=columns)


def stream_expression(reader, normal, meta, mapping):
    group_codes, groups = make_groups(meta, ["tissue", "cell_type"])
    groups["n_donors"] = [meta.loc[group_codes == i, "donor"].nunique() for i in range(len(groups))]
    groups["pct_review_flagged"] = [100 * meta.loc[group_codes == i, "review_flag"].mean() for i in range(len(groups))]
    groups["eligible_for_summary"] = groups.n_cells.ge(MIN_CELLS_PER_CELL_TYPE) & groups.n_donors.ge(MIN_DONORS_PER_CELL_TYPE)
    donor_valid = meta.donor.notna().to_numpy()
    donor_codes_valid, donor_groups = make_groups(meta.loc[donor_valid], ["donor", "tissue", "cell_type"])
    donor_codes = np.full(len(meta), -1, dtype=int)
    donor_codes[donor_valid] = donor_codes_valid
    donor_groups["eligible_donor_group"] = donor_groups.n_cells.ge(MIN_CELLS_PER_DONOR_CELL_TYPE)
    positions = mapping.loc[mapping.gene_available, "gene_position"].to_numpy(dtype=int)
    keys = ["mean_log1p_expression", "mean_normalized_expression", "pct_expressing"]
    group_arrays = {k: np.zeros((len(groups), len(positions)), dtype=np.float64) for k in keys}
    donor_arrays = {k: np.zeros((len(donor_groups), len(positions)), dtype=np.float64) for k in keys}
    offset, minimum, maximum = 0, np.inf, -np.inf
    for start in range(0, len(normal), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(normal))
        mask = normal[start:stop]
        if not mask.any():
            continue
        full = sparse.csr_matrix(reader[start:stop, :], dtype=np.float32)[mask]
        full.eliminate_zeros()
        lo, hi = verify_normalized(full)
        minimum, maximum = min(minimum, lo), max(maximum, hi)
        # Dense conversion is limited to a small row chunk x candidate genes.
        values = full[:, positions].toarray().astype(np.float64)
        chunks = [values, np.expm1(values), 100.0 * (values > DETECTION_CUTOFF)]
        end = offset + values.shape[0]
        for key, chunk in zip(keys, chunks):
            np.add.at(group_arrays[key], group_codes[offset:end], chunk)
            dc = donor_codes[offset:end]
            keep = dc >= 0
            np.add.at(donor_arrays[key], dc[keep], chunk[keep])
        offset = end
    if offset != len(meta):
        raise ValueError("Normal-cell row alignment failed.")
    return (long_expression(groups, group_arrays, mapping),
            long_expression(donor_groups, donor_arrays, mapping), (minimum, maximum))


def summarize_reference(candidates, mapping, cell_types, donors):
    rows = []
    for candidate in candidates.itertuples(index=False):
        gene = candidate.gene
        available = bool(mapping.set_index("gene").loc[gene, "gene_available"])
        group = cell_types.loc[cell_types.gene.eq(gene)]
        supported = group.loc[group.eligible_for_summary] if available else group.iloc[:0]
        entry = dict(gene=gene, gene_available=available, n_supported_cell_types=len(supported),
                     max_pct_normal_all_groups=np.nan, max_mean_normalized_all_groups=np.nan,
                     max_pct_normal_supported=np.nan, max_mean_normalized_supported=np.nan,
                     highest_detection_cell_type="", highest_detection_tissue="",
                     highest_mean_cell_type="", highest_mean_tissue="",
                     n_flagged_supported_groups=0, normal_expression_flag=None,
                     small_group_expression_review=False,
                     eligible_donors_in_highest_detection_group=0,
                     pct_donors_expressing_in_highest_detection_group=np.nan)
        if available:
            entry.update(max_pct_normal_all_groups=group.pct_expressing.max(),
                         max_mean_normalized_all_groups=group.mean_normalized_expression.max())
            small = group.loc[~group.eligible_for_summary]
            entry["small_group_expression_review"] = bool((
                small.pct_expressing.ge(NORMAL_DETECTION_REVIEW_PCT)
                | small.mean_normalized_expression.ge(NORMAL_MEAN_REVIEW_CP10K)).any())
        if not available:
            entry["screen_status"] = "gene_unavailable"
        elif supported.empty:
            entry["screen_status"] = "insufficient_reference_support"
        else:
            worst = supported.sort_values("pct_expressing", ascending=False).iloc[0]
            highest_mean = supported.sort_values("mean_normalized_expression", ascending=False).iloc[0]
            flagged = supported.pct_expressing.ge(NORMAL_DETECTION_REVIEW_PCT) | supported.mean_normalized_expression.ge(NORMAL_MEAN_REVIEW_CP10K)
            donor_group = donors.loc[donors.gene.eq(gene) & donors.cell_type.eq(worst.cell_type)
                                     & donors.tissue.eq(worst.tissue) & donors.eligible_donor_group]
            entry.update(max_pct_normal_supported=float(worst.pct_expressing),
                         max_mean_normalized_supported=float(highest_mean.mean_normalized_expression),
                         highest_detection_cell_type=worst.cell_type, highest_detection_tissue=worst.tissue,
                         highest_mean_cell_type=highest_mean.cell_type, highest_mean_tissue=highest_mean.tissue,
                         n_flagged_supported_groups=int(flagged.sum()), normal_expression_flag=bool(flagged.any()),
                         eligible_donors_in_highest_detection_group=len(donor_group),
                         pct_donors_expressing_in_highest_detection_group=(
                             100 * donor_group.pct_expressing.ge(DONOR_DETECTION_PCT).mean()
                             if len(donor_group) else np.nan),
                         screen_status=("normal_expression_observed" if flagged.any() else
                                        "limited_support_normal_expression" if entry["small_group_expression_review"] else
                                        "low_expression_in_supported_groups"))
        rows.append(entry)
    return pd.DataFrame(rows)


def save_figure(fig, out, name):
    for extension in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{extension}", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def empty_plot(out, name, message):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.text(.5, .5, message, ha="center", va="center", wrap=True)
    ax.set_axis_off()
    save_figure(fig, out, name)


def plot_reference(candidates, cell_types, donors, config, out):
    genes = candidates.head(TOP_GENES_TO_PLOT).gene.tolist()
    profiles = cell_types.loc[cell_types.gene.isin(genes) & cell_types.eligible_for_summary].copy()
    if profiles.empty:
        empty_plot(out, "normal_cell_type_dotplot", "No cell-type groups meet the support thresholds.")
    else:
        profiles["group"] = profiles.tissue + " | " + profiles.cell_type
        group_names = profiles.group.drop_duplicates().tolist()
        tumor = candidates.set_index("gene").loc[genes]
        tumor_rows = pd.DataFrame(dict(gene=genes, group="Dataset 3 | Malignant epithelial",
                                        mean_log1p_expression=tumor.mean_log1p_expression_malignant.to_numpy(),
                                        pct_expressing=tumor.pct_malignant_expressing.to_numpy(), gene_available=True))
        data = pd.concat([tumor_rows, profiles], ignore_index=True)
        labels = ["Dataset 3 | Malignant epithelial"] + group_names
        xx = data.gene.map({g: i for i, g in enumerate(genes)})
        yy = data.group.map({g: i for i, g in enumerate(labels)})
        fig, ax = plt.subplots(figsize=(max(10, len(genes)*.48), max(5, len(labels)*.32)))
        dots = ax.scatter(xx, yy, s=data.pct_expressing*1.5, c=data.mean_log1p_expression, cmap="viridis", vmin=0)
        missing = ~data.gene_available.astype(bool)
        if missing.any():
            ax.scatter(xx[missing], yy[missing], marker="x", s=15, c="grey", label="Gene unavailable")
        ax.set_xticks(range(len(genes)), genes, rotation=65, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(config["label"] + " normal-cell expression\nColor = mean log1p(CP10K); area = detection %")
        fig.colorbar(dots, ax=ax, label="Mean log1p(CP10K)", fraction=.03)
        handles = [ax.scatter([], [], s=p*1.5, c="grey", label=f"{p}%") for p in [10, 50, 100]]
        if missing.any():
            handles.append(ax.scatter([], [], marker="x", c="grey", label="Unavailable"))
        ax.legend(handles=handles, title="Detected", bbox_to_anchor=(1.14, 1), loc="upper left")
        save_figure(fig, out, "normal_cell_type_dotplot")
    eligible = donors.loc[donors.eligible_donor_group & donors.gene.isin(genes)]
    if eligible.empty:
        empty_plot(out, "normal_donor_expression_heatmap", "No donor/cell-type groups meet the minimum cell threshold.")
    else:
        # Maximum across cell types within each donor: never a pooled-cell average.
        matrix = eligible.pivot_table(index="gene", columns="donor", values="mean_log1p_expression",
                                      aggfunc="max", dropna=False).reindex(genes)
        fig, ax = plt.subplots(figsize=(max(10, len(matrix.columns)*.45), max(5, len(genes)*.3)))
        colors = plt.get_cmap("viridis").copy()
        colors.set_bad("lightgrey")
        image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), aspect="auto", cmap=colors, vmin=0)
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90)
        ax.set_yticks(range(len(genes)), genes)
        ax.set_title(config["label"] + "\nMaximum cell-type mean within each donor; grey = unavailable")
        fig.colorbar(image, ax=ax, label="Mean log1p(CP10K)")
        save_figure(fig, out, "normal_donor_expression_heatmap")


def process_reference(key, config, candidates, out, notes):
    directory = out / key
    directory.mkdir(parents=True, exist_ok=True)
    path = config["path"]
    note(f"Reading {config['label']}: {path}", notes)
    with h5py.File(path, "r") as handle:
        if "raw" not in handle or "X" not in handle["raw"]:
            raise ValueError(f"{path}: full-gene .raw is unavailable; scaled/HVG .X is not a substitute.")
        obs = ad.io.read_elem(handle["obs"])
        var = ad.io.read_elem(handle["raw/var"])
        reader = read_matrix(handle["raw/X"])
        if reader.shape != (len(obs), len(var)):
            raise ValueError("Expression and metadata dimensions do not match.")
        normal, meta, metadata = select_normal_metadata(obs, config, notes)
        mapping = gene_mapping(candidates, var)
        mapping.to_csv(directory / "gene_mapping.csv", index=False)
        cell_types, donors, normalization_range = stream_expression(reader, normal, meta, mapping)
    cell_types.insert(0, "reference", key)
    donors.insert(0, "reference", key)
    cell_types["normal_expression_review_flag"] = (
        cell_types.gene_available & (cell_types.pct_expressing.ge(NORMAL_DETECTION_REVIEW_PCT)
                                    | cell_types.mean_normalized_expression.ge(NORMAL_MEAN_REVIEW_CP10K)))
    donors["donor_expresses_gene"] = pd.Series(pd.NA, index=donors.index, dtype="boolean")
    observed = donors.gene_available
    donors.loc[observed, "donor_expresses_gene"] = donors.loc[observed, "pct_expressing"].ge(DONOR_DETECTION_PCT).to_numpy()
    cell_types.to_csv(directory / "cell_type_expression.csv", index=False)
    donors.to_csv(directory / "donor_cell_type_expression.csv", index=False)
    summary = summarize_reference(candidates, mapping, cell_types, donors)
    summary.insert(0, "reference", key)
    summary.to_csv(directory / "candidate_normal_expression_summary.csv", index=False)
    metadata.update(reference=key, label=config["label"], context=config["context"], input_path=str(path),
                    full_gene_count=len(var), available_candidate_genes=int(mapping.gene_available.sum()),
                    candidate_count=len(candidates), normalization="full-gene log1p(CP10K)",
                    verified_expm1_row_total_range=normalization_range,
                    screen_status_counts=summary.screen_status.value_counts().to_dict())
    (directory / "reference_metadata_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_reference(candidates, cell_types, donors, config, directory)
    note(f"{config['label']}: {metadata['normal_cells']:,} normal cells; {metadata['normal_donors']} donors; "
         f"{metadata['available_candidate_genes']}/{len(candidates)} candidate genes available. "
         f"Statuses: {metadata['screen_status_counts']}", notes)
    return summary, metadata


def plot_comparison(candidates, summaries, out):
    genes = candidates.head(TOP_GENES_TO_PLOT).gene.tolist()
    series = [("Dataset 3 malignant", candidates.set_index("gene").reindex(genes).pct_malignant_expressing)]
    for key, summary in summaries.items():
        series.append((REFERENCES[key]["label"], summary.set_index("gene").reindex(genes).max_pct_normal_supported))
    fig, ax = plt.subplots(figsize=(max(12, len(genes)*.55), 6))
    width = .8 / len(series)
    for i, (label, values) in enumerate(series):
        positions = np.arange(len(genes)) - .4 + width*(i+.5)
        ax.bar(positions, values, width=width, label=label)
        for pos, value in zip(positions, values):
            if pd.isna(value):
                ax.text(pos, 1, "NA", rotation=90, ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(genes)), genes, rotation=65, ha="right")
    ax.set_ylim(0, 105)
    ax.axhline(NORMAL_DETECTION_REVIEW_PCT, c="grey", ls="--", lw=.8)
    ax.set(ylabel="Cells expressing gene (%)",
           title="Malignant detection versus maximum supported normal-cell-type detection\nReferences remain separate; NA means unavailable/insufficient support")
    ax.legend(fontsize=8)
    save_figure(fig, out, "malignant_vs_normal_detection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--adult-input", type=Path, default=REFERENCES["adult_hcl"]["path"])
    parser.add_argument("--developmental-input", type=Path, default=REFERENCES["developmental_pancreas"]["path"])
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--references", nargs="+", choices=list(REFERENCES), default=list(REFERENCES))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler(),
        logging.FileHandler(out / "analysis.log", mode="w", encoding="utf-8")])
    notes = ["Step 3b: strict candidate normal-reference screening", "UTC: " + datetime.now(timezone.utc).isoformat()]
    try:
        candidates = candidates_from_csv(args.candidates)
        candidates.to_csv(out / "strict_candidates_input.csv", index=False)
        inputs = {"adult_hcl": args.adult_input.resolve(), "developmental_pancreas": args.developmental_input.resolve()}
        config = dict(candidate_input=str(args.candidates.resolve()),
                      candidate_sha256=hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
                      references={k: str(inputs[k]) for k in args.references}, annotation_column=ANNOTATION_COLUMN,
                      normalization_target=NORMALIZATION_TARGET, detection_cutoff=DETECTION_CUTOFF,
                      min_cells_per_cell_type=MIN_CELLS_PER_CELL_TYPE, min_donors_per_cell_type=MIN_DONORS_PER_CELL_TYPE,
                      min_cells_per_donor_cell_type=MIN_CELLS_PER_DONOR_CELL_TYPE, donor_detection_pct=DONOR_DETECTION_PCT,
                      normal_detection_review_pct=NORMAL_DETECTION_REVIEW_PCT, normal_mean_review_cp10k=NORMAL_MEAN_REVIEW_CP10K)
        (out / "analysis_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        packages = {}
        for package in ["anndata", "numpy", "pandas", "scipy", "matplotlib"]:
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = "not installed"
        note("Packages: " + json.dumps(packages), notes)
        note(f"Strict candidate genes: {len(candidates)}. No relaxed genes added.", notes)
        summaries, references = {}, []
        comparison = candidates.copy()
        for key in dict.fromkeys(args.references):
            reference_config = dict(REFERENCES[key], path=inputs[key])
            summary, metadata = process_reference(key, reference_config, candidates, out, notes)
            summaries[key] = summary
            references.append({k: metadata[k] for k in ["reference", "label", "context", "input_path", "total_cells",
                                                       "normal_cells", "normal_donors", "available_candidate_genes", "stage_context_verified"]})
            comparison = comparison.merge(summary.drop(columns="reference").rename(
                columns={c: f"{key}_{c}" for c in summary if c not in ["gene", "reference"]}), on="gene", validate="one_to_one")
        comparison.to_csv(out / "candidate_comparison.csv", index=False)
        pd.DataFrame(references).to_csv(out / "reference_summary.csv", index=False)
        plot_comparison(candidates, summaries, out)
        note("Normal expression review flags use >= " + str(NORMAL_DETECTION_REVIEW_PCT)
             + "% detection OR mean CP10K >= " + str(NORMAL_MEAN_REVIEW_CP10K)
             + "; they are review rules, not therapeutic safety criteria or automatic gene exclusions.", notes)
        note("Supported cell-type/tissue groups require >= " + str(MIN_CELLS_PER_CELL_TYPE)
             + " cells and >= " + str(MIN_DONORS_PER_CELL_TYPE) + " donors. All groups remain in the CSVs.", notes)
        note("Donor heatmaps show the maximum cell-type mean per donor among groups with >= "
             + str(MIN_CELLS_PER_DONOR_CELL_TYPE) + " cells. Unavailable expression remains NaN.", notes)
        note(LIMITATIONS, notes)
        note("Status: completed. Input H5ADs and Step 3a outputs were not modified.", notes)
    except Exception as exc:
        note("Status: failed. " + str(exc), notes)
        logging.exception("Step 3b stopped; missing reference data were not treated as zero expression.")
        raise
    finally:
        (out / "analysis_summary.txt").write_text("\n\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
