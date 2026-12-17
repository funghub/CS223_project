"""Generation flow: one Claude call, then execute the generated script.

Pipeline requested from Claude: QC + mito filter, Scrublet doublet removal,
normalization, HVG, PCA, Harmony integration (patient/platform), neighbors,
UMAP, Leiden, marker-based cell type annotation, figures, save .h5ad.

Progress and errors are displayed directly in the terminal.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

import anndata as ad
from anthropic import Anthropic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
output_file_path = "./output_v2.4/"
GENERATED_SCRIPT = PROJECT_ROOT / "generated" / "cs223_llm_step1_scanpy_analysis_v2.4.py"


def describe_h5ad(file_path: str):
    """Read one file's metadata without loading its expression matrix."""
    print(f"Reading disk-backed dataset metadata: {file_path}", flush=True)
    adata = ad.read_h5ad(file_path, backed="r")
    try:
        obs_columns = list(adata.obs.columns)
        batch_keywords = (
            "patient", "donor", "subject", "individual", "sample", "platform",
            "tech", "chemistry", "assay", "method", "batch", "protocol",
        )
        return {
            "num_cells": adata.n_obs,
            "num_genes": adata.n_vars,
            "obs_columns": obs_columns,
            "var_columns": list(adata.var.columns),
            "cluster_context": [
                col for col in obs_columns
                if any(key in col.lower() for key in ("cluster", "leiden", "louvain"))
            ],
            "batch_context": {
                col: int(adata.obs[col].nunique(dropna=True)) for col in obs_columns
                if any(key in col.lower() for key in batch_keywords)
            },
        }
    finally:
        adata.file.close()


def analyze_scrna_with_claude(file_paths, output_file_path: str):
    input_paths = [(PROJECT_ROOT / path).resolve().as_posix() for path in file_paths]
    if not input_paths:
        raise FileNotFoundError(f"No .h5ad files found in {DATA_DIR}")
    output_dir = (PROJECT_ROOT / output_file_path).resolve()
    output_file_path = output_dir.as_posix()
    dataset_metadata = {path: describe_h5ad(path) for path in input_paths}

    # Describe every dataset separately, keyed by absolute input path.
    file_path = list(dataset_metadata)
    num_cells = {path: info["num_cells"] for path, info in dataset_metadata.items()}
    num_genes = {path: info["num_genes"] for path, info in dataset_metadata.items()}
    obs_columns = {path: info["obs_columns"] for path, info in dataset_metadata.items()}
    var_columns = {path: info["var_columns"] for path, info in dataset_metadata.items()}
    cluster_context = {path: info["cluster_context"] for path, info in dataset_metadata.items()}
    batch_context = {path: info["batch_context"] for path, info in dataset_metadata.items()}

    prompt = f"""
    Act as an expert bioinformatician and Python developer specializing in single-cell RNA sequencing (scRNA-seq) analysis.

    Analyze all input datasets independently using the same workflow.
    Do not concatenate or integrate cells across different input files.
    Integration across patients/platforms should happen within each dataset.

    Define analyze_dataset(input_path, output_dir), then loop over all input
    paths sequentially, calling this function once per dataset.

    The dataset information below is keyed by input path. Use the metadata
    for the corresponding file when selecting patient/platform columns.
    Release each dataset from memory before processing the next file.

    Dataset information:
    - Cells: {num_cells}, Genes: {num_genes}
    - Cell metadata columns (obs): {obs_columns}
    - Gene metadata columns (var): {var_columns}
    - Context: {cluster_context}
    - Batch candidates (column: number of unique non-missing values): {batch_context}
    - Tissue context: tumor microenvironment (cancer), so expect malignant epithelial cells, CAFs and immune cells.

    Using Scanpy, write one script that performs QC, doublet removal, normalization, integration across
    patients and platforms, dimensionality reduction, clustering, and cell type annotation.

    Requirements:
    1. Input: "{file_path}"
        - process every path in the list independently.
        - Process all cells in each input file without tissue filtering.
        - Preserve the original tissue labels.
        - The supplied absolute paths identify filenames and metadata only.
        - Use only each input's filename when generating paths.
        - The generated script runs with the project root as its working directory.
        - Import pathlib.Path and construct inputs as:
              Path("data") / "<input_filename>.h5ad"
        - Define OUTPUT_ROOT = Path("output_v2.4").
        - Use filenames or filename stems as DATASET_META keys.
        - Do not embed machine-specific absolute paths anywhere in the code.
    2. Quality control and filtering:
        - Calculate QC metrics from unnormalized counts, including mitochondrial,
        ribosomal, and hemoglobin percentages when the genes are identifiable.
        - Keep cells with at least 200 detected genes.
        - Keep genes detected in at least 3 retained cells.
        - Keep cells with mitochondrial counts < 10% when mitochondrial QC is available; otherwise, report this and skip that filter.
        - Save QC plots before filtering and report cell/gene counts before and after filtering.
    3. Doublet removal (Scrublet):
        - Use the standalone scrublet.Scrublet class and scrub_doublets()
        separately for each sample. Avoid sc.pp.scrublet because the installed
        Windows version encounters an int32 overflow for large samples.
        Report failed samples as untested rather than assigning zero scores.
       - Run on RAW COUNTS before normalization, per sample/patient (use sc.pp.scrublet with batch_key,
         or scrublet directly per batch). Choose the sample/patient column from the candidates above.
       - Store doublet_score and predicted_doublet in obs, then remove predicted doublets.
       - Wrap in try/except: if Scrublet fails, log a warning and continue, never crash the pipeline.
    4. Normalization: normalize_total to 10,000, then log1p.
    5. Feature selection: HVGs (2000), using batch_key (patient) if available with flavor="seurat".
       - Preserve all-gene log-normalized expression for marker analysis. After identifying HVGs, use this exact order:
        
        all_genes = adata
        adata = all_genes[:, all_genes.var["highly_variable"]].copy()
        adata.raw = all_genes
        del all_genes

        Use adata.raw for marker scoring, marker ranking, and the marker dotplot.
    6. Scale HVGs with sc.pp.scale(zero_center=False, max_value=10), preserving sparse float32 X.
       Then run PCA (50 comps) with zero_center=True, svd_solver="arpack" for implicit sparse centering.
    7. Batch correction and integration:
       - Use Harmony via scanpy.external.pp.harmony_integrate on X_pca. If both patient and platform
         columns exist, build one combined categorical column (patient + "_" + platform) and use it as the key.
         Write the result to obsm["X_pca_harmony"].
       - Compute neighbors (30 PCs, n_neighbors=15) and UMAP from X_pca_harmony (use_rep="X_pca_harmony").
       - If harmonypy is not installed or integration fails, log a warning and fall back to uncorrected PCA.
    8. Clustering: Leiden, resolution 0.5, flavor="igraph", n_iterations=2, directed=False, key "leiden".
    9. Annotate Leiden clusters using original annotations and known markers.
       - Source obs columns: dataset_3 -> "Cell_type"; human_cell_landscape -> "Curated_annotation";
         Pancreas_Automatic -> "cell_type". Preserve existing columns and copy source labels
         to obs["cell_type_original"].
       - Summarize original cell-type proportions and mean marker scores per cluster.
       - Use the dominant original identity to identify broad cell types.
       - Refine T-cell clusters into CD8/Treg and myeloid clusters into macrophage/dendritic
         categories using these markers:
           CD8 T: CD3D, CD3E, CD8A, CD8B
           Treg: FOXP3, IL2RA, CTLA4
           Fibroblast/CAF: COL1A1, COL1A2, DCN, LUM, FAP
           Macrophage/TAM: CD68, CD163, C1QA, C1QB, CSF1R
           Dendritic: CD1C, FCER1A, CLEC9A, CLEC10A
       - Use all-gene log-normalized expression from adata.raw.
       - In dataset_3, identify malignant epithelial clusters using enrichment for the original
         "Ductal cell type 2" annotation, following the published classification.
       - Use CAF/TAM labels only for tumor-associated populations.
         Keep normal datasets' original broad identities.
       - Retain other cell types; label mixed or unsupported clusters "Uncertain".
       - Save one label per cluster in output_dir / "cluster_annotation.csv" and map it onto
         cells as obs["cluster_cell_type"]. Save marker dotplots for review.
       - Rank genes by Leiden (Wilcoxon, use_raw=True); save top 10 per cluster as
         figures/cluster_markers.csv.
    10. Figures:
       - use matplotlib Agg backend
       - Inside analyze_dataset, create a figures subdirectory under the current dataset's output_dir.
       - Set sc.settings.figdir to that figures directory.
       - Save all plots for this dataset there.
       - QC violin (n_genes_by_counts, total_counts, pct_counts_mt) BEFORE filtering
       - Scrublet doublet score histogram
       - HVG plot and PCA variance ratio
       - UMAP colored by leiden, cell_type_original, cluster_cell_type, and available patient/platform columns
         (one before and one after Harmony if feasible, otherwise after only)
       - Dotplot of the annotation markers grouped by cluster_cell_type, using adata.raw
    11. Output:
            - Create a separate directory for each dataset:
                output_dir = OUTPUT_ROOT / Path(input_path).stem
            - Save <input_stem>_annotated.h5ad inside that directory.
            - Save figures and cluster_markers.csv in output_dir / "figures".
            - Create directories as needed.
            - Do not overwrite input files.
            - Write with compression="gzip" or "lzf".
            - Use slash-free saved keys/column names, e.g. score_Fibroblast_CAF.

    Computer limit: 32 GB RAM.
        - Keep expression matrices sparse and float32 wherever possible.
        - Convert expression data to float32 before memory-intensive processing.
        - Avoid unnecessary full-matrix copies, including a counts layer
        if it is not needed after doublet detection.
        - Preserve adata.X during cleanup; never delete adata.layers[None], which refers to X.
        - Avoid explicitly densifying the cell-by-HVG matrix.
        - Use sparse-compatible scaling and PCA with implicit centering.
        - Preserve all-gene log-normalized expression for marker analysis.
        - Release unused objects between datasets.

    
    - Clear comments for each step and print progress messages (flush=True).
    - Output ONLY the complete, self-contained Python script wrapped in ```python ... ``` without omitting any steps.
    """

    max_tokens = 16000
    print(f"Sending dataset context to Claude: model=claude-sonnet-5-5, max_tokens={max_tokens}, effort=medium", flush=True)
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=max_tokens,
        output_config={"effort": "medium"},
        cache_control={"type": "ephemeral"},
        messages=[{"role": "user", "content": prompt}],
    )
    text_block = next((block for block in response.content if block.type == "text"), None)
    analysis_strategy = text_block.text if text_block else "No text response generated"

    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            "Claude reached max_tokens. Increase the response token limit before "
            "retrying; truncated code will not be executed."
        )

    code_block_match = re.search(r"```(?:python)?\s*(.*?)\s*```", analysis_strategy, re.DOTALL)
    generated_code = code_block_match.group(1).strip() if code_block_match else analysis_strategy.strip()

    # Syntax guard: do not execute code that does not compile.
    compile(generated_code, str(GENERATED_SCRIPT), "exec")
    GENERATED_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    GENERATED_SCRIPT.write_text(generated_code + "\n", encoding="utf-8")
    print(f"Generated script saved: {GENERATED_SCRIPT}", flush=True)
    print(analysis_strategy, flush=True)

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["MPLBACKEND"] = "Agg"  # no display on the cluster
    result = subprocess.run(
        [sys.executable, "-u", str(GENERATED_SCRIPT)],
        cwd=PROJECT_ROOT,
        env=environment,
    )
    if result.returncode == 0:
        print(
            f"Analysis process finished. Outputs are under: {output_dir}",
            flush=True,
        )
    else:
        print(f"Execution failed with return code {result.returncode}", flush=True)
    return result.returncode


if __name__ == "__main__":
    file_paths = sorted(DATA_DIR.glob("*.h5ad"))
    #file_paths = sorted(
       # path for path in DATA_DIR.glob("*.h5ad")
       # if path.name != "pdac_atlas_init.h5ad"
   # )
    raise SystemExit(analyze_scrna_with_claude(file_paths, output_file_path))
