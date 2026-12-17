# PDAC Analysis Pipeline

This project analyzes PDAC single-cell RNA-seq data through preprocessing,
CellTypist annotation, cell-cell interaction analysis, candidate antigen
screening, normal-reference screening, and BubbleTree visualization.

## Project layout

```text
PDAC_analysis/
├── pdac_pipeline.py
├── requirements.txt
├── scripts/
│   ├── cs223_llm_step1_scanpy_analysis_v2.5.py
│   ├── cs223_llm_step1_scanpy_analysis_v2.4.py
│   ├── reannotate_dataset_with_celltypist.py
│   ├── c223_PDAC_step2a_v2.1.py
│   ├── step_2b_v2.1.py
│   ├── step_3a_candidate_antigens.py
│   ├── step_3b_normal_reference_screening.py
│   └── bubbletree_v9.py
├── data/
└── output/
```

The original analysis scripts remain separate. `pdac_pipeline.py` runs them
as independent Python processes.

## Installation

Python 3.10 or newer is recommended. Create a virtual environment from the
project root:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS/WSL
# .venv\\Scripts\\activate       # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CellTypist downloads the configured public model on its first run. Internet
access is also used for the HGNC gene reference and optional SigCom/LINCS
queries.

## Input data

Place converted `.h5ad` files in `data/`. The configured dataset names are:

```text
data/dataset_3.h5ad
data/human_cell_landscape_at single_cell_level.h5ad
data/Pancreas_Automatic_cell_type.h5ad
```

At startup, `pdac_pipeline.py` automatically renames these incoming files to
the canonical names above when they are present:

```text
30747cff-bc75-41f1-8d64-e6144075ff5a_init.h5ad -> Pancreas_Automatic_cell_type.h5ad
StdWf1_PRJCA001063_CRC_besca2.raw.h5ad          -> dataset_3.h5ad
f6271b1a-71f7-4c4e-a109-c9949ac42bc1_init.h5ad -> human_cell_landscape_at single_cell_level.h5ad
```

Existing destination files are never overwritten. The pipeline also accepts
the pancreas source extension `.h5ed` as written in the project notes.

## Running the pipeline

Run the complete workflow:

```bash
python pdac_pipeline.py --stage all
```

Run individual stages:

```bash
python pdac_pipeline.py --stage preprocess
python pdac_pipeline.py --stage reannotate --datasets dataset_3
python pdac_pipeline.py --stage step2 --skip-search
python pdac_pipeline.py --stage step3
python pdac_pipeline.py --stage bubbletree
```

Run CellTypist for all configured datasets:

```bash
python pdac_pipeline.py --stage reannotate \
  --datasets dataset_3 human_cell_landscape pancreas
```

Step 2 and Step 3a are currently designed around `dataset_3`. Step 3b also
requires reannotated normal-reference datasets.

## Outputs

```text
output_v2.4/                              # Step 1 processed atlases
output/*_immune_celltypist/               # CellTypist outputs
output/step2a_v2.1/dataset_3/              # LIANA results
output/step2b_v2.1/dataset_3/              # DE/signature/LINCS results
output/step3a_candidate_antigens/          # Candidate antigens
output/step3b_normal_reference_screening/  # Reference screen
output/bubbletree_v9_step1/                # BubbleTree Step 1
output/bubbletree_v9_step3/                # BubbleTree Step 3
```

## Memory considerations

The pancreas atlas contains approximately one million cells and can require
substantial RAM during Scanpy preprocessing. Exit code `-9` usually means the
operating system killed the process for exceeding available memory. Process
`dataset_3` first, and process the large reference atlas separately with
adequate RAM or a memory-reduced preprocessing configuration.

## Re-running

CellTypist skips an existing reannotation output unless overwrite is requested
from its standalone script. Other stages generally rerun and may replace files
in their output directories. Back up important results before a full rerun.

# Running the AI prompting code to generate scRNA-seq script

legacy_scripts/scRNAseq_llm_analysis_step1_v2.py generated the original cs223_llm_step1_scanpy_analysis.py script. Subsequent debugging and revisions produced version 2.5, which the final pipeline uses for scRNA-seq preprocessing and initial cell-type annotation.

To run the this Ai promting script：

Place the input `.h5ad` files in `data/`. From the repository root, run the following in PowerShell. Skip the first line if `ANTHROPIC_API_KEY` is already set.

```powershell
$env:ANTHROPIC_API_KEY = "your-api-key"
python -u .\legacy_scripts\scRNAseq_llm_analysis_step1_v2.py 2>&1 | Tee-Object -FilePath .\step1_v2.log
```

The command displays progress in the terminal and saves a copy to `step1_v2.log`.