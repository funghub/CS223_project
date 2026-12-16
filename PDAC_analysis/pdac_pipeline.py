#!/usr/bin/env python3
"""Run the PDAC analysis as a sequence of separate scripts.

Expected project layout:

    project_root/
    ├── pdac_pipeline.py
    ├── scripts/
    │   ├── cs223_llm_step1_scanpy_analysis_v2.4.py
    │   ├── reannotate_dataset_with_celltypist.py
    │   ├── c223_PDAC_step2a_v2.1.py
    │   ├── step_2b_v2.1.py
    │   ├── step_3a_candidate_antigens.py
    │   ├── step_3b_normal_reference_screening.py
    │   └── bubbletree_v9.py
    ├── data/
    └── output/

The original scripts are not imported or modified. They are launched as
independent Python processes from the project root so their existing relative
paths and command-line interfaces continue to work.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path


SCRIPT_NAMES = {
    "preprocess": "cs223_llm_step1_scanpy_analysis_v2.5.py",
    "reannotate": "reannotate_dataset_with_celltypist.py",
    "step2a": "c223_PDAC_step2a_v2.1.py",
    "step2b": "step_2b_v2.1.py",
    "step3a": "step_3a_candidate_antigens.py",
    "step3b": "step_3b_normal_reference_screening.py",
    "bubbletree": "bubbletree_v9.py",
}

# Incoming filenames -> canonical filenames used by the analysis scripts.
# The scripts currently use the longer atlas names for the two reference files.
INPUT_RENAMES = {
    "30747cff-bc75-41f1-8d64-e6144075ff5a_init.h5ad":
        "Pancreas_Automatic_cell_type.h5ad",
    "StdWf1_PRJCA001063_CRC_besca2.raw.h5ad": "dataset_3.h5ad",
    "f6271b1a-71f7-4c4e-a109-c9949ac42bc1_init.h5ad":
        "human_cell_landscape_at single_cell_level.h5ad",
    # Accept the extension as written in the request as well.
    "30747cff-bc75-41f1-8d64-e6144075ff5a_init.h5ed":
        "Pancreas_Automatic_cell_type.h5ad",
}


# LEGACY_SCRIPT_NAMES = {
#     "step2a": "c223_PDAC_step2a_v2.1.py",
#     "step2b": "step_2b_v2.1.py",
# }


class PDACPipeline:
    def __init__(self, root: Path, scripts_dir: Path):
        self.root = root.resolve()
        self.scripts_dir = scripts_dir.resolve()

    def script(self, stage: str) -> Path:
        path = self.scripts_dir / SCRIPT_NAMES[stage]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {stage} script: {path}")
        return path

    def run_script(self, stage: str, *arguments: str) -> None:
        path = self.script(stage)
        command = [sys.executable, str(path), *arguments]
        logging.info("Running: %s", " ".join(command))
        result = subprocess.run(command, cwd=self.root)
        if result.returncode != 0:
            raise RuntimeError(
                f"Stage '{stage}' failed with exit code {result.returncode}"
            )

    def validate_layout(self) -> None:
        if not (self.root / "data").is_dir():
            logging.warning("Data directory does not exist yet: %s", self.root / "data")
        for stage in SCRIPT_NAMES:
            self.script(stage)

    def rename_input_files(self) -> None:
        """Rename incoming atlas files to the names expected by the scripts."""
        data_dir = self.root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for source_name, target_name in INPUT_RENAMES.items():
            source = data_dir / source_name
            target = data_dir / target_name
            if not source.exists():
                continue
            if target.exists():
                logging.warning(
                    "Keeping existing input %s; source %s was not overwritten.",
                    target.name,
                    source.name,
                )
                continue
            source.rename(target)
            logging.info("Renamed input: %s -> %s", source.name, target.name)

    def preprocess(self) -> None:
        self.run_script("preprocess")

    def reannotate(self, datasets: list[str]) -> None:
        self.run_script("reannotate", "--datasets", *datasets)

    def step2(
        self,
        prepare_only: bool = False,
        skip_search: bool = False,
        search_only: bool = False,
        n_perms: int = 1000,
    ) -> None:
        if search_only:
            self.run_script("step2b", "--search-only")
            return

        if prepare_only:
            self.run_script("step2a", "--prepare-only")
        else:
            self.run_script("step2a", "--n-perms", str(n_perms))

        # --skip-search computes and saves the Step 2b signature without
        # querying SigCom. Step 2b --prepare-only expects it to already exist.
        if prepare_only or skip_search:
            self.run_script("step2b", "--skip-search")
        else:
            self.run_script("step2b")

    def step3(self) -> None:
        """Run candidate-antigen nomination followed by normal-reference screening."""
        self.run_script("step3a")
        self.run_script("step3b")

    def bubbletree(self, step: int, datasets: list[str]) -> None:
        output_names = {
            "dataset_3": "dataset_3_immune_celltypist",
            "human_cell_landscape": "human_cell_landscape_immune_celltypist",
            "pancreas": "Pancreas_Automatic_cell_type_immune_celltypist",
        }
        output_dir = self.root / "output" / f"bubbletree_v9_step{step}"
        output_dir.mkdir(parents=True, exist_ok=True)
        for dataset in datasets:
            output_name = output_names[dataset]
            input_file = self.root / "processed_data" / f"{output_name}.h5ad"
            if not input_file.is_file():
                raise FileNotFoundError(
                    "BubbleTree input is missing; run preprocessing and reannotation first: "
                    f"{input_file}"
                )
            self.run_script("bubbletree", "--step", str(step), str(input_file))

    def run(
        self,
        stage: str,
        datasets: list[str],
        prepare_only: bool,
        skip_search: bool,
        search_only: bool,
        n_perms: int,
    ) -> None:
        self.rename_input_files()
        self.validate_layout()
        if stage in {"preprocess", "all"}:
            self.preprocess()
        if stage in {"reannotate", "all"}:
            self.reannotate(datasets)
        if stage == "all":
            self.bubbletree(1, datasets)
        if stage in {"step2", "all"}:
            self.step2(prepare_only, skip_search, search_only, n_perms)
        if stage in {"step3", "all"}:
            self.step3()
        if stage == "bubbletree":
            self.bubbletree(1, datasets)
            self.bubbletree(3, ["dataset_3"])
        elif stage == "all":
            self.bubbletree(3, ["dataset_3"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root containing data/, output/, and scripts/.",
    )
    parser.add_argument(
        "--scripts-dir",
        type=Path,
        default=None,
        help="Directory containing the analysis scripts; defaults to root/scripts.",
    )
    parser.add_argument(
        "--stage",
        choices=["preprocess", "reannotate", "step2", "step3", "bubbletree", "all"],
        default="all",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["dataset_3", "human_cell_landscape", "pancreas"],
        default=["dataset_3", "human_cell_landscape", "pancreas"],
        help="Datasets passed to CellTypist. Step 2 currently uses dataset_3.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--n-perms", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    scripts_dir = (args.scripts_dir or root / "scripts").resolve()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    PDACPipeline(root, scripts_dir).run(
        args.stage,
        args.datasets,
        args.prepare_only,
        args.skip_search,
        args.search_only,
        args.n_perms,
    )


if __name__ == "__main__":
    main()
