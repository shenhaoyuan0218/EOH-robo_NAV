# Copyright (c) 2026 Fei Liu. MIT License.

import os


def create_folders(output_dir: str) -> None:
    for subdir in (
        "results",
        "results/pops",
        "results/pops_best",
        "results/samples",
    ):
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
