"""
Databricks job: train, compare the model with the baselines, then keep the run folder.

Usage (set by databricks.yml): databricks_job.py <repo folder> <config, relative to the repo>

The run writes to local disk because Unity Catalog volumes do not support appending
or random writes. The folder is copied to the volume once, when the run ends.
"""

import shutil
import sys
import time
from pathlib import Path

repo, config_path = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(repo))

import run  # noqa: E402
from utils import load_config  # noqa: E402

config = repo / config_path
for mode in (["--mode", "train"], ["--mode", "inference", "--compare-baselines"]):
    sys.argv = ["run.py", "--config", str(config), *mode]
    run.main()  # exits with an error code if the step fails

run_dir = load_config(config).get_output_directory()
kept = Path("/Volumes/workspace/default/basket/runs") / time.strftime("tgn_next_grocery_%Y%m%d_%H%M%S")
shutil.copytree(run_dir, kept)
print(f"Run folder copied to {kept}")
