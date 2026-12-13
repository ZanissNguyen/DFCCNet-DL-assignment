# -*- coding: utf-8 -*-
"""
Lint every YAML in configs/ against the keys the scripts really read.

    python check_configs.py

load_config() silently ignores unknown keys, so a typo (e.g. `learning_rat`) falls back to default.yaml without any warning.
This reports, per config file and section:
  * UNKNOWN keys   - in the YAML but neither in default.yaml's section nor read by the section's script (probable typo)
  * MISSING keys   - read by the script (`cfg.<key>`) but absent from the merged config (would raise AttributeError at run time)
Exit code 1 if anything is reported.
"""
import re
import sys
from pathlib import Path

from config import DEFAULT_CONFIG, REPO_ROOT, _read, load_config

SCRIPT = {"train": "train.py", "test": "test.py", "generate_conv": "generate_conv.py", "density_show": "density_show.py",
          "generate_density": "generate_density.py", "evaluation": "evaluation.py", "eval_baseline": "evaluation.py",
          "error_analysis": "analyze_errors.py",
          "compare_models": "compare_models.py", "plot_curves": "plot_curves.py", "gt_density": "probe_gt_density.py"}
default = _read(DEFAULT_CONFIG)
accessed = {s: set(re.findall(r"\bcfg\.([A-Za-z_]\w*)", (REPO_ROOT / f).read_text(encoding="utf-8"))) for s, f in SCRIPT.items()}
common_keys = set(default["common"])
problems = 0
for path in sorted(Path(REPO_ROOT / "configs").glob("*.yaml")):
    data = _read(path)
    for section, block in data.items():
        if section != "common" and section not in SCRIPT:
            print("{}: UNKNOWN SECTION '{}'".format(path.name, section)); problems += 1; continue
        allowed = set(default.get(section, {})) | (accessed[section] if section != "common" else set())
        unknown = sorted(set(block or {}) - allowed - (common_keys if section != "common" else set()))
        if unknown:
            print("{}: [{}] UNKNOWN keys {}".format(path.name, section, unknown)); problems += 1
        if section != "common":
            flat = load_config(section, argv=["-c", str(path)])
            missing = sorted(k for k in accessed[section] if k not in flat)
            if missing:
                print("{}: [{}] MISSING keys {}".format(path.name, section, missing)); problems += 1
print("checked {} config files, {} problem(s)".format(len(list(Path(REPO_ROOT / 'configs').glob('*.yaml'))), problems))
sys.exit(1 if problems else 0)
