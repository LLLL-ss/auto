"""Full-pipeline A/B of a geometry-only topology-inspired candidate ranker."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import validate_corridor_anchor_release as anchor

APP = Path(__file__).resolve().parents[1]
RECORD = APP.parents[1] / "07_整理记录/TopoMLP几何推理实验"
CASES = anchor.CASES + (("left_holdout", "云E29415_1", 6656, 6800, (6729,)),)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare"), required=True)
    parser.add_argument("--cases", default="")
    args = parser.parse_args()
    selected = set(filter(None, args.cases.split(",")))
    validation = anchor.bend.validation
    validation.BASELINE = RECORD / "修改前_v0.18.3"
    validation.CASES = CASES
    validation.run_case = anchor.run_case
    output = RECORD / "pipeline_validation"
    if args.mode == "compare":
        validation.compare(output, selected)
        return
    if args.mode == "after":
        sys.path.insert(0, str(APP))
        import ruralav.config as config
        load = config.load_config

        def experimental_config(*positional, **kwargs):
            cfg = load(*positional, **kwargs)
            cfg = copy.deepcopy(cfg)
            cfg["road_guidance"]["topology_reasoning"] = True
            return cfg

        config.load_config = experimental_config
    validation.run(args.mode, output, selected)


if __name__ == "__main__":
    main()
