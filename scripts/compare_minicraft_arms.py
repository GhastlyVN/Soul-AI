"""Paired comparison of two MiniCraft arms on the same dev block.

Both inputs are result JSONs from `experiment_minicraft_control.py`; the
per-seed brain rows live in `comparisons.brain_vs_random.variant`. The gate is
computed with the project's own `compare`/`bootstrap_lower`, not a re-
implementation, so the pre-registered recipe is what actually runs.
"""

import argparse
import json

from scripts.experiment_minicraft_control import compare


def brain_rows(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data, data["comparisons"]["brain_vs_random"]["variant"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("control", help="result JSON of the control arm")
    ap.add_argument("variant", help="result JSON of the variant arm")
    ap.add_argument("--out", help="write the comparison JSON here")
    args = ap.parse_args()

    control, base = brain_rows(args.control)
    variant, var = brain_rows(args.variant)
    assert [r["seed"] for r in base] == [r["seed"] for r in var], \
        "arms must be evaluated on the same seed list, in the same order"

    result = compare("variant_vs_control", base, var)
    result["control_file"] = args.control
    result["variant_file"] = args.variant
    result["control_config"] = control.get("protocol", {})
    result["variant_config"] = variant.get("protocol", {})
    primary, secondary = result["success"], result["reward"]
    result["verdict"] = ("PASS" if primary["bootstrap_lower_95"] > 0 else
                         "PARTIAL" if secondary["bootstrap_lower_95"] > 0 else
                         "FAIL")
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
