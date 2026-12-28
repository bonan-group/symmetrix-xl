"""Compare complete mh0_applications runs, including every saved MD frame."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(files):
    data = {}
    for path in files:
        record = json.loads(path.read_text())
        if len(record["cells"]) != record["args"]["count"]:
            raise ValueError("incomplete record")
        fields = ["energy", "positions", "forces", "stress", "momenta", "kinetic"]
        if record["args"].get("variable_cell"):
            fields.extend(["cell", "max_gradient"])
        with np.load(path.with_suffix(".npz")) as samples:
            for cell in record["cells"]:
                k = cell["id"]
                if k in data:
                    raise ValueError(f"duplicate trajectory {k}")
                data[k] = (
                    record,
                    cell,
                    {p: samples[f"{k}_{p}"] for p in fields},
                )
    return data


def compare(reference, candidate):
    if not candidate or reference.keys() != candidate.keys():
        raise ValueError("trajectory membership differs")
    maxima = {}
    changes = []
    for k, (rec, c, actual) in candidate.items():
        baseline, ref, expected = reference[k]
        for field in (
            "model_sha256",
            "skin",
            "properties",
            "precision",
            "space",
            "extension_sha256",
        ):
            if rec[field] != baseline[field]:
                raise ValueError(f"{field} mismatch")
        if (
            any(rec["args"][k] != baseline["args"][k] for k in ("job", "steps"))
            or rec["args"].get("optimizer", "fire")
            != baseline["args"].get("optimizer", "fire")
            or rec["args"].get("variable_cell", False)
            != baseline["args"].get("variable_cell", False)
            or c["atoms"] != ref["atoms"]
        ):
            raise ValueError("workload mismatch")
        if c["steps"] != ref["steps"]:
            changes.append(k)
        for key, x in actual.items():
            if x.shape != expected[key].shape:
                raise ValueError("frame count or shape mismatch")
            error = float(np.max(np.abs(x - expected[key])))
            if not np.isfinite(error):
                raise ValueError("nonfinite comparison")
            maxima[key] = max(maxima.get(key, 0.0), error)
    return {"count": len(candidate), "step_changes": changes, "max_abs": maxima}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.reference), load(args.candidate))))
