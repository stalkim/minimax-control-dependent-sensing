"""File layout shared by the recorded and regenerated experiments."""

import csv
import json

import numpy as np


def campaign_paths(results):
    return results / "run_vector_v2_20260923", results / "run_floor_v1_20260923"


def admission(results, policy):
    return json.loads((results / f"{policy}_design" / "admission.json").read_text())


def manifest(run):
    return json.loads((run / "manifest.json").read_text())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def poles(matrix):
    return [[float(v.real), float(v.imag)] for v in np.linalg.eigvals(matrix)]
