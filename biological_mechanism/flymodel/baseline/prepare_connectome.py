"""Extract PN–KC connection statistics from downloaded FlyWire CSV tables."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import PROJECT_ROOT


PN_TYPE = re.compile(r"^([^_]+)_(?:adPN|lPN|vPN|lvPN|ilPN|il2PN|l2PN)$")
EXCLUDED_GLOMERULI = {"VP1d", "VP1l+", "VP1m", "VP2", "VP4", "V"}
TABLE_NAMES = ("classification.csv", "consolidated_cell_types.csv", "connections_princeton.csv")


def find_table(root: Path, name: str) -> Path:
    """Prefer an uncompressed table when both forms are present."""
    for path in (root / name, root / f"{name}.gz"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Expected {root / name} or {root / (name + '.gz')}")


def read_table(path: Path, required: tuple[str, ...] = ()) -> Iterator[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        yield from reader


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_statistics(raw_root: Path) -> dict:
    """Aggregate the strict 50-glomerulus PN–KC graph in matrix row order."""
    classification, cell_types, connections = paths = [find_table(raw_root, name) for name in TABLE_NAMES]
    pn_ids, kc_ids = set(), set()
    for row in read_table(classification, ("root_id", "class", "sub_class")):
        if row["class"] == "ALPN" and row["sub_class"] == "uniglomerular":
            pn_ids.add(row["root_id"])
        elif row["class"] == "Kenyon_Cell":
            kc_ids.add(row["root_id"])

    pn_glomeruli = {}
    for row in read_table(cell_types, ("root_id", "primary_type")):
        if row["root_id"] in pn_ids:
            match = PN_TYPE.fullmatch(row["primary_type"].strip())
            if match and match.group(1) not in EXCLUDED_GLOMERULI:
                pn_glomeruli[row["root_id"]] = match.group(1)
    glomeruli = sorted(set(pn_glomeruli.values()))
    if len(glomeruli) != 50:
        raise ValueError(f"Expected 50 included glomeruli, found {len(glomeruli)}: {glomeruli}")

    pair_counts = defaultdict(int)
    source_rows = 0
    for row in read_table(connections, ("pre_root_id", "post_root_id", "syn_count")):
        glomerulus = pn_glomeruli.get(row["pre_root_id"])
        if glomerulus is not None and row["post_root_id"] in kc_ids:
            pair_counts[(glomerulus, row["post_root_id"])] += int(row["syn_count"])
            source_rows += 1
    if not pair_counts:
        raise ValueError("No PN–KC connections were found in the supplied tables")

    # These orders define the empirical source vector used by the formal sampler.
    connected_kcs = sorted({kc for _, kc in pair_counts})
    glomerulus_index = {name: index for index, name in enumerate(glomeruli)}
    kc_index = {root_id: index for index, root_id in enumerate(connected_kcs)}
    adjacency = np.zeros((50, len(connected_kcs)), dtype=np.uint8)
    syn_count = np.zeros(adjacency.shape, dtype=np.uint32)
    for (glomerulus, kc), count in pair_counts.items():
        row, column = glomerulus_index[glomerulus], kc_index[kc]
        adjacency[row, column] = 1
        syn_count[row, column] = count
    nonzero = syn_count[adjacency.astype(bool)]
    fan_in = adjacency.sum(axis=0, dtype=np.int32)
    fan_out = adjacency.sum(axis=1, dtype=np.int32)
    edges = int(adjacency.sum())
    return {
        "schema_version": 1,
        "glomeruli": glomeruli,
        "connected_kcs": connected_kcs,
        "shape": list(adjacency.shape),
        "n_edges": edges,
        "density": edges / adjacency.size,
        "fan_in": fan_in.tolist(),
        "fan_out": fan_out.tolist(),
        "syn_count_nonzero": nonzero.astype(int).tolist(),
        "summary": {
            "classification_alpn_uniglomerular": len(pn_ids),
            "classification_kenyon_cell": len(kc_ids),
            "typed_included_pns": len(pn_glomeruli),
            "connected_kcs": len(connected_kcs),
            "connection_source_rows": source_rows,
            "fan_in_mean": float(fan_in.mean()),
            "fan_in_min": int(fan_in.min()),
            "fan_in_max": int(fan_in.max()),
            "fan_out_mean": float(fan_out.mean()),
            "fan_out_min": int(fan_out.min()),
            "fan_out_max": int(fan_out.max()),
            "syn_count_mean": float(nonzero.mean()),
            "syn_count_min": int(nonzero.min()),
            "syn_count_max": int(nonzero.max()),
        },
        "provenance": {
            "rules": {
                "pn": "class=ALPN; sub_class=uniglomerular",
                "kc": "class=Kenyon_Cell",
                "glomerulus": PN_TYPE.pattern,
                "excluded_glomeruli": sorted(EXCLUDED_GLOMERULI),
                "connections": "official Princeton thresholded file; sum across neuropils and PNs by glomerulus-to-KC",
                "population": "connected KCs only",
                "source_vector_order": "row-major matrix order; sorted glomerulus names and sorted KC root_id strings",
            },
            "files": {path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size} for path in paths},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-flywire-root", type=Path, required=True,
                        help="Directory containing the three FlyWire tables, as .csv or .csv.gz")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "flywire_stats.json")
    args = parser.parse_args()
    statistics = extract_statistics(args.raw_flywire_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(statistics, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {args.output}: shape={statistics['shape']}, "
          f"nonzero={statistics['n_edges']}, density={statistics['density']:.10f}")


if __name__ == "__main__":
    main()
