#!/usr/bin/env python3
"""Build model-independent groups from saved cross-modal support trajectories."""

import argparse
import csv
import os
from pathlib import Path

import torch


STATE_NAMES = (
    "both_unsupported",
    "text_only",
    "visual_only",
    "both_supported",
)
GROUP_NAMES = (
    "stable_0",
    "one_transition_1",
    "multi_transition_2plus",
)


def state_from_margins(text_margin, visual_margin):
    """Encode the four support states from the existing zero-margin rule."""
    text_supported = text_margin > 0
    visual_supported = visual_margin > 0
    return text_supported.long() + 2 * visual_supported.long()


def canonical_ids(payload, layer):
    if payload["task"] == "lp":
        return payload["eval_idx"].long()
    return layer["eval_nodes"].long()


def verify_alignment(payload, layers):
    reference_ids = canonical_ids(payload, layers[0])
    expected_count = reference_ids.numel()
    for layer in layers:
        ids = canonical_ids(payload, layer)
        if ids.numel() != expected_count or not torch.equal(ids, reference_ids):
            raise ValueError(
                "Layer sample IDs are not exactly aligned. "
                "Trajectory grouping would be invalid for this diagnostic payload."
            )
    return reference_ids


def build_payload(source_path):
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    layers_by_k = source["layers"]
    ks = sorted(int(k) for k in layers_by_k)
    if len(ks) < 2:
        raise ValueError(f"Need at least two diagnostic layers, got {ks}.")

    layers = [layers_by_k[k] for k in ks]
    sample_ids = verify_alignment(source, layers)
    states = torch.stack(
        [state_from_margins(layer["text_margin"], layer["visual_margin"]) for layer in layers],
        dim=1,
    )
    transitions = (states[:, 1:] != states[:, :-1]).sum(dim=1).long()
    group_id = torch.where(
        transitions == 0,
        torch.zeros_like(transitions),
        torch.where(transitions == 1, torch.ones_like(transitions), torch.full_like(transitions, 2)),
    )

    group_indices = {name: torch.nonzero(group_id == index, as_tuple=False).flatten()
                     for index, name in enumerate(GROUP_NAMES)}
    output = {
        "schema_version": 1,
        "source_diagnostic": os.path.basename(source_path),
        "task": source["task"],
        "data_root": source["data_root"],
        "eval_split": source["eval_split"],
        "layers": torch.tensor(ks, dtype=torch.long),
        "state_names": STATE_NAMES,
        "group_names": GROUP_NAMES,
        "sample_ids": sample_ids,
        "states": states,
        "num_transitions": transitions,
        "group_id": group_id,
        "group_indices": group_indices,
    }
    if source["task"] == "lp":
        output["sample_id_name"] = "eval_idx"
    else:
        output["sample_id_name"] = "node_id"
    return output


def rows_for_payload(dataset, payload):
    total = payload["sample_ids"].numel()
    for index, name in enumerate(GROUP_NAMES):
        count = int((payload["group_id"] == index).sum().item())
        yield {
            "dataset": dataset,
            "task": payload["task"],
            "group": name,
            "num_transitions": "0" if index == 0 else "1" if index == 1 else "2+",
            "count": count,
            "rate": count / total if total else 0.0,
            "total": total,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", default="diagnostic_outputs")
    parser.add_argument("--output_dir", default="trajectory_groups")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["books_lp", "books_nc"],
        help="Dataset prefixes, or 'all' for every *_agreement.pt input.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.datasets == ["all"]:
        datasets = [path.name.removesuffix("_agreement.pt") for path in sorted(input_dir.glob("*_agreement.pt"))]
    else:
        datasets = args.datasets

    summary_rows = []
    for dataset in datasets:
        source_path = input_dir / f"{dataset}_agreement.pt"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        payload = build_payload(source_path)
        target_path = output_dir / f"{dataset}_trajectory_groups.pt"
        torch.save(payload, target_path)
        rows = list(rows_for_payload(dataset, payload))
        summary_rows.extend(rows)
        print(f"{dataset}: saved {target_path}")
        for row in rows:
            print(f"  {row['group']}: {row['count']}/{row['total']} ({row['rate']:.2%})")

    summary_path = output_dir / "trajectory_group_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "task", "group", "num_transitions", "count", "rate", "total"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"summary: saved {summary_path}")


if __name__ == "__main__":
    main()
