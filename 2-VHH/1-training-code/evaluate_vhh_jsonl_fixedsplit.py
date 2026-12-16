#!/usr/bin/env python3
"""
evaluate_vhh_jsonl_fixedsplit.py

"Evaluation" is the metric-computation process, not the name of a dataset.
This program performs the final held-out test evaluation for a fixed
ProteinMPNN-VHH model version.

It compares:
  1. Official vanilla ProteinMPNN v_48_020.
  2. The locked ProteinMPNN-VHH best-validation checkpoint.

The two models use:
  - the same sealed test JSONL;
  - the same featurized batches;
  - matched deterministic autoregressive decoding orders.

No model weights are updated.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from utils import StructureDataset
from model_utils_vhh import ProteinMPNN, featurize
from training_vhh_jsonl_fixedsplit import VHHStructureLoader, load_jsonl


REGIONS = ("ALL_HCDR", "HCDR1", "HCDR2", "HCDR3")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[ProteinMPNN, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint lacks model_state_dict: {checkpoint_path}"
        )

    if "num_edges" in checkpoint:
        checkpoint_edges = int(checkpoint["num_edges"])
        if checkpoint_edges != args.num_neighbors:
            raise ValueError(
                f"Checkpoint neighbour mismatch for {checkpoint_path}: "
                f"checkpoint={checkpoint_edges}, evaluator={args.num_neighbors}"
            )

    model = ProteinMPNN(
        node_features=args.hidden_dim,
        edge_features=args.hidden_dim,
        hidden_dim=args.hidden_dim,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        k_neighbors=args.num_neighbors,
        dropout=args.dropout,
        # Evaluation uses model.eval(), so training augmentation is disabled.
        # Setting zero here makes that intent explicit.
        augment_eps=0.0,
    ).to(device)

    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected strict-load result for {checkpoint_path}: "
            f"{incompatible}"
        )

    model.eval()
    return model, checkpoint


def validate_fixed_sets(
    train_entries: list[dict],
    valid_entries: list[dict],
    test_entries: list[dict],
) -> None:
    actual = {
        "train": len(train_entries),
        "valid": len(valid_entries),
        "test": len(test_entries),
    }
    expected = {"train": 1752, "valid": 219, "test": 219}
    if actual != expected:
        raise RuntimeError(
            f"Fixed-split entry counts changed: "
            f"expected={expected}, actual={actual}"
        )

    component_sets = {
        "train": {
            entry["core95_component_id"] for entry in train_entries
        },
        "valid": {
            entry["core95_component_id"] for entry in valid_entries
        },
        "test": {
            entry["core95_component_id"] for entry in test_entries
        },
    }

    for first, second in (
        ("train", "valid"),
        ("train", "test"),
        ("valid", "test"),
    ):
        overlap = component_sets[first] & component_sets[second]
        if overlap:
            raise RuntimeError(
                f"95% component leakage between {first} and {second}: "
                f"{sorted(overlap)}"
            )


def make_region_masks(
    batch: list[dict],
    mask: torch.Tensor,
    chain_m: torch.Tensor,
    chain_encoding: torch.Tensor,
) -> dict[str, torch.Tensor]:
    batch_size, max_length = chain_m.shape
    region_masks = {
        region: torch.zeros(
            (batch_size, max_length),
            dtype=torch.float32,
            device=chain_m.device,
        )
        for region in REGIONS
    }

    region_masks["ALL_HCDR"] = mask * chain_m

    for batch_index, entry in enumerate(batch):
        active = region_masks["ALL_HCDR"][batch_index] > 0.5
        active_chain_ids = torch.unique(
            chain_encoding[batch_index][active]
        )

        if active_chain_ids.numel() != 1:
            raise RuntimeError(
                f"{entry['name']}: expected one designable VHH chain, "
                f"found {active_chain_ids.tolist()}"
            )

        h_chain_id = active_chain_ids.item()
        h_global_indices = torch.where(
            (chain_encoding[batch_index] == h_chain_id)
            & (mask[batch_index] > 0.5)
        )[0]

        h_length = len(entry["seq_chain_H"])
        if int(h_global_indices.numel()) != h_length:
            raise RuntimeError(
                f"{entry['name']}: mapped H-chain length "
                f"{h_global_indices.numel()} != JSONL length {h_length}"
            )

        spans = entry.get("cdr_spans_chain_H")
        if not isinstance(spans, dict):
            raise KeyError(
                f"{entry['name']}: cdr_spans_chain_H is missing"
            )

        for region in ("HCDR1", "HCDR2", "HCDR3"):
            span = spans.get(region)
            if not isinstance(span, dict):
                raise KeyError(
                    f"{entry['name']}: span missing for {region}"
                )

            start = int(span["start_0based"])
            end = int(span["end_0based_exclusive"])
            if not (0 <= start < end <= h_length):
                raise ValueError(
                    f"{entry['name']}: invalid {region} span "
                    f"[{start}, {end}) for H length {h_length}"
                )

            global_indices = h_global_indices[start:end]
            region_masks[region][batch_index, global_indices] = 1.0

        reconstructed = (
            region_masks["HCDR1"][batch_index]
            + region_masks["HCDR2"][batch_index]
            + region_masks["HCDR3"][batch_index]
        )
        if not torch.equal(
            reconstructed > 0.5,
            region_masks["ALL_HCDR"][batch_index] > 0.5,
        ):
            raise RuntimeError(
                f"{entry['name']}: HCDR1-3 masks do not reconstruct "
                "the full design mask"
            )

    return region_masks


def new_accumulator() -> dict:
    return {
        region: {
            "loss_sum": 0.0,
            "correct_sum": 0.0,
            "weight_sum": 0.0,
        }
        for region in REGIONS
    }


def update_accumulator(
    accumulator: dict,
    loss: torch.Tensor,
    correct: torch.Tensor,
    region_masks: dict[str, torch.Tensor],
) -> None:
    for region in REGIONS:
        region_mask = region_masks[region]
        accumulator[region]["loss_sum"] += float(
            torch.sum(loss * region_mask).detach().cpu()
        )
        accumulator[region]["correct_sum"] += float(
            torch.sum(correct * region_mask).detach().cpu()
        )
        accumulator[region]["weight_sum"] += float(
            torch.sum(region_mask).detach().cpu()
        )


def finalize_accumulator(accumulator: dict) -> dict:
    output = {}
    for region in REGIONS:
        weight = accumulator[region]["weight_sum"]
        if weight <= 0:
            raise RuntimeError(f"No evaluated residues for {region}")
        nll = accumulator[region]["loss_sum"] / weight
        output[region] = {
            "nll": nll,
            "perplexity": math.exp(nll),
            "greedy_recovery": (
                accumulator[region]["correct_sum"] / weight
            ),
            "evaluated_residue_orders": weight,
        }
    return output


def bootstrap_component_delta(
    component_rows: list[dict],
    key: str,
    seed: int,
    iterations: int = 10000,
) -> tuple[float, float, float]:
    values = np.asarray(
        [float(row[key]) for row in component_rows],
        dtype=np.float64,
    )
    if values.size == 0:
        raise RuntimeError("No components available for bootstrap")

    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        values.size,
        size=(iterations, values.size),
    )
    means = values[indices].mean(axis=1)
    estimate = float(values.mean())
    lower, upper = np.quantile(means, [0.025, 0.975])
    return estimate, float(lower), float(upper)


def main(args: argparse.Namespace) -> None:
    test_path = Path(args.path_for_test_jsonl).resolve()
    train_path = Path(args.path_for_train_jsonl).resolve()
    valid_path = Path(args.path_for_valid_jsonl).resolve()
    vanilla_path = Path(args.vanilla_checkpoint).resolve()
    vhh_path = Path(args.vhh_checkpoint).resolve()
    out_dir = Path(args.path_for_outputs).resolve()
    reported_output_root = Path(args.reported_output_root).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)

    train_entries = load_jsonl(train_path)
    valid_entries = load_jsonl(valid_path)
    test_entries = load_jsonl(test_path)
    validate_fixed_sets(train_entries, valid_entries, test_entries)

    test_components = {
        entry["core95_component_id"] for entry in test_entries
    }
    if len(test_components) != 111:
        raise RuntimeError(
            f"Expected 111 held-out test components, found "
            f"{len(test_components)}"
        )

    test_designable = sum(
        int(sum(entry["cdr_mask_chain_H"]))
        for entry in test_entries
    )
    if test_designable != 6764:
        raise RuntimeError(
            f"Expected 6764 test HCDR residues, found {test_designable}"
        )

    dataset = StructureDataset(
        test_entries,
        truncate=None,
        max_length=args.max_protein_length,
    )
    loader = VHHStructureLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    if args.cpu:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; pass --cpu only for an intentional "
                "CPU evaluation"
            )
        device = torch.device("cuda:0")

    use_amp = bool(args.mixed_precision and device.type == "cuda")

    set_seed(args.seed)
    vanilla_model, vanilla_checkpoint = load_model(
        vanilla_path,
        device,
        args,
    )
    set_seed(args.seed)
    vhh_model, vhh_checkpoint = load_model(
        vhh_path,
        device,
        args,
    )

    if vhh_checkpoint.get("mode") != "vhh":
        raise RuntimeError("VHH checkpoint metadata mode is not 'vhh'")
    vhh_checkpoint_epoch = int(vhh_checkpoint.get("epoch", -1))
    if vhh_checkpoint_epoch < 1:
        raise RuntimeError("VHH checkpoint metadata epoch is invalid")
    print(
        f"Accepted VHH checkpoint epoch={vhh_checkpoint_epoch}; "
        "validation-best checkpoint is not required to be epoch 5 "
        "for the rebalanced VHH split."
    )

    model_accumulators = {
        "vanilla": new_accumulator(),
        "vhh": new_accumulator(),
    }
    per_entry = {
        entry["name"]: {
            "entry": entry,
            "vanilla": new_accumulator(),
            "vhh": new_accumulator(),
        }
        for entry in test_entries
    }

    alphabet_size = 21
    batch_count = 0

    with torch.no_grad():
        for batch_index, original_batch in enumerate(loader):
            batch_count += 1
            batch = copy.deepcopy(original_batch)

            # Fix chain order once. Both models receive identical tensors.
            set_seed(args.seed + 100000 + batch_index)
            (
                x,
                s,
                mask,
                lengths,
                chain_m,
                residue_idx,
                _mask_self,
                chain_encoding,
            ) = featurize(batch, device)

            region_masks = make_region_masks(
                batch,
                mask,
                chain_m,
                chain_encoding,
            )

            for order_index in range(args.num_decoding_orders):
                order_seed = (
                    args.seed
                    + 1000000
                    + batch_index * 1000
                    + order_index
                )

                outputs = {}
                for model_name, model in (
                    ("vanilla", vanilla_model),
                    ("vhh", vhh_model),
                ):
                    # Reset before each model so their decoding orders match.
                    set_seed(order_seed)
                    if use_amp:
                        with torch.amp.autocast(
                            "cuda",
                            enabled=True,
                        ):
                            outputs[model_name] = model(
                                x,
                                s,
                                mask,
                                chain_m,
                                residue_idx,
                                chain_encoding,
                            )
                    else:
                        outputs[model_name] = model(
                            x,
                            s,
                            mask,
                            chain_m,
                            residue_idx,
                            chain_encoding,
                        )

                for model_name, log_probs in outputs.items():
                    if log_probs.shape[-1] != alphabet_size:
                        raise RuntimeError(
                            f"Unexpected alphabet size: "
                            f"{log_probs.shape[-1]}"
                        )

                    loss = -torch.gather(
                        log_probs,
                        dim=-1,
                        index=s.unsqueeze(-1),
                    ).squeeze(-1)
                    correct = (
                        torch.argmax(log_probs, dim=-1) == s
                    ).float()

                    update_accumulator(
                        model_accumulators[model_name],
                        loss,
                        correct,
                        region_masks,
                    )

                    for entry_index, entry in enumerate(batch):
                        entry_masks = {
                            region: region_masks[region][
                                entry_index:entry_index + 1
                            ]
                            for region in REGIONS
                        }
                        update_accumulator(
                            per_entry[entry["name"]][model_name],
                            loss[entry_index:entry_index + 1],
                            correct[entry_index:entry_index + 1],
                            entry_masks,
                        )

            print(
                f"Evaluation progress: batch {batch_index + 1}/"
                f"{len(loader)}; entries={len(batch)}",
                flush=True,
            )

    model_metrics = {
        model_name: finalize_accumulator(accumulator)
        for model_name, accumulator in model_accumulators.items()
    }

    metric_fieldnames = [
        "model",
        "region",
        "entries",
        "core95_components",
        "unique_designable_residues",
        "matched_decoding_orders",
        "evaluated_residue_orders",
        "nll",
        "perplexity",
        "greedy_recovery",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_epoch",
        "checkpoint_step",
        "device",
        "mixed_precision",
    ]

    model_rows = {"vanilla": [], "vhh": []}
    checkpoint_info = {
        "vanilla": (vanilla_path, vanilla_checkpoint),
        "vhh": (vhh_path, vhh_checkpoint),
    }

    unique_region_residues = {
        region: (
            model_metrics["vanilla"][region][
                "evaluated_residue_orders"
            ]
            / args.num_decoding_orders
        )
        for region in REGIONS
    }

    for model_name in ("vanilla", "vhh"):
        checkpoint_path, checkpoint = checkpoint_info[model_name]
        for region in REGIONS:
            metrics = model_metrics[model_name][region]
            model_rows[model_name].append(
                {
                    "model": model_name,
                    "region": region,
                    "entries": len(test_entries),
                    "core95_components": len(test_components),
                    "unique_designable_residues": int(
                        unique_region_residues[region]
                    ),
                    "matched_decoding_orders": (
                        args.num_decoding_orders
                    ),
                    "evaluated_residue_orders": int(
                        metrics["evaluated_residue_orders"]
                    ),
                    "nll": f"{metrics['nll']:.8f}",
                    "perplexity": f"{metrics['perplexity']:.8f}",
                    "greedy_recovery": (
                        f"{metrics['greedy_recovery']:.8f}"
                    ),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": sha256_file(
                        checkpoint_path
                    ),
                    "checkpoint_epoch": checkpoint.get("epoch", ""),
                    "checkpoint_step": checkpoint.get("step", ""),
                    "device": str(device),
                    "mixed_precision": str(use_amp),
                }
            )

    vanilla_metrics_path = out_dir / "1-vanilla-test-metrics.tsv"
    vhh_metrics_path = out_dir / "2-vhh-test-metrics.tsv"
    write_tsv(
        vanilla_metrics_path,
        model_rows["vanilla"],
        metric_fieldnames,
    )
    write_tsv(
        vhh_metrics_path,
        model_rows["vhh"],
        metric_fieldnames,
    )

    entry_rows = []
    for entry in sorted(test_entries, key=lambda item: item["name"]):
        name = entry["name"]
        vanilla_entry = finalize_accumulator(
            per_entry[name]["vanilla"]
        )
        vhh_entry = finalize_accumulator(
            per_entry[name]["vhh"]
        )

        for region in REGIONS:
            vanilla_region = vanilla_entry[region]
            vhh_region = vhh_entry[region]
            delta_nll = vhh_region["nll"] - vanilla_region["nll"]
            delta_recovery = (
                vhh_region["greedy_recovery"]
                - vanilla_region["greedy_recovery"]
            )

            if delta_nll < -1e-12:
                nll_result = "VHH_WIN"
            elif delta_nll > 1e-12:
                nll_result = "VANILLA_WIN"
            else:
                nll_result = "TIE"

            if delta_recovery > 1e-12:
                recovery_result = "VHH_WIN"
            elif delta_recovery < -1e-12:
                recovery_result = "VANILLA_WIN"
            else:
                recovery_result = "TIE"

            entry_rows.append(
                {
                    "name": name,
                    "PDB_ID": entry.get("PDB_ID", ""),
                    "core95_component_id": entry[
                        "core95_component_id"
                    ],
                    "region": region,
                    "unique_designable_residues": int(
                        vanilla_region[
                            "evaluated_residue_orders"
                        ]
                        / args.num_decoding_orders
                    ),
                    "vanilla_nll": (
                        f"{vanilla_region['nll']:.8f}"
                    ),
                    "vhh_nll": f"{vhh_region['nll']:.8f}",
                    "delta_nll_vhh_minus_vanilla": (
                        f"{delta_nll:.8f}"
                    ),
                    "nll_result": nll_result,
                    "vanilla_greedy_recovery": (
                        f"{vanilla_region['greedy_recovery']:.8f}"
                    ),
                    "vhh_greedy_recovery": (
                        f"{vhh_region['greedy_recovery']:.8f}"
                    ),
                    "delta_recovery_vhh_minus_vanilla": (
                        f"{delta_recovery:.8f}"
                    ),
                    "recovery_result": recovery_result,
                }
            )

    entry_results_path = out_dir / "3-paired-entry-results.tsv"
    write_tsv(
        entry_results_path,
        entry_rows,
        [
            "name",
            "PDB_ID",
            "core95_component_id",
            "region",
            "unique_designable_residues",
            "vanilla_nll",
            "vhh_nll",
            "delta_nll_vhh_minus_vanilla",
            "nll_result",
            "vanilla_greedy_recovery",
            "vhh_greedy_recovery",
            "delta_recovery_vhh_minus_vanilla",
            "recovery_result",
        ],
    )

    component_groups = defaultdict(list)
    for row in entry_rows:
        if row["region"] == "ALL_HCDR":
            component_groups[row["core95_component_id"]].append(row)

    component_rows = []
    for component_id in sorted(component_groups):
        rows = component_groups[component_id]
        vanilla_nll = float(
            np.mean([float(row["vanilla_nll"]) for row in rows])
        )
        vhh_nll = float(
            np.mean([float(row["vhh_nll"]) for row in rows])
        )
        vanilla_recovery = float(
            np.mean(
                [
                    float(row["vanilla_greedy_recovery"])
                    for row in rows
                ]
            )
        )
        vhh_recovery = float(
            np.mean(
                [
                    float(row["vhh_greedy_recovery"])
                    for row in rows
                ]
            )
        )

        delta_nll = vhh_nll - vanilla_nll
        delta_recovery = vhh_recovery - vanilla_recovery

        component_rows.append(
            {
                "core95_component_id": component_id,
                "entries": len(rows),
                "vanilla_mean_entry_nll": f"{vanilla_nll:.8f}",
                "vhh_mean_entry_nll": f"{vhh_nll:.8f}",
                "delta_nll_vhh_minus_vanilla": (
                    f"{delta_nll:.8f}"
                ),
                "nll_result": (
                    "VHH_WIN"
                    if delta_nll < -1e-12
                    else (
                        "VANILLA_WIN"
                        if delta_nll > 1e-12
                        else "TIE"
                    )
                ),
                "vanilla_mean_entry_greedy_recovery": (
                    f"{vanilla_recovery:.8f}"
                ),
                "vhh_mean_entry_greedy_recovery": (
                    f"{vhh_recovery:.8f}"
                ),
                "delta_recovery_vhh_minus_vanilla": (
                    f"{delta_recovery:.8f}"
                ),
                "recovery_result": (
                    "VHH_WIN"
                    if delta_recovery > 1e-12
                    else (
                        "VANILLA_WIN"
                        if delta_recovery < -1e-12
                        else "TIE"
                    )
                ),
            }
        )

    component_results_path = (
        out_dir / "4-paired-core95-component-results.tsv"
    )
    write_tsv(
        component_results_path,
        component_rows,
        [
            "core95_component_id",
            "entries",
            "vanilla_mean_entry_nll",
            "vhh_mean_entry_nll",
            "delta_nll_vhh_minus_vanilla",
            "nll_result",
            "vanilla_mean_entry_greedy_recovery",
            "vhh_mean_entry_greedy_recovery",
            "delta_recovery_vhh_minus_vanilla",
            "recovery_result",
        ],
    )

    overall_entry_rows = [
        row for row in entry_rows if row["region"] == "ALL_HCDR"
    ]

    def count_results(rows: list[dict], key: str) -> dict[str, int]:
        return {
            label: sum(row[key] == label for row in rows)
            for label in ("VHH_WIN", "VANILLA_WIN", "TIE")
        }

    entry_nll_counts = count_results(overall_entry_rows, "nll_result")
    entry_recovery_counts = count_results(
        overall_entry_rows,
        "recovery_result",
    )
    component_nll_counts = count_results(
        component_rows,
        "nll_result",
    )
    component_recovery_counts = count_results(
        component_rows,
        "recovery_result",
    )

    (
        component_delta_nll_mean,
        component_delta_nll_low,
        component_delta_nll_high,
    ) = bootstrap_component_delta(
        component_rows,
        "delta_nll_vhh_minus_vanilla",
        args.seed + 77,
    )
    (
        component_delta_recovery_mean,
        component_delta_recovery_low,
        component_delta_recovery_high,
    ) = bootstrap_component_delta(
        component_rows,
        "delta_recovery_vhh_minus_vanilla",
        args.seed + 88,
    )

    vanilla_all = model_metrics["vanilla"]["ALL_HCDR"]
    vhh_all = model_metrics["vhh"]["ALL_HCDR"]

    summary_lines = [
        "Final held-out ProteinMPNN-VHH test evaluation",
        "================================================",
        "terminology=evaluation is the metric-computation process",
        "dataset_role=sealed held-out test set",
        "model_selection_on_test=NO",
        "",
        "Data and protocol:",
        f"test_entries={len(test_entries)}",
        f"test_core95_components={len(test_components)}",
        f"test_HCDR_residues={test_designable}",
        f"matched_decoding_orders={args.num_decoding_orders}",
        f"evaluation_batches={batch_count}",
        f"device={device}",
        f"mixed_precision={use_amp}",
        "test_used_for_weight_updates=NO",
        "test_used_for_checkpoint_selection=NO",
        "",
        "Overall residue-weighted metrics:",
        f"vanilla_nll={vanilla_all['nll']:.8f}",
        f"vhh_nll={vhh_all['nll']:.8f}",
        (
            "delta_nll_vhh_minus_vanilla="
            f"{vhh_all['nll'] - vanilla_all['nll']:.8f}"
        ),
        f"vanilla_perplexity={vanilla_all['perplexity']:.8f}",
        f"vhh_perplexity={vhh_all['perplexity']:.8f}",
        (
            "vanilla_greedy_recovery="
            f"{vanilla_all['greedy_recovery']:.8f}"
        ),
        (
            "vhh_greedy_recovery="
            f"{vhh_all['greedy_recovery']:.8f}"
        ),
        (
            "delta_recovery_vhh_minus_vanilla="
            f"{vhh_all['greedy_recovery'] - vanilla_all['greedy_recovery']:.8f}"
        ),
        "",
        "Paired entry-level results (219 structural entries):",
        f"nll_VHH_wins={entry_nll_counts['VHH_WIN']}",
        f"nll_Vanilla_wins={entry_nll_counts['VANILLA_WIN']}",
        f"nll_ties={entry_nll_counts['TIE']}",
        (
            "recovery_VHH_wins="
            f"{entry_recovery_counts['VHH_WIN']}"
        ),
        (
            "recovery_Vanilla_wins="
            f"{entry_recovery_counts['VANILLA_WIN']}"
        ),
        f"recovery_ties={entry_recovery_counts['TIE']}",
        "",
        "Paired core95-component results (111 independent split units):",
        f"component_nll_VHH_wins={component_nll_counts['VHH_WIN']}",
        (
            "component_nll_Vanilla_wins="
            f"{component_nll_counts['VANILLA_WIN']}"
        ),
        f"component_nll_ties={component_nll_counts['TIE']}",
        (
            "component_recovery_VHH_wins="
            f"{component_recovery_counts['VHH_WIN']}"
        ),
        (
            "component_recovery_Vanilla_wins="
            f"{component_recovery_counts['VANILLA_WIN']}"
        ),
        (
            "component_recovery_ties="
            f"{component_recovery_counts['TIE']}"
        ),
        (
            "component_mean_delta_nll="
            f"{component_delta_nll_mean:.8f}"
        ),
        (
            "component_mean_delta_nll_bootstrap95CI="
            f"[{component_delta_nll_low:.8f},"
            f"{component_delta_nll_high:.8f}]"
        ),
        (
            "component_mean_delta_recovery="
            f"{component_delta_recovery_mean:.8f}"
        ),
        (
            "component_mean_delta_recovery_bootstrap95CI="
            f"[{component_delta_recovery_low:.8f},"
            f"{component_delta_recovery_high:.8f}]"
        ),
        "",
        "Region metrics:",
    ]

    for region in ("HCDR1", "HCDR2", "HCDR3"):
        vanilla_region = model_metrics["vanilla"][region]
        vhh_region = model_metrics["vhh"][region]
        summary_lines.extend(
            [
                (
                    f"{region}_vanilla_nll="
                    f"{vanilla_region['nll']:.8f}"
                ),
                f"{region}_vhh_nll={vhh_region['nll']:.8f}",
                (
                    f"{region}_delta_nll_vhh_minus_vanilla="
                    f"{vhh_region['nll'] - vanilla_region['nll']:.8f}"
                ),
                (
                    f"{region}_vanilla_greedy_recovery="
                    f"{vanilla_region['greedy_recovery']:.8f}"
                ),
                (
                    f"{region}_vhh_greedy_recovery="
                    f"{vhh_region['greedy_recovery']:.8f}"
                ),
                (
                    f"{region}_delta_recovery_vhh_minus_vanilla="
                    f"{vhh_region['greedy_recovery'] - vanilla_region['greedy_recovery']:.8f}"
                ),
            ]
        )

    summary_lines.extend(
        [
            "",
            f"vanilla_checkpoint={vanilla_path}",
            f"vanilla_checkpoint_sha256={sha256_file(vanilla_path)}",
            f"vhh_checkpoint={vhh_path}",
            f"vhh_checkpoint_sha256={sha256_file(vhh_path)}",
            f"vhh_checkpoint_epoch={vhh_checkpoint.get('epoch', '')}",
            f"vhh_checkpoint_step={vhh_checkpoint.get('step', '')}",
            f"test_jsonl={test_path}",
            f"test_jsonl_sha256={sha256_file(test_path)}",
            f"reported_output_root={reported_output_root}",
            "model_weights_modified=NO",
            "test_jsonl_modified=NO",
            "overall_status=PASS",
        ]
    )

    summary_path = out_dir / "5-test-comparison-summary.txt"
    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--path_for_train_jsonl", required=True)
    parser.add_argument("--path_for_valid_jsonl", required=True)
    parser.add_argument("--path_for_test_jsonl", required=True)
    parser.add_argument("--vanilla_checkpoint", required=True)
    parser.add_argument("--vhh_checkpoint", required=True)
    parser.add_argument("--path_for_outputs", required=True)
    parser.add_argument("--reported_output_root", required=True)

    parser.add_argument("--batch_size", type=int, default=2000)
    parser.add_argument("--max_protein_length", type=int, default=2000)
    parser.add_argument("--num_decoding_orders", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260727)

    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_encoder_layers", type=int, default=3)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--num_neighbors", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument(
        "--mixed_precision",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cpu", action="store_true")

    main(parser.parse_args())
