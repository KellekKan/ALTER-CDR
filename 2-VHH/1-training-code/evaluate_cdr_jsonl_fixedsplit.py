#!/usr/bin/env python3
"""
evaluate_cdr_jsonl_fixedsplit.py

Purpose:
  Evaluate a trained CDR-specific ProteinMPNN checkpoint on a fixed JSONL set,
  such as full8845/test_parsed_pdbs.cdr.jsonl.

This is for evaluation smoke testing and later held-out test evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from utils import StructureDataset
from model_utils_cdr import (
    featurize,
    loss_nll,
    ProteinMPNN,
)
from training_cdr_jsonl_fixedsplit import (
    CDRStructureLoader,
    load_jsonl,
    summarize_designable,
)


def main(args):
    jsonl_path = Path(args.path_for_jsonl).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    out_dir = Path(args.path_for_outputs).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)

    entries = load_jsonl(jsonl_path)
    total_designable, _ = summarize_designable(entries)

    dataset = StructureDataset(
        entries,
        truncate=None,
        max_length=args.max_protein_length,
    )
    loader = CDRStructureLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.mixed_precision and device.type == "cuda")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = ProteinMPNN(
        node_features=args.hidden_dim,
        edge_features=args.hidden_dim,
        hidden_dim=args.hidden_dim,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        k_neighbors=args.num_neighbors,
        dropout=args.dropout,
        augment_eps=args.backbone_noise,
    )
    model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    eval_sum = 0.0
    eval_weights = 0.0
    eval_acc = 0.0
    n_batches = 0

    with torch.no_grad():
        for _, batch in enumerate(loader):
            X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = featurize(batch, device)
            mask_for_loss = mask * chain_M

            if float(mask_for_loss.sum().item()) <= 0:
                raise RuntimeError("No designable residues found in this evaluation batch.")

            if use_amp:
                with torch.cuda.amp.autocast(enabled=True):
                    log_probs = model(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                    loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)
            else:
                log_probs = model(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)

            eval_sum += float(torch.sum(loss * mask_for_loss).detach().cpu().numpy())
            eval_acc += float(torch.sum(true_false * mask_for_loss).detach().cpu().numpy())
            eval_weights += float(torch.sum(mask_for_loss).detach().cpu().numpy())
            n_batches += 1

    nll = eval_sum / eval_weights
    perplexity = float(np.exp(nll))
    accuracy = eval_acc / eval_weights

    metrics = {
        "jsonl": str(jsonl_path),
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "mixed_precision": str(use_amp),
        "entries": len(entries),
        "designable_residues_from_jsonl": total_designable,
        "designable_residues_evaluated": eval_weights,
        "batches": n_batches,
        "nll": nll,
        "perplexity": perplexity,
        "accuracy": accuracy,
        "checkpoint_epoch": checkpoint.get("epoch", ""),
        "checkpoint_step": checkpoint.get("step", ""),
        "checkpoint_data_mode": checkpoint.get("data_mode", ""),
        "checkpoint_train_jsonl": checkpoint.get("path_for_train_jsonl", ""),
        "checkpoint_valid_jsonl": checkpoint.get("path_for_valid_jsonl", ""),
    }

    metrics_tsv = out_dir / "metrics.tsv"
    with metrics_tsv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()), delimiter="\t")
        writer.writeheader()
        writer.writerow(metrics)

    summary_txt = out_dir / "summary.txt"
    with summary_txt.open("w") as f:
        f.write("CDR JSONL fixed-split evaluation\n")
        for key, value in metrics.items():
            f.write(f"{key}\t{value}\n")

    print("=== CDR JSONL fixed-split evaluation ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print()
    print("Wrote:", metrics_tsv)
    print("Wrote:", summary_txt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--path_for_jsonl", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--path_for_outputs", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=2000)
    parser.add_argument("--max_protein_length", type=int, default=2000)

    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_encoder_layers", type=int, default=3)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--num_neighbors", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--backbone_noise", type=float, default=0.2)

    parser.add_argument("--mixed_precision", type=bool, default=True)
    parser.add_argument("--cpu", action="store_true")

    main(parser.parse_args())
