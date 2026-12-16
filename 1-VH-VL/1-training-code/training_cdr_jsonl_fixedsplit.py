#!/usr/bin/env python3
"""
training_cdr_jsonl.py

Purpose:
  Train ProteinMPNN from a pre-parsed JSONL file that already contains
  ProteinMPNN-style chain fields plus residue-level CDR masks:

    seq_chain_<chain>
    coords_chain_<chain>
    masked_list
    visible_list
    cdr_mask_chain_<chain>

This script is intentionally separate from training.py so that the original
ProteinMPNN .pt-data training path remains unchanged.

Expected key behavior:
  training/model_utils.py::featurize() uses cdr_mask_chain_<chain> when present,
  so mask_for_loss = mask * chain_M becomes CDR-only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from utils import StructureDataset
from model_utils_cdr import (
    featurize,
    loss_smoothed,
    loss_nll,
    get_std_opt,
    ProteinMPNN,
)


def load_jsonl(path: Path):
    entries = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def split_entries(entries, valid_fraction: float, seed: int):
    rng = random.Random(seed)
    entries = list(entries)
    rng.shuffle(entries)

    if len(entries) < 2:
        return entries, entries

    n_valid = max(1, int(round(len(entries) * valid_fraction)))
    n_valid = min(n_valid, len(entries) - 1)

    valid = entries[:n_valid]
    train = entries[n_valid:]
    return train, valid


def summarize_designable(entries):
    total = 0
    per_entry = []
    for entry in entries:
        n = 0
        for key, value in entry.items():
            if key.startswith("cdr_mask_chain_"):
                n += int(sum(value))
        total += n
        per_entry.append((entry.get("name", "unknown"), n))
    return total, per_entry


class CDRStructureLoader:
    """
    Token-based loader for CDR JSONL training.

    This mirrors the intention of ProteinMPNN's StructureLoader, but explicitly
    appends the final partially filled batch so small datasets do not silently
    drop entries.
    """

    def __init__(self, dataset, batch_size=10000, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.size = len(dataset)
        self.lengths = [len(dataset[i]["seq"]) for i in range(self.size)]

        sorted_ix = sorted(range(self.size), key=lambda i: self.lengths[i])

        clusters = []
        batch = []
        max_len = 0

        for ix in sorted_ix:
            length = self.lengths[ix]
            proposed_max_len = max(max_len, length)

            if batch and proposed_max_len * (len(batch) + 1) > self.batch_size:
                clusters.append(batch)
                batch = [ix]
                max_len = length
            else:
                batch.append(ix)
                max_len = proposed_max_len

        if batch:
            clusters.append(batch)

        self.clusters = clusters

    def __len__(self):
        return len(self.clusters)

    def __iter__(self):
        clusters = list(self.clusters)
        if self.shuffle:
            random.shuffle(clusters)

        for cluster in clusters:
            yield [self.dataset[i] for i in cluster]


def main(args):
    jsonl_path = Path(args.path_for_cdr_jsonl).resolve() if args.path_for_cdr_jsonl else None
    train_jsonl_path = Path(args.path_for_train_jsonl).resolve() if args.path_for_train_jsonl else None
    valid_jsonl_path = Path(args.path_for_valid_jsonl).resolve() if args.path_for_valid_jsonl else None

    out_dir = Path(time.strftime(args.path_for_outputs, time.localtime())).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_weights").mkdir(parents=True, exist_ok=True)

    logfile = out_dir / "log.txt"

    # Two data modes are supported:
    #   1. fixed_train_valid_jsonl: use explicit train/valid JSONL files.
    #   2. single_jsonl_internal_split: split one JSONL internally.
    if train_jsonl_path is not None or valid_jsonl_path is not None:
        if train_jsonl_path is None or valid_jsonl_path is None:
            raise ValueError(
                "For fixed-split training, provide both "
                "--path_for_train_jsonl and --path_for_valid_jsonl."
            )
        train_entries = load_jsonl(train_jsonl_path)
        valid_entries = load_jsonl(valid_jsonl_path)
        data_mode = "fixed_train_valid_jsonl"
    else:
        if jsonl_path is None:
            raise ValueError(
                "Provide either --path_for_cdr_jsonl, or both "
                "--path_for_train_jsonl and --path_for_valid_jsonl."
            )
        all_entries = load_jsonl(jsonl_path)
        if args.use_same_data_for_validation:
            train_entries = all_entries
            valid_entries = all_entries
        else:
            train_entries, valid_entries = split_entries(
                all_entries,
                valid_fraction=args.valid_fraction,
                seed=args.seed,
            )
        data_mode = "single_jsonl_internal_split"

    train_designable, train_designable_by_entry = summarize_designable(train_entries)
    valid_designable, valid_designable_by_entry = summarize_designable(valid_entries)

    with logfile.open("w") as f:
        f.write("CDR-specific ProteinMPNN JSONL training\n")
        f.write(f"Data mode\t{data_mode}\n")
        f.write(f"JSONL\t{jsonl_path if jsonl_path is not None else ''}\n")
        f.write(f"Train JSONL\t{train_jsonl_path if train_jsonl_path is not None else ''}\n")
        f.write(f"Valid JSONL\t{valid_jsonl_path if valid_jsonl_path is not None else ''}\n")
        f.write(f"Train entries\t{len(train_entries)}\n")
        f.write(f"Valid entries\t{len(valid_entries)}\n")
        f.write(f"Train designable residues\t{train_designable}\n")
        f.write(f"Valid designable residues\t{valid_designable}\n")
        f.write("Epoch\tTrain\tValidation\n")

    print("=== CDR JSONL training setup ===")
    print("Data mode:", data_mode)
    print("JSONL:", jsonl_path if jsonl_path is not None else "")
    print("Train JSONL:", train_jsonl_path if train_jsonl_path is not None else "")
    print("Valid JSONL:", valid_jsonl_path if valid_jsonl_path is not None else "")
    print("Output:", out_dir)
    print("Train entries:", len(train_entries))
    print("Valid entries:", len(valid_entries))
    print("Train designable residues:", train_designable)
    print("Valid designable residues:", valid_designable)

    dataset_train = StructureDataset(
        train_entries,
        truncate=None,
        max_length=args.max_protein_length,
    )
    dataset_valid = StructureDataset(
        valid_entries,
        truncate=None,
        max_length=args.max_protein_length,
    )

    loader_train = CDRStructureLoader(dataset_train, batch_size=args.batch_size)
    loader_valid = CDRStructureLoader(dataset_valid, batch_size=args.batch_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.mixed_precision and device.type == "cuda")

    print("Device:", device)
    print("Mixed precision:", use_amp)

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

    total_step = 0
    start_epoch = 0

    if args.previous_checkpoint:
        checkpoint = torch.load(args.previous_checkpoint, map_location=device)
        total_step = checkpoint["step"]
        start_epoch = checkpoint["epoch"]
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded checkpoint:", args.previous_checkpoint)

    optimizer = get_std_opt(model.parameters(), args.hidden_dim, total_step)

    if args.previous_checkpoint:
        optimizer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for e in range(args.num_epochs):
        epoch = start_epoch + e
        t0 = time.time()

        model.train()
        train_sum, train_weights, train_acc = 0.0, 0.0, 0.0

        for _, batch in enumerate(loader_train):
            X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = featurize(batch, device)

            optimizer.zero_grad()
            mask_for_loss = mask * chain_M

            if float(mask_for_loss.sum().item()) <= 0:
                raise RuntimeError("No designable residues found in this training batch.")

            if use_amp:
                with torch.cuda.amp.autocast(enabled=True):
                    log_probs = model(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                    _, loss_av_smoothed = loss_smoothed(S, log_probs, mask_for_loss)

                scaler.scale(loss_av_smoothed).backward()

                if args.gradient_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_norm)

                scaler.step(optimizer)
                scaler.update()
            else:
                log_probs = model(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                _, loss_av_smoothed = loss_smoothed(S, log_probs, mask_for_loss)
                loss_av_smoothed.backward()

                if args.gradient_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_norm)

                optimizer.step()

            loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)

            train_sum += torch.sum(loss * mask_for_loss).detach().cpu().numpy()
            train_acc += torch.sum(true_false * mask_for_loss).detach().cpu().numpy()
            train_weights += torch.sum(mask_for_loss).detach().cpu().numpy()

            total_step += 1

        model.eval()
        validation_sum, validation_weights, validation_acc = 0.0, 0.0, 0.0

        with torch.no_grad():
            for _, batch in enumerate(loader_valid):
                X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = featurize(batch, device)
                mask_for_loss = mask * chain_M

                if float(mask_for_loss.sum().item()) <= 0:
                    raise RuntimeError("No designable residues found in this validation batch.")

                log_probs = model(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)

                validation_sum += torch.sum(loss * mask_for_loss).detach().cpu().numpy()
                validation_acc += torch.sum(true_false * mask_for_loss).detach().cpu().numpy()
                validation_weights += torch.sum(mask_for_loss).detach().cpu().numpy()

        train_loss = train_sum / train_weights
        train_accuracy = train_acc / train_weights
        train_perplexity = np.exp(train_loss)

        validation_loss = validation_sum / validation_weights
        validation_accuracy = validation_acc / validation_weights
        validation_perplexity = np.exp(validation_loss)

        dt = time.time() - t0

        msg = (
            f"epoch: {epoch + 1}, step: {total_step}, time: {dt:.1f}, "
            f"train: {train_perplexity:.3f}, valid: {validation_perplexity:.3f}, "
            f"train_acc: {train_accuracy:.3f}, valid_acc: {validation_accuracy:.3f}, "
            f"train_weight: {train_weights:.1f}, valid_weight: {validation_weights:.1f}"
        )

        print(msg)
        with logfile.open("a") as f:
            f.write(msg + "\n")

        checkpoint_last = out_dir / "model_weights" / "epoch_last.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "step": total_step,
                "num_edges": args.num_neighbors,
                "noise_level": args.backbone_noise,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.optimizer.state_dict(),
                "path_for_cdr_jsonl": str(jsonl_path) if jsonl_path is not None else "",
                "path_for_train_jsonl": str(train_jsonl_path) if train_jsonl_path is not None else "",
                "path_for_valid_jsonl": str(valid_jsonl_path) if valid_jsonl_path is not None else "",
                "data_mode": data_mode,
            },
            checkpoint_last,
        )

        if (epoch + 1) % args.save_model_every_n_epochs == 0:
            checkpoint_epoch = out_dir / "model_weights" / f"epoch{epoch + 1}_step{total_step}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": total_step,
                    "num_edges": args.num_neighbors,
                    "noise_level": args.backbone_noise,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.optimizer.state_dict(),
                    "path_for_cdr_jsonl": str(jsonl_path) if jsonl_path is not None else "",
                    "path_for_train_jsonl": str(train_jsonl_path) if train_jsonl_path is not None else "",
                    "path_for_valid_jsonl": str(valid_jsonl_path) if valid_jsonl_path is not None else "",
                    "data_mode": data_mode,
                },
                checkpoint_epoch,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--path_for_cdr_jsonl", type=str, default="", help="Path to a single parsed_pdbs.cdr.jsonl; if used, train/valid are split internally")
    parser.add_argument("--path_for_train_jsonl", type=str, default="", help="Path to fixed train parsed_pdbs.cdr.jsonl")
    parser.add_argument("--path_for_valid_jsonl", type=str, default="", help="Path to fixed valid parsed_pdbs.cdr.jsonl")
    parser.add_argument("--path_for_outputs", type=str, default="./training_runs/cdr-jsonl-smoke-run1", help="Output folder")
    parser.add_argument("--previous_checkpoint", type=str, default="", help="Optional checkpoint path")

    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--save_model_every_n_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2000, help="Token-based batch size")
    parser.add_argument("--max_protein_length", type=int, default=2000)

    parser.add_argument("--valid_fraction", type=float, default=0.2)
    parser.add_argument("--use_same_data_for_validation", action="store_true")
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_encoder_layers", type=int, default=3)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--num_neighbors", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--backbone_noise", type=float, default=0.2)
    parser.add_argument("--gradient_norm", type=float, default=-1.0)
    parser.add_argument("--mixed_precision", type=bool, default=True)

    main(parser.parse_args())
