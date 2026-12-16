#!/usr/bin/env python3
"""
training_vhh_jsonl_fixedsplit.py

Purpose:
  Train ProteinMPNN for VHH HCDR1-HCDR3 design from a pre-parsed JSONL file that contains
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
from model_utils_vhh import (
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


def validate_vhh_entries(entries, dataset_label: str):
    # Reject JSONL records that are not strict VHH CDR-only inputs.
    seen_names = set()
    total_designable = 0

    for index, entry in enumerate(entries, 1):
        name = str(entry.get("name", f"entry_{index}"))

        if name in seen_names:
            raise ValueError(
                f"{dataset_label}: duplicate entry name {name!r}"
            )
        seen_names.add(name)

        if entry.get("mode") != "vhh":
            raise ValueError(
                f"{dataset_label}/{name}: mode must be 'vhh'"
            )

        if entry.get("masked_list") != ["H"]:
            raise ValueError(
                f"{dataset_label}/{name}: "
                "masked_list must be exactly ['H']"
            )

        visible = entry.get("visible_list")
        if not isinstance(visible, list) or not visible:
            raise ValueError(
                f"{dataset_label}/{name}: "
                "visible_list must contain antigen chains"
            )

        if "H" in visible or "L" in visible:
            raise ValueError(
                f"{dataset_label}/{name}: "
                "visible_list cannot contain H or L"
            )

        if any(
            key in entry
            for key in (
                "seq_chain_L",
                "coords_chain_L",
                "cdr_mask_chain_L",
            )
        ):
            raise ValueError(
                f"{dataset_label}/{name}: "
                "light-chain fields are forbidden"
            )

        h_sequence = entry.get("seq_chain_H")
        h_coords = entry.get("coords_chain_H")
        h_mask = entry.get("cdr_mask_chain_H")

        if not isinstance(h_sequence, str) or not h_sequence:
            raise ValueError(
                f"{dataset_label}/{name}: missing seq_chain_H"
            )

        if not isinstance(h_coords, dict):
            raise ValueError(
                f"{dataset_label}/{name}: missing coords_chain_H"
            )

        if (
            not isinstance(h_mask, list)
            or len(h_mask) != len(h_sequence)
        ):
            raise ValueError(
                f"{dataset_label}/{name}: "
                "cdr_mask_chain_H length mismatch"
            )

        if any(value not in (0, 1) for value in h_mask):
            raise ValueError(
                f"{dataset_label}/{name}: "
                "cdr_mask_chain_H must be binary"
            )

        designable = int(sum(h_mask))
        if designable <= 0:
            raise ValueError(
                f"{dataset_label}/{name}: "
                "no designable HCDR residues"
            )
        total_designable += designable

        mask_keys = sorted(
            key
            for key in entry
            if key.startswith("cdr_mask_chain_")
        )

        if mask_keys != ["cdr_mask_chain_H"]:
            raise ValueError(
                f"{dataset_label}/{name}: "
                f"unexpected CDR mask keys {mask_keys}"
            )

        regions = entry.get("design_regions")
        if regions != ["HCDR1", "HCDR2", "HCDR3"]:
            raise ValueError(
                f"{dataset_label}/{name}: "
                "design_regions must be "
                "['HCDR1', 'HCDR2', 'HCDR3']"
            )

        for chain in visible:
            if not isinstance(
                entry.get(f"seq_chain_{chain}"),
                str,
            ):
                raise ValueError(
                    f"{dataset_label}/{name}: "
                    f"missing seq_chain_{chain}"
                )

            if not isinstance(
                entry.get(f"coords_chain_{chain}"),
                dict,
            ):
                raise ValueError(
                    f"{dataset_label}/{name}: "
                    f"missing coords_chain_{chain}"
                )

    return {
        "entries": len(entries),
        "total_designable_residues": total_designable,
    }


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


class VHHStructureLoader:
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
    jsonl_path = Path(args.path_for_vhh_jsonl).resolve() if args.path_for_vhh_jsonl else None
    train_jsonl_path = Path(args.path_for_train_jsonl).resolve() if args.path_for_train_jsonl else None
    valid_jsonl_path = Path(args.path_for_valid_jsonl).resolve() if args.path_for_valid_jsonl else None

    out_dir = Path(time.strftime(args.path_for_outputs, time.localtime())).resolve()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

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
                "Provide either --path_for_vhh_jsonl, or both "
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

    train_vhh_validation = validate_vhh_entries(train_entries, "train")
    valid_vhh_validation = validate_vhh_entries(valid_entries, "valid")

    train_designable, train_designable_by_entry = summarize_designable(train_entries)
    valid_designable, valid_designable_by_entry = summarize_designable(valid_entries)

    if train_designable != train_vhh_validation["total_designable_residues"]:
        raise RuntimeError("Train designable-residue validation mismatch")
    if valid_designable != valid_vhh_validation["total_designable_residues"]:
        raise RuntimeError("Validation designable-residue validation mismatch")

    with logfile.open("w") as f:
        f.write("VHH-specific ProteinMPNN JSONL training\n")
        f.write(f"Data mode\t{data_mode}\n")
        f.write(f"JSONL\t{jsonl_path if jsonl_path is not None else ''}\n")
        f.write(f"Train JSONL\t{train_jsonl_path if train_jsonl_path is not None else ''}\n")
        f.write(f"Valid JSONL\t{valid_jsonl_path if valid_jsonl_path is not None else ''}\n")
        f.write(f"Train entries\t{len(train_entries)}\n")
        f.write(f"Valid entries\t{len(valid_entries)}\n")
        f.write(f"Train designable residues\t{train_designable}\n")
        f.write(f"Valid designable residues\t{valid_designable}\n")
        f.write(f"Training seed\t{args.seed}\n")
        f.write(f"Batch token budget\t{args.batch_size}\n")
        f.write(f"Backbone noise\t{args.backbone_noise}\n")
        f.write(f"Dropout\t{args.dropout}\n")
        f.write(f"Neighbours\t{args.num_neighbors}\n")
        f.write(f"Mixed precision requested\t{args.mixed_precision}\n")
        f.write("Epoch\tTrain\tValidation\n")

    print("=== VHH JSONL training setup ===")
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

    loader_train = VHHStructureLoader(dataset_train, batch_size=args.batch_size)
    loader_valid = VHHStructureLoader(dataset_valid, batch_size=args.batch_size)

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
    initialization_mode = "random"
    initialization_checkpoint = ""
    initialization_checkpoint_sha256 = ""

    if args.previous_checkpoint and args.pretrained_model_path:
        raise ValueError(
            "--previous_checkpoint and --pretrained_model_path are mutually exclusive"
        )

    if args.pretrained_model_path:
        import hashlib

        pretrained_path = Path(args.pretrained_model_path).resolve()
        pretrained_checkpoint = torch.load(
            pretrained_path,
            map_location=device,
        )

        if "model_state_dict" not in pretrained_checkpoint:
            raise KeyError(
                f"Pretrained checkpoint lacks model_state_dict: {pretrained_path}"
            )

        if "num_edges" in pretrained_checkpoint:
            checkpoint_num_edges = int(pretrained_checkpoint["num_edges"])
            if checkpoint_num_edges != int(args.num_neighbors):
                raise ValueError(
                    "Pretrained checkpoint/model neighbour mismatch: "
                    f"checkpoint={checkpoint_num_edges}, "
                    f"trainer={args.num_neighbors}"
                )

        incompatible = model.load_state_dict(
            pretrained_checkpoint["model_state_dict"],
            strict=True,
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected strict-load result: {incompatible}"
            )

        digest = hashlib.sha256()
        with pretrained_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)

        initialization_mode = "official_pretrained"
        initialization_checkpoint = str(pretrained_path)
        initialization_checkpoint_sha256 = digest.hexdigest()

        print("Loaded pretrained model weights:", pretrained_path)
        print("Pretrained strict state-dict load: PASS")
        print("Optimizer state: NEW")

    elif args.previous_checkpoint:
        checkpoint = torch.load(
            args.previous_checkpoint,
            map_location=device,
        )
        total_step = checkpoint["step"]
        start_epoch = checkpoint["epoch"]
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        initialization_mode = "resume_training"
        initialization_checkpoint = str(
            Path(args.previous_checkpoint).resolve()
        )
        initialization_checkpoint_sha256 = checkpoint.get(
            "initialization_checkpoint_sha256",
            "",
        )
        print("Loaded training checkpoint:", args.previous_checkpoint)

    optimizer = get_std_opt(
        model.parameters(),
        args.hidden_dim,
        total_step,
    )

    if args.previous_checkpoint:
        optimizer.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    if args.previous_checkpoint:
        best_validation_perplexity = float(
            checkpoint.get("best_validation_perplexity", float("inf"))
        )
        best_validation_loss = float(
            checkpoint.get("best_validation_loss", float("inf"))
        )
        best_validation_accuracy = float(
            checkpoint.get("best_validation_accuracy", 0.0)
        )
        best_epoch = int(checkpoint.get("best_epoch", 0))
    else:
        best_validation_perplexity = float("inf")
        best_validation_loss = float("inf")
        best_validation_accuracy = 0.0
        best_epoch = 0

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
                with torch.amp.autocast(
                    "cuda",
                    enabled=True,
                ):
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

        is_new_best = validation_perplexity < best_validation_perplexity
        if is_new_best:
            best_validation_perplexity = float(validation_perplexity)
            best_validation_loss = float(validation_loss)
            best_validation_accuracy = float(validation_accuracy)
            best_epoch = epoch + 1

        checkpoint_payload = {
            "epoch": epoch + 1,
            "step": total_step,
            "num_edges": args.num_neighbors,
            "noise_level": args.backbone_noise,
            "hidden_dim": args.hidden_dim,
            "num_encoder_layers": args.num_encoder_layers,
            "num_decoder_layers": args.num_decoder_layers,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "training_seed": args.seed,
            "mixed_precision": use_amp,
            "train_loss": float(train_loss),
            "train_perplexity": float(train_perplexity),
            "train_accuracy": float(train_accuracy),
            "validation_loss": float(validation_loss),
            "validation_perplexity": float(validation_perplexity),
            "validation_accuracy": float(validation_accuracy),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "best_validation_perplexity": best_validation_perplexity,
            "best_validation_accuracy": best_validation_accuracy,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.optimizer.state_dict(),
            "path_for_vhh_jsonl": (
                str(jsonl_path) if jsonl_path is not None else ""
            ),
            "path_for_train_jsonl": (
                str(train_jsonl_path) if train_jsonl_path is not None else ""
            ),
            "path_for_valid_jsonl": (
                str(valid_jsonl_path) if valid_jsonl_path is not None else ""
            ),
            "data_mode": data_mode,
            "mode": "vhh",
            "initialization_mode": initialization_mode,
            "initialization_checkpoint": initialization_checkpoint,
            "initialization_checkpoint_sha256": (
                initialization_checkpoint_sha256
            ),
        }

        checkpoint_last = (
            out_dir / "model_weights" / "epoch_last.pt"
        )
        torch.save(checkpoint_payload, checkpoint_last)

        if is_new_best:
            checkpoint_best = (
                out_dir / "model_weights" / "epoch_best.pt"
            )
            torch.save(checkpoint_payload, checkpoint_best)
            print(
                "New best validation checkpoint:",
                f"epoch={best_epoch}",
                f"valid={best_validation_perplexity:.6f}",
            )

        if (epoch + 1) % args.save_model_every_n_epochs == 0:
            checkpoint_epoch = (
                out_dir
                / "model_weights"
                / f"epoch{epoch + 1}_step{total_step}.pt"
            )
            torch.save(checkpoint_payload, checkpoint_epoch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--path_for_vhh_jsonl", type=str, default="", help="Path to a single VHH JSONL; if used, train/valid are split internally")
    parser.add_argument("--path_for_train_jsonl", type=str, default="", help="Path to fixed VHH train JSONL")
    parser.add_argument("--path_for_valid_jsonl", type=str, default="", help="Path to fixed VHH validation JSONL")
    parser.add_argument("--path_for_outputs", type=str, default="./training_runs/vhh-jsonl-smoke-run1", help="Output folder")
    parser.add_argument(
        "--previous_checkpoint",
        type=str,
        default="",
        help="Resume a VHH training checkpoint including optimizer state",
    )
    parser.add_argument(
        "--pretrained_model_path",
        type=str,
        default="",
        help=(
            "Initialize model weights only from an official ProteinMPNN "
            "checkpoint; optimizer and epoch counters start fresh"
        ),
    )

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
