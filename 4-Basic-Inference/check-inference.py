#!/usr/bin/env python3

import json
import sys
from pathlib import Path

import numpy as np

input_dir = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
expected_n = int(sys.argv[3])
expected_chains = int(sys.argv[4])

alphabet = "ACDEFGHIKLMNPQRSTVWYX"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_jsonl(path):
    with path.open() as f:
        return [json.loads(x) for x in f if x.strip()]


# Read the original input.
records = load_jsonl(input_dir / "1-parsed-pdbs.jsonl")
require(len(records) == 1, "Expected one structure")

record = records[0]
name = record["name"]

chain_config = load_jsonl(
    input_dir / "2-chain-id.jsonl"
)
fixed_config = load_jsonl(
    input_dir / "3-fixed-positions.jsonl"
)

require(len(chain_config) == 1, "Invalid chain config")
require(len(fixed_config) == 1, "Invalid fixed config")

designed, visible = chain_config[0][name]
fixed = fixed_config[0][name]

designed = sorted(designed)

require(
    len(designed) == expected_chains,
    "Unexpected number of designed chains"
)
require(len(visible) > 0, "No fixed context chain")

native = {
    chain: record[f"seq_chain_{chain}"].replace("-", "X")
    for chain in designed + visible
}

# Validate fixed-position definitions.
for chain in designed:
    require(chain in fixed, f"Missing fixed positions: {chain}")

    require(
        all(
            isinstance(p, int)
            and 1 <= p <= len(native[chain])
            for p in fixed[chain]
        ),
        f"Invalid fixed-position index: {chain}"
    )

print("Target:", name)
print("Designed chains:", designed)
print("Fixed context chains:", visible)

# Read FASTA output.
fasta = output_dir / "seqs" / f"{name}.fa"

headers = []
sequences = []

for line in fasta.read_text().splitlines():
    line = line.strip()

    if not line:
        continue

    if line.startswith(">"):
        headers.append(line[1:])
        sequences.append("")
    else:
        require(bool(sequences), "Invalid FASTA")
        sequences[-1] += line

require(
    len(sequences) == expected_n + 1,
    f"Expected {expected_n} samples plus native reference"
)

require(
    sequences[0] == "/".join(native[c] for c in designed),
    "Native FASTA reference mismatch"
)

require(
    all("sample=" in h for h in headers[1:]),
    "Missing sample headers"
)

# Read complete sampled sequence arrays.
npz_path = output_dir / "probs" / f"{name}.npz"

with np.load(npz_path, allow_pickle=False) as data:
    sampled = data["S"]
    orders = data["chain_order"].tolist()

require(
    sampled.ndim == 2 and sampled.shape[0] == expected_n,
    f"Unexpected sampled array shape: {sampled.shape}"
)

require(bool(orders), "Missing chain order")

total_mutations = 0
fixed_checks = 0
visible_checks = 0

for sample_id, row in enumerate(sampled, 1):

    chain_order = orders[(sample_id - 1) % len(orders)]

    require(
        sorted(chain_order) == sorted(designed + visible),
        "Sample chain order mismatch"
    )

    require(
        len(row) == sum(len(native[c]) for c in chain_order),
        "Total sequence length mismatch"
    )

    require(
        np.all((row >= 0) & (row < len(alphabet))),
        "Invalid amino acid index"
    )

    sequence = "".join(alphabet[int(x)] for x in row)

    start = 0
    sampled_chains = {}

    for chain in chain_order:

        ref = native[chain]

        generated = sequence[start:start + len(ref)]

        start += len(ref)

        sampled_chains[chain] = generated

        if chain in visible:
            require(
                generated == ref,
                f"Fixed context chain changed: "
                f"sample {sample_id}, chain {chain}"
            )
            visible_checks += len(ref)

        else:
            fixed_positions = set(fixed[chain])

            for pos, (a, b) in enumerate(
                zip(ref, generated), 1
            ):
                if pos in fixed_positions:
                    require(
                        a == b,
                        f"Fixed residue changed: "
                        f"sample {sample_id}, "
                        f"chain {chain}, position {pos}"
                    )
                    fixed_checks += 1

                elif a != b:
                    total_mutations += 1

    expected_fasta = "/".join(
        sampled_chains[c] for c in designed
    )

    require(
        sequences[sample_id] == expected_fasta,
        f"FASTA/NPZ mismatch: sample {sample_id}"
    )

print("Generated samples:", len(sequences) - 1)
print("Unique generated sequences:", len(set(sequences[1:])))
print("Fixed antibody residue checks:", fixed_checks)
print("Fixed context residue checks:", visible_checks)
print("Mutations at permitted positions:", total_mutations)

print("[PASS] Sequence count")
print("[PASS] Sequence lengths")
print("[PASS] Fixed antibody residues preserved")
print("[PASS] Fixed context chains preserved")
print("[PASS] FASTA and sampled arrays consistent")
print("[PASS] INFERENCE QC")

