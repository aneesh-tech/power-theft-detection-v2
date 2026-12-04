#!/usr/bin/env bash
# Download the SGCC dataset (State Grid Corporation of China, 42,372 customers)
# from the public mirror and rebuild data/raw/sgcc_data.csv.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
git clone --depth 1 https://github.com/henryRDlab/ElectricityTheftDetection "$TMP/src"
cat "$TMP/src/data.z01" "$TMP/src/data.z02" "$TMP/src/data.zip" > "$TMP/joined.bin"
mkdir -p "$ROOT/data/raw"
python "$ROOT/scripts/00_extract_sgcc.py" "$TMP/joined.bin" "$ROOT/data/raw/sgcc_data.csv"
rm -rf "$TMP"
