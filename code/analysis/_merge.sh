#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 <part_file_or_dir> [--output <path>] [--remove-tar]"
  exit 1
}

OUTPUT_PATH=""
REMOVE_TAR=1
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) OUTPUT_PATH="$2"; shift 2;;
    --remove-tar) REMOVE_TAR=1; shift;;
    -h|--help) usage;;
    *) ARGS+=("$1"); shift;;
  esac
done

[[ ${#ARGS[@]} -ne 1 ]] && usage
INPUT="${ARGS[0]}"

# If INPUT is directory (likely "parts")
if [[ -d "$INPUT" ]]; then
  cd "$INPUT"
  CAND=$(ls *.part.[0-9][0-9][0-9][0-9] 2>/dev/null | head -n1 || true)
  [[ -z "$CAND" ]] && { echo "No parts found in directory '$INPUT'." >&2; exit 2; }
  PREFIX="${CAND%.[0-9][0-9][0-9][0-9]}."
else
  cd "$(dirname "$(realpath -s "$INPUT")")"
  FILE="$(basename "$INPUT")"
  if [[ "$FILE" =~ \.[0-9]{4}$ ]]; then
    PREFIX="${FILE%.[0-9][0-9][0-9][0-9]}."
  else
    echo "Error: Invalid part filename '$FILE'" >&2
    exit 2
  fi
fi

BASE="${PREFIX%.*}"  # e.g. file.tar
TARGET="$BASE"
PARTS=( $(ls "${PREFIX}"[0-9][0-9][0-9][0-9] | sort) )
[[ ${#PARTS[@]} -eq 0 ]] && { echo "No parts found." >&2; exit 3; }

MANIFEST=$(ls "${PREFIX%part.}manifest" 2>/dev/null || true)
CHECKSUM=$(ls "${PREFIX%part.}sha256" 2>/dev/null || true)

if [[ -z "$MANIFEST" || -z "$CHECKSUM" ]]; then
  echo "Missing manifest or checksum file in $(pwd)." >&2
  echo "Expected files: '${PREFIX%part.}manifest' and '.sha256'" >&2
  exit 4
fi

declare -A M
while IFS='=' read -r k v; do
  [[ "$k" =~ ^#|^$ ]] && continue
  M["$k"]="$v"
done < "$MANIFEST"

ORIG_IS_DIR="${M[IS_DIR]:-0}"

OUTNAME="${TARGET%.part}"
OUT="${OUTPUT_PATH:-$OUTNAME}"
OUT="$(realpath -s "../$OUT")"
echo "Reassembling into '$OUT'..."
rm -f "$OUT"
for p in "${PARTS[@]}"; do cat "$p" >> "$OUT"; done

cp $CHECKSUM ../$CHECKSUM
echo "Verifying checksum..."
cd ../
sha256sum -c "$CHECKSUM" --status || { echo "Checksum FAILED." >&2; exit 5; }
echo "Checksum OK."

if [[ "$ORIG_IS_DIR" == "1" ]]; then
  echo "Extracting tar..."
  tar -xpf "$OUT"
  [[ "$REMOVE_TAR" -eq 1 ]] && rm -f "$OUT"
  echo "Extraction complete."
fi

rm $CHECKSUM
