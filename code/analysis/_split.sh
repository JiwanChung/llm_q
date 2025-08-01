#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 <file_or_dir> [max_chunk_size]"
  echo "  max_chunk_size defaults to 100m (GNU split size syntax, e.g., 50m, 1g)"
  exit 1
}

[[ $# -lt 1 || $# -gt 2 ]] && usage

INPUT_PATH="$(realpath -s "$1")"
CHUNK_SIZE="${2:-100m}"

if [[ ! -e "$INPUT_PATH" ]]; then
  echo "Error: '$INPUT_PATH' not found." >&2
  exit 2
fi

cd "$(dirname "$INPUT_PATH")"
NAME="$(basename "$INPUT_PATH")"
IS_DIR=0
TARGET="$NAME"

# If directory, tar it first (uncompressed)
if [[ -d "$NAME" ]]; then
  IS_DIR=1
  TARGET="${NAME}.tar"
  echo "Archiving directory to '$TARGET'..."
  tar -cpf "$TARGET" "$NAME"
fi

# Make output dir
OUTDIR="parts"
mkdir -p "$OUTDIR"

# Compute checksum
sha256sum "$TARGET" > "${OUTDIR}/${TARGET}.sha256"

# Manifest
MANIFEST="${OUTDIR}/${TARGET}.manifest"
cat > "$MANIFEST" <<EOF
# split_any.sh manifest
ORIGINAL_INPUT_NAME=$NAME
IS_DIR=$IS_DIR
ARCHIVE_NAME=$TARGET
CHUNK_SIZE=$CHUNK_SIZE
CREATED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

# Split into parts in OUTDIR
PREFIX="${OUTDIR}/${TARGET}.part."
echo "Splitting '$TARGET' into chunks of size '$CHUNK_SIZE'..."
split -b "$CHUNK_SIZE" -d -a 4 "$TARGET" "$PREFIX"

PART_COUNT=$(ls "${PREFIX}"[0-9][0-9][0-9][0-9] 2>/dev/null | wc -l | tr -d ' ')
echo "PART_COUNT=$PART_COUNT" >> "$MANIFEST"

cat <<INFO

Done.
Artifacts stored in $(pwd)/$OUTDIR:
  - ${TARGET}.sha256
  - ${TARGET}.manifest
  - ${TARGET}.part.0000 ... .part.$(printf "%04d" $((PART_COUNT-1)))

Keep the entire '$OUTDIR' folder together to re-merge later.
INFO
