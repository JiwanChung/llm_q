#!/usr/bin/env bash
set -euo pipefail


bash _split.sh outputs/final

rm outputs/final.tar
