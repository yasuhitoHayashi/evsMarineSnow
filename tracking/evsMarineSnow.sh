#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRACKER="${SCRIPT_DIR}/cpp/build/tracker_cli"
TARGET_DIR="$1"

for csv in "$TARGET_DIR"/*.csv; do
  case "$(basename "$csv")" in
    truth_*|summary_*|*_size.csv) continue ;;
  esac

  base="${csv%.csv}"
  "$TRACKER" "$csv" "$base.ndjson"
done
