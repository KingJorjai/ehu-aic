#!/usr/bin/env bash
# Build the capture package we send to the other groups.
#   bash src/export_crossgroup.sh [OUT_DIR]
# Default output: /tmp/opencode/crossgroup
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(dirname "$HERE")"
DATA="$PROJECT/data"
OUT="${1:-/tmp/opencode/crossgroup}"

CASES=(httpflood_b1_s1 clean_s1)

rm -rf "$OUT"
mkdir -p "$OUT/pcaps" "$OUT/labels" "$OUT/reference"

for c in "${CASES[@]}"; do
  cp "$DATA/$c.pcap"                "$OUT/pcaps/"
  cp "$DATA/$c.pcap.labels.csv"     "$OUT/labels/"
  if [ -f "$DATA/$c.flows_features.csv" ]; then
    cp "$DATA/$c.flows_features.csv" "$OUT/reference/"
  fi
done

{
  echo "pcap,seed,pattern,bots,rate,duration,start,events"
  for c in "${CASES[@]}"; do
    grep -m1 "^$c\.pcap," "$PROJECT/reports/manifest.csv" || true
  done
} > "$OUT/manifest.csv"

cat > "$OUT/README.md" <<'EOF'
# Phase II capture package

Two captures generated with the course tool `gen_traffic` (session 6) and
labelled with the session-5 tool (`--labels`).

## Files

| File | Flows | Content |
|---|---|---|
| `pcaps/httpflood_b1_s1.pcap` | 1,236 | 599 httpflood + 637 benign (48.5 % attack) |
| `pcaps/clean_s1.pcap` | 73 | background only (negative control) |
| `labels/*.pcap.labels.csv` | -- | ground-truth windows: `rule,src,start,end` |
| `reference/*.flows_features.csv` | -- | our per-flow extraction (the `label` column lists the class; `clean_s1` has none because every flow is benign) |
| `manifest.csv` | -- | generator parameters (the captures are deterministic) |

`httpflood_b1_s1.pcap` is the main file: it is balanced, so you can measure
false alarms and missed attacks from a single capture. `clean_s1.pcap` is
there only to check the false-alarm rate on traffic without attacks.

## How to evaluate

The captures are for **evaluation only**: do not train on them, as stated in
the project. The generator parameters are included so both sides can explain
the results afterwards.

1. Extract flows with your own tool, then label them with
   `labels/httpflood_b1_s1.pcap.labels.csv` (windows) or join our
   `reference/httpflood_b1_s1.flows_features.csv` on
   `(src_ip, src_port, dst_ip, dst_port, proto)`.
2. Predict `attack / no attack` with your binary model.
3. Report accuracy, macro-F1, false-alarm rate and miss rate.

The reference CSV is the safest option: our extractor may group packets
differently from yours, and the per-flow labels are the part that matters.

Note on the labels: a single-source httpflood stores the **attacker** as `src`
in the windows file, while a distributed one stores the **victim**. The
session-5 labeller accepts either the attacker or the victim as the window
source and checks the signature of the rule; check yours if you get zero
attacks.

## What we need from you

Your pcap, its `*.labels.csv` and the generation parameters. We will run our
tool on it and report the same four metrics, without training on your data.

## Provenance

    gen_traffic --out httpflood_b1_s1.pcap --seed 1 --background 120 \
                --events 40 --pattern httpflood --start 60 --duration 20 \
                --rate 30 --bots 1

    gen_traffic --out clean_s1.pcap --seed 1 --background 120 --events 40

See `manifest.csv` for the exact rows.
EOF

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS )

ZIP="${OUT%/}.zip"
( cd "$(dirname "$OUT")" && rm -f "$ZIP" && zip -qr "$ZIP" "$(basename "$OUT")" )

echo "package: $OUT"
echo "zip:     $ZIP"
ls -lh "$ZIP" | awk '{print $5, $9}'
