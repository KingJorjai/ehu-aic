#!/usr/bin/env bash
# Generate the Phase II traffic sweep + flow features.
# Usage:  bash gen_phase2.sh [DATA_DIR]   (default: ../data)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(dirname "$HERE")"
DATA_DIR="${1:-$PROJECT/data}"

# the lab tools live next to this repository; override with BOCATA_DIR
WORKSPACE="$(dirname "$(dirname "$PROJECT")")"
BOCATA="${BOCATA_DIR:-$WORKSPACE/bocata-de-jamon}"
GEN="$BOCATA/session_6/gen_traffic"
TMP="${AIC_TMP:-/tmp/opencode}"
BUILD="$TMP/session5_build"
NIDS="$BUILD/nids"
mkdir -p "$DATA_DIR"

# build the extractor in a scratch copy; rebuild if its sources are newer
if [ ! -x "$NIDS" ] || [ -n "$(find "$BOCATA/session_5" -maxdepth 1 \
      \( -name '*.c' -o -name '*.h' -o -name 'Makefile' \) -newer "$NIDS" | head -1)" ]; then
  rm -rf "$BUILD"
  cp -r "$BOCATA/session_5" "$BUILD"
  (cd "$BUILD" && make >/dev/null 2>&1)
fi

manifest="$DATA_DIR/manifest.csv"
echo "pcap,seed,pattern,bots,rate,duration,start,events" > "$manifest"

run_one() {
  local name="$1" seed="$2" pattern="$3" bots="$4" rate="$5" dur="$6" start="$7" events="$8"
  local pcap="$DATA_DIR/$name.pcap"
  local extra="" bg=120
  [ "$pattern" = "background" ] && pattern=""
  if [ -n "$pattern" ]; then
    extra="--pattern $pattern --start $start --duration $dur --rate $rate --bots $bots"
    [ "$dur" -gt 100 ] && bg=$((dur + 30))
  fi
  "$GEN" --out "$pcap" --seed "$seed" --background "$bg" --events "$events" $extra >/dev/null 2>&1
  # extract flows with labels
  "$NIDS" --pcap "$pcap" --labels "$pcap.labels.csv" --strict-labels \
    --conf "$BUILD/nids.conf" --t-start --output "$DATA_DIR/$name" >/dev/null 2>&1
  echo "$name.pcap,$seed,${pattern:-clean},$bots,$rate,$dur,$start,$events" >> "$manifest"
}

# clean backgrounds
for seed in 1 2 3 4 5; do
  run_one "clean_s${seed}" "$seed" "background" 1 0 0 0 40
done

# attacks: single + distributed for synflood/httpflood; single only otherwise
# icmpflood and beacon are boosted (more seeds / more bots / longer capture)
# because each pcap yields very few flows.
for pat in udpflood dns reflection; do
  for b in 1; do
    for seed in 1 2 3; do
      run_one "${pat}_b${b}_s${seed}" "$seed" "$pat" "$b" 30 20 60 40
    done
  done
done
# synflood + httpflood: single and distributed
for pat in synflood httpflood; do
  for b in 1 20; do
    for seed in 1 2 3; do
      run_one "${pat}_b${b}_s${seed}" "$seed" "$pat" "$b" 30 20 60 40
    done
  done
done
# icmpflood: 5 bots x 5 seeds -> ~25 flows
for seed in 1 2 3 4 5; do
  run_one "icmpflood_b5_s${seed}" "$seed" "icmpflood" 5 50 20 60 40
done
# beacon: long capture, 5 seeds -> ~75 flows
for seed in 1 2 3 4 5; do
  run_one "beacon_b1_s${seed}" "$seed" "beacon" 1 20 300 150 100
done

cp "$manifest" "$PROJECT/reports/manifest.csv"
echo "Done. Manifest: $manifest (copy in reports/)"
echo "Flows files: $(ls "$DATA_DIR"/*.flows_features.csv | wc -l)"