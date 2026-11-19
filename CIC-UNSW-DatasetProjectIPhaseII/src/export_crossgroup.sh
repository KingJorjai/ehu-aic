#!/usr/bin/env bash
# Build the capture package we send to the other groups.
#   bash src/export_crossgroup.sh [OUT_DIR]
# Default output: /tmp/opencode/crossgroup
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(dirname "$HERE")"
DATA="$PROJECT/data"
OUT="${1:-/tmp/opencode/crossgroup}"

# One capture per attack pattern, the two distributed variants, and a clean
# negative control. Keep the balanced httpflood_b1_s1 as the main file.
CASES=(
  synflood_b1_s1
  synflood_b20_s1
  udpflood_b1_s1
  icmpflood_b5_s1
  dns_b1_s1
  reflection_b1_s1
  beacon_b1_s1
  httpflood_b1_s1
  httpflood_b20_s1
  clean_s1
)

rm -rf "$OUT"
mkdir -p "$OUT/pcaps" "$OUT/labels" "$OUT/reference"

for c in "${CASES[@]}"; do
  for f in "$DATA/$c.pcap" "$DATA/$c.pcap.labels.csv" "$DATA/$c.flows_features.csv"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
  done
  cp "$DATA/$c.pcap"               "$OUT/pcaps/"
  cp "$DATA/$c.pcap.labels.csv"    "$OUT/labels/"
  cp "$DATA/$c.flows_features.csv" "$OUT/reference/"
done

python3 - "$PROJECT" "$OUT" "${CASES[@]}" <<'PY'
import csv
import os
import sys

project, out = sys.argv[1], sys.argv[2]
cases = sys.argv[3:]

manifest = {}
with open(os.path.join(project, "reports", "manifest.csv"), newline="") as f:
    for row in csv.DictReader(f):
        manifest[row["pcap"].removesuffix(".pcap")] = row

rows = []
for case in cases:
    meta = manifest[case]
    flows = attack = benign = 0
    path = os.path.join(project, "data", case + ".flows_features.csv")
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            flows += 1
            label = (row.get("label") or "benign").strip()
            if label and label != "benign":
                attack += 1
            else:
                benign += 1
    pattern = meta["pattern"]
    duration = int(meta["duration"])
    background = duration + 30 if duration > 100 else 120
    if pattern == "clean":
        cmd = ("gen_traffic --out {}.pcap --seed {} --background {} "
               "--events {}".format(case, meta["seed"], background, meta["events"]))
    else:
        cmd = ("gen_traffic --out {}.pcap --seed {} --background {} --events {} "
               "--pattern {} --start {} --duration {} --rate {} --bots {}").format(
                   case, meta["seed"], background, meta["events"], pattern,
                   meta["start"], duration, meta["rate"], meta["bots"])
    rows.append({
        "pcap": case + ".pcap",
        "pattern": pattern,
        "seed": meta["seed"],
        "bots": meta["bots"],
        "rate": meta["rate"],
        "duration": meta["duration"],
        "start": meta["start"],
        "events": meta["events"],
        "flows": flows,
        "attack_flows": attack,
        "benign_flows": benign,
        "attack_share": "{:.1f}".format(100.0 * attack / flows if flows else 0.0),
        "gen_traffic": cmd,
    })

manifest_fields = ["pcap", "pattern", "seed", "bots", "rate", "duration",
                   "start", "events", "flows", "attack_flows", "benign_flows",
                   "attack_share", "gen_traffic"]
with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=manifest_fields)
    writer.writeheader()
    writer.writerows(rows)

balance_fields = ["pcap", "pattern", "flows", "attack_flows", "benign_flows",
                  "attack_share"]
with open(os.path.join(out, "class_balance.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=balance_fields)
    writer.writeheader()
    writer.writerows({k: r[k] for k in balance_fields} for r in rows)

table = "\n".join(
    "| `pcaps/{pcap}` | `{pattern}` | {flows} | {attack_flows} | {benign_flows} | {attack_share} % |".format(**r)
    for r in rows
)
provenance = "\n\n".join(
    "    " + r["gen_traffic"] for r in rows
)
readme = """# Phase II capture package

Ten captures generated with the course tool `gen_traffic` (session 6) and
labelled with the session-5 tool (`--labels`). The set contains one capture per
attack pattern, the two distributed variants (`b20`), and a clean negative
control.

## Files

| File | Pattern | Flows | Attack | Benign | Attack share |
|---|---|---|---|---|---|
{table}

- `pcaps/*.pcap`: the captures.
- `labels/*.pcap.labels.csv`: ground-truth windows (`rule,src,start,end`).
- `reference/*.flows_features.csv`: our per-flow extraction; its `label`
  column gives the attack class (`benign` for background).
- `manifest.csv`: generator parameters, flow counts and the exact
  `gen_traffic` command for each capture.
- `class_balance.csv`: the same counts in a compact form.
- `SHA256SUMS`: integrity check for every file.

`httpflood_b1_s1.pcap` is the balanced main file, so you can measure false
alarms and missed attacks from a single capture. `clean_s1.pcap` is the
negative control. `icmpflood_b5_s1` and `beacon_b1_s1` contain very few attack
flows (5 and 16), so read their per-capture metrics with care and prefer
per-pattern plus pooled macro-F1.

## How to evaluate

The captures are for **evaluation only**: do not train on them, as stated in
the project. The generator parameters are included so both sides can explain
the results afterwards.

1. Extract flows with your own tool, then label them with the matching
   `labels/*.pcap.labels.csv` (windows), or join our
   `reference/*.flows_features.csv` on
   `(src_ip, src_port, dst_ip, dst_port, proto)`.
2. Predict `attack / no attack` with your binary model.
3. Report accuracy, macro-F1, false-alarm rate and miss rate, both per capture
   and pooled. The attack share differs by capture, so pooled accuracy alone is
   not comparable across patterns.

The reference CSV is the safest option if your extractor groups packets
differently: the per-flow labels are the part that matters. The windows file is
the fallback if you prefer to label with your own tool.

Note on the labels: a single-source attack stores the **attacker** as `src` in
the windows file, while a distributed one stores the **victim**. The session-5
labeller accepts either the attacker or the victim as the window source and
checks the signature of the rule; check yours if you get zero attacks.

## What we need from you

Your pcap, its `*.labels.csv` and the generation parameters. We will run our
tool on it and report the same metrics, without training on your data.

## Provenance

{provenance}

See `manifest.csv` for the tabular version.
""".format(table=table, provenance=provenance)
with open(os.path.join(out, "README.md"), "w") as f:
    f.write(readme)
PY

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS )

ZIP="${OUT%/}.zip"
( cd "$(dirname "$OUT")" && rm -f "$ZIP" && zip -qr "$ZIP" "$(basename "$OUT")" )

echo "package: $OUT"
echo "zip:     $ZIP"
ls -lh "$ZIP" | awk '{print $5, $9}'
