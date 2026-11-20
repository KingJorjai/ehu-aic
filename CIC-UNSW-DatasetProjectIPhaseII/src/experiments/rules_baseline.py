"""Count the session-5 rule-detector alerts on the cross-group captures."""
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from toolchain import ensure_session5, workdir  # noqa: E402


def main():
    nids = ensure_session5()
    conf = os.path.join(os.path.dirname(nids), "nids.conf")
    outdir = workdir("rules_cross")
    rows = {}
    for group in ("A", "B", "C", "D"):
        for pcap in sorted(glob.glob(str(BASE / "data" / "cross_group" / group / "*.pcap"))):
            name = os.path.basename(pcap)[:-5]
            prefix = os.path.join(outdir, group + "_" + name)
            r = subprocess.run([nids, "--pcap", pcap, "--conf", conf,
                                "--detect", "--output", prefix],
                               capture_output=True, text=True, check=True)
            m = re.search(r"alerts (\d+)", r.stdout + r.stderr)
            rows[f"{group}/{name}"] = int(m.group(1)) if m else 0
    out = {
        "n_captures": len(rows),
        "n_alerts": sum(rows.values()),
        "captures_with_alerts": {k: v for k, v in rows.items() if v},
        "per_capture": rows,
    }
    path = REPORTS / "metrics_p2_rules_cross.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
