"""Move figures that the report and the slides do not use into figs/archive/.

Every experiment script writes its own figures next to the ones the documents
use. Running them leaves the folder full of intermediate plots, so this keeps
`reports/figs` equal to what the two .tex files actually include.
"""
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
FIGS = os.path.join(BASE, "reports", "figs")
ARCHIVE = os.path.join(FIGS, "archive")
TEX = ["report_phase2.tex", "slides_phase2.tex"]


def main():
    used = set()
    for name in TEX:
        path = os.path.join(BASE, "reports", name)
        with open(path) as f:
            used |= set(re.findall(r"figs/([A-Za-z0-9_]+\.png)", f.read()))
    os.makedirs(ARCHIVE, exist_ok=True)
    moved = []
    for f in sorted(os.listdir(FIGS)):
        full = os.path.join(FIGS, f)
        if not f.endswith(".png") or not os.path.isfile(full):
            continue
        if f not in used:
            shutil.move(full, os.path.join(ARCHIVE, f))
            moved.append(f)
    print(f"{len(used)} figures used by the documents; moved {len(moved)} to archive")
    for m in moved:
        print("  ", m)


if __name__ == "__main__":
    main()
