"""Locate the lab tools and build them outside the repositories.

The traffic generator and the flow extractor live in `bocata-de-jamon/`, next
to this project. We never rebuild them in place, so both repositories stay
clean: the extractor is compiled in a scratch copy and rebuilt when its sources
are newer than the binary.
"""
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPO = os.path.dirname(BASE)
WORKSPACE = os.path.dirname(REPO)

BOCATA = os.environ.get("BOCATA_DIR", os.path.join(WORKSPACE, "bocata-de-jamon"))
SESSION3 = os.path.join(BOCATA, "session_3")
SESSION5 = os.path.join(BOCATA, "session_5")
GEN = os.path.join(BOCATA, "session_6", "gen_traffic")
TMP = os.environ.get("AIC_TMP", "/tmp/opencode")


def workdir(name):
    """A scratch directory that survives between runs."""
    path = os.path.join(TMP, name)
    os.makedirs(path, exist_ok=True)
    return path


def _sources_mtime(directory):
    stamps = [os.path.getmtime(os.path.join(directory, f))
              for f in os.listdir(directory)
              if f.endswith((".c", ".h")) or f == "Makefile"]
    return max(stamps) if stamps else 0.0


def _ensure(source, name):
    build = workdir(name)
    nids = os.path.join(build, "nids")
    stale = (not os.path.exists(nids)
             or os.path.getmtime(nids) < _sources_mtime(source))
    if stale:
        shutil.rmtree(build, ignore_errors=True)
        shutil.copytree(source, build)
        subprocess.run(["make"], cwd=build, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return nids


def ensure_nids():
    """Return the path of a fresh build of the session-3 flow extractor."""
    return _ensure(SESSION3, "nids_build")


def ensure_session5():
    """Return the path of a fresh build of the session-5 detector/extractor."""
    return _ensure(SESSION5, "session5_build")


def extract(nids, pcap, labels, out):
    """Command line to extract and label flows with the session-5 tool."""
    cmd = [nids, "--pcap", pcap, "--labels", labels, "--output", out]
    conf = os.path.join(os.path.dirname(nids), "nids.conf")
    if os.path.exists(conf):
        cmd[1:1] = ["--strict-labels", "--conf", conf]
    return cmd
