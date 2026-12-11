"""Make psutil.virtual_memory() report the Slurm job's memory limit instead of the whole node.

TIAToolbox decides when to move its whole-slide output canvas from memory to disk using psutil.virtual_memory(),
which describes the whole node. Inside a Slurm job with a smaller memory limit it therefore never moves the canvas,
and the nucleus model (KongNet: about 6 float32 channels per 0.5 um pixel, up to about 85 GB for the largest slides)
exceeds the job's memory. After patch(), total / available / free / percent describe the job: the tightest
cgroup-v2 memory limit above this process (used = memory.current minus reclaimable inactive file cache) or, if no
cgroup limit is visible, SLURM_MEM_PER_NODE with used = resident memory of this process and its children.
Call patch() before running a TIAToolbox engine.
"""

import os
from pathlib import Path

import psutil

_CG = Path("/sys/fs/cgroup")
_real = psutil.virtual_memory


def _cgroup_memory():
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    except OSError:
        return None
    p = _CG / rel.lstrip("/")
    best = None
    while p == _CG or _CG in p.parents:
        try:
            mx = (p / "memory.max").read_text().strip()
            if mx != "max":
                lim = int(mx)
                cur = int((p / "memory.current").read_text())
                stat = dict(line.split() for line in (p / "memory.stat").read_text().splitlines())
                used = max(cur - int(stat.get("inactive_file", 0)), 0)
                if best is None or lim - used < best[0] - best[1]:
                    best = (lim, used)
        except (OSError, ValueError):
            pass
        if p == _CG:
            break
        p = p.parent
    return best


def _slurm_memory():
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    if not mb:
        return None
    me = psutil.Process()
    used = me.memory_info().rss
    for c in me.children(recursive=True):
        try:
            used += c.memory_info().rss
        except psutil.Error:
            pass
    return int(mb) * 2**20, used


def job_memory():
    """(limit_bytes, used_bytes, source) for this job, or None when no limit is found (then psutil is left as is)."""
    m = _cgroup_memory()
    if m:
        return (*m, "cgroup")
    m = _slurm_memory()
    if m:
        return (*m, "SLURM_MEM_PER_NODE")
    return None


def _virtual_memory():
    vm = _real()
    jm = job_memory()
    if jm is None:
        return vm
    lim, used, _ = jm
    avail = max(min(lim - used, vm.available), 0)
    return vm._replace(
        total=lim, available=avail, free=min(avail, vm.free), used=used, percent=round(100 * used / lim, 1)
    )


def patch():
    """Install the job-aware psutil.virtual_memory; returns a short description for the log."""
    psutil.virtual_memory = _virtual_memory
    jm = job_memory()
    return (
        None
        if jm is None
        else {"limit_gb": round(jm[0] / 2**30, 1), "used_gb": round(jm[1] / 2**30, 1), "source": jm[2]}
    )
