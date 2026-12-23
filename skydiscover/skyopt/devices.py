"""The machine's devices (NVIDIA, AMD, Trainium, TPU, else CPU core sets) and how to pin a grade."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

PCI = Path("/sys/bus/pci/devices")
CPUS = Path("/sys/devices/system/cpu")
PROC = Path("/proc")
KFD = Path("/sys/class/kfd/kfd/topology/nodes")  # ROCm's view of each GPU, or of each partition
KFD_PROC = Path("/sys/class/kfd/kfd/proc")  # each process's memory per GPU, host-wide
GOOGLE = "0x1ae0"  # Google's PCI vendor id
# The TPU chips, v3 to TPU7x, and the chip grid of one process, as JAX's multiprocess tests set it.
TPU_IDS = {"0x0027", "0x0056", "0x005e", "0x0062", "0x0063", "0x006f", "0x0076"}
TPU_BOUNDS = {1: "1,1,1", 2: "1,2,1", 4: "2,2,1"}


def _run(argv: list[str]) -> str:
    if not shutil.which(argv[0]):
        return ""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _run_json(argv: list[str], default):
    try:
        return json.loads(_run(argv))
    except ValueError:
        return default


def _visible(devs: list[dict], var: str, relative: bool = False, key: str = "id") -> list[dict]:
    """The devices `var` exposes, in its order (unset: all); `relative` ids count within devs."""
    if var not in os.environ:
        return devs
    want = [i.strip() for i in os.environ[var].split(",") if i.strip()]
    if want == ["all"]:
        return devs
    named = {d["uuid"]: d for d in devs if d.get("uuid")}
    named.update({str(n) if relative else d[key]: d for n, d in enumerate(devs)})
    return [named[i] for i in want if i in named]


def bdf(address) -> str | None:
    """A PCI address as sysfs names it (0000:18:00.0), from 00000000:18:00.0 or 18:00.0."""
    parts = address.strip().lower().split(":") if isinstance(address, str) else []
    parts = ["0000", *parts] if len(parts) == 2 else parts
    return f"{parts[0][-4:]}:{parts[1]}:{parts[2]}" if len(parts) == 3 else None


def nvidia() -> list[dict]:
    out = _run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"])
    devs = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) == 4 and parts[0].isdigit():
            i, uuid, bus, name = parts
            devs.append({"id": i, "vendor": "nvidia", "uuid": uuid, "bdf": bdf(bus), "name": name})
    return _visible(devs, "CUDA_VISIBLE_DEVICES")


def kfd_gpus() -> dict[str, dict]:
    """ROCm GPUs by KFD node: bdf, gpu_id, the GPU-<hex> uuid ROCR takes, and rank, ROCR's index."""
    gpus: dict[str, dict] = {}
    for node in sorted(KFD.glob("[0-9]*"), key=lambda p: int(p.name)):
        with contextlib.suppress(OSError, ValueError, KeyError):
            words = (node / "properties").read_text().split()
            props = dict(zip(words[::2], words[1::2]))
            gpu_id = (node / "gpu_id").read_text().strip()
            if gpu_id != "0":  # 0: a CPU node
                loc, uid = int(props["location_id"]), int(props.get("unique_id", 0))
                bus = f"{int(props['domain']):04x}:{loc >> 8:02x}:{loc >> 3 & 31:02x}.{loc & 7}"
                uuid = f"GPU-{uid:016x}" if uid else None  # amd-smi's own uuid is not one
                gpus[node.name] = {
                    "bdf": bus,
                    "gpu_id": gpu_id,
                    "uuid": uuid,
                    "rank": str(len(gpus)),
                }
    return gpus


def amd() -> list[dict]:
    nodes = kfd_gpus()
    by_bdf: dict = {}
    for n in nodes.values():  # a bus address names one node, unless partitions share it
        by_bdf[n["bdf"]] = None if n["bdf"] in by_bdf else n
    listed = _run_json(["amd-smi", "list", "--json"], [])
    found = [
        (str(g["gpu"]), nodes.get(str(g.get("node_id"))), bdf(g.get("bdf")), "AMD GPU")
        for g in (listed if isinstance(listed, list) else [listed])
        if isinstance(g, dict) and "gpu" in g
    ]
    if not found:  # older ROCm: rocm-smi keys its cards card0, card1, ...
        argv = ["rocm-smi", "--showproductname", "--showbus", "--json"]
        cards = _run_json(argv, {})
        for key, info in sorted(cards.items()) if isinstance(cards, dict) else []:
            if key.startswith("card") and key[4:].isdigit() and isinstance(info, dict):
                bus = bdf(info.get("PCI Bus"))
                found.append((key[4:], by_bdf.get(bus), bus, info.get("Card Series") or "AMD GPU"))
    devs = []
    for i, node, bus, name in found:
        node = node or {}
        dev = {"id": i, "vendor": "amd", "uuid": node.get("uuid"), "bdf": bus, "name": name}
        devs.append({**dev, "rank": node.get("rank"), "kfd": node.get("gpu_id")})
    devs.sort(key=lambda d: int(d["rank"] or len(devs)))  # ROCR and HIP count GPUs in node order
    shown = _visible(
        _visible(devs, "ROCR_VISIBLE_DEVICES", key="rank"), "HIP_VISIBLE_DEVICES", True
    )
    return sorted(shown, key=lambda d: int(d["id"]))


def neuron() -> list[dict]:
    chips = _run_json(["neuron-ls", "--json-output"], [])
    devs: list[dict] = []
    first = 0
    for i, chip in enumerate(chips if isinstance(chips, list) else []):
        n = chip.get("nc_count") if isinstance(chip, dict) else None
        if isinstance(n, int) and n > 0:
            cores = list(range(first, first + n))
            dev = {"id": str(chip.get("neuron_device", i)), "vendor": "neuron", "cores": cores}
            devs.append({**dev, "bdf": bdf(chip.get("bdf")), "name": f"Neuron chip ({n} cores)"})
            first += n
    shown = os.environ.get("NEURON_RT_VISIBLE_CORES")
    return [d for d in devs if shown is None or set(d["cores"]) <= core_set(shown)]


def core_set(spec: str) -> set[int]:
    """The ids in a cpulist such as 0-3,8."""
    out: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        if lo.isdigit() and (hi or lo).isdigit():
            out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def tpu() -> list[dict]:
    found = []
    for d in sorted(PCI.glob("*")):
        with contextlib.suppress(OSError):
            ids = ((d / "vendor").read_text().strip(), (d / "device").read_text().strip())
            if ids[0] == GOOGLE and ids[1] in TPU_IDS:
                found.append(d.name)
    devs = [
        {"id": str(i), "vendor": "tpu", "bdf": b, "name": f"TPU chip {b}"}
        for i, b in enumerate(found)
    ]
    return _visible(devs, "TPU_VISIBLE_CHIPS")


def cpu_sets(n: int, within: frozenset[int] = frozenset()) -> list[dict]:
    """This process's CPUs (those `within`, if any) as n equal core sets, SMT siblings together."""
    if not hasattr(os, "sched_setaffinity"):  # nothing pins a grade: one set, one grade at a time
        return [{"id": "0", "vendor": "cpu", "cpus": [], "name": f"{os.cpu_count()} CPUs"}]
    cores: dict[str, list[int]] = {}
    mine = os.sched_getaffinity(0)
    for c in sorted(mine & within or mine):
        try:
            siblings = (CPUS / f"cpu{c}" / "topology" / "thread_siblings_list").read_text()
        except OSError:
            siblings = str(c)
        cores.setdefault(siblings.strip(), []).append(c)
    groups = list(cores.values())
    k = max(1, min(n, len(groups)))
    size = len(groups) // k
    sets = [sorted(c for g in groups[i * size : (i + 1) * size] for c in g) for i in range(k)]
    return [
        {"id": str(i), "vendor": "cpu", "cpus": s, "name": f"CPUs {cpu_list(s)}"}
        for i, s in enumerate(sets)
    ]


def cpu_list(cpus: list[int]) -> str:
    """CPU ids as taskset -c takes them, e.g. 0-3,16-19."""
    spans: list[list[int]] = []
    for c in cpus:
        if spans and c == spans[-1][1] + 1:
            spans[-1][1] = c
        else:
            spans.append([c, c])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def local_cpus(dev: dict) -> frozenset[int]:
    with contextlib.suppress(OSError):
        if dev.get("bdf"):
            return frozenset(core_set((PCI / dev["bdf"] / "local_cpulist").read_text()))
    return frozenset()


def discover(sets: int) -> list[dict]:
    """The accelerators, each with an equal share of its NUMA node's CPUs, else `sets` core sets."""
    accels = nvidia() or amd() or neuron() or tpu()
    if not accels:
        return cpu_sets(sets)
    mine = frozenset(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else frozenset()
    nodes: dict[frozenset[int], list[dict]] = {}
    for d in accels:
        nodes.setdefault(local_cpus(d) & mine, []).append(d)
    if frozenset() in nodes and len(nodes) > 1:  # some nodes' CPUs are not ours: split ours once
        nodes = {frozenset(): accels}
    for local, group in nodes.items():
        shares = cpu_sets(len(group), local)
        if len(shares) < len(group) or not shares[0]["cpus"]:  # too few cores to split: they share
            continue
        for d, s in zip(group, shares):
            d.update(cpus=s["cpus"], name=f"{d['name']}, CPUs {cpu_list(s['cpus'])}")
    return accels


def env_for(devs: list[dict], ids: str) -> dict:
    known = {d["id"]: d for d in devs}
    want = [i.strip() for i in ids.split(",") if i.strip()]
    if not want or any(i not in known for i in want):
        raise SystemExit(
            f"error: unknown device {ids!r}; this run has: {','.join(known) or 'none'}"
        )
    picked = [known[i] for i in want]
    vendor = picked[0]["vendor"]
    if vendor == "nvidia":  # a uuid names one GPU whatever CUDA_DEVICE_ORDER says
        return {"CUDA_VISIBLE_DEVICES": ",".join(d.get("uuid") or d["id"] for d in picked)}
    if vendor == "amd":  # ROCR picks the GPUs, by uuid where ROCm has one; HIP counts within them
        hip = ",".join(str(n) for n in range(len(want)))
        rocr = ",".join(d.get("uuid") or d.get("rank") or d["id"] for d in picked)
        return {"ROCR_VISIBLE_DEVICES": rocr, "HIP_VISIBLE_DEVICES": hip}
    if vendor == "neuron":
        return {"NEURON_RT_VISIBLE_CORES": ",".join(str(c) for d in picked for c in d["cores"])}
    if vendor == "tpu" and len(picked) < len(devs):  # all chips: libtpu's default
        if len(want) not in TPU_BOUNDS:
            raise SystemExit(f"error: pin 1, 2, or 4 TPU chips, or all of them, not {ids!r}")
        return {
            "TPU_VISIBLE_CHIPS": ",".join(want),
            "TPU_CHIPS_PER_PROCESS_BOUNDS": TPU_BOUNDS[len(want)],
            "TPU_PROCESS_BOUNDS": "1,1,1",
            "TPU_PROCESS_PORT": str(free_port()),  # never a fixed port: grades share the host
            "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        }
    return {}


def pin(devs: list[dict], ids: str | None) -> tuple[dict, list[int]]:
    """(env, CPUs) that pin a grade to `ids`: an accelerator's env, a core set's CPUs."""
    if not ids:
        return {}, []
    env, known = env_for(devs, ids), {d["id"]: d for d in devs}  # env_for refuses unknown ids
    picked = [known[i.strip()] for i in ids.split(",") if i.strip()]
    return env, sorted(c for d in picked for c in d.get("cpus", []))


def holders(devs: list[dict], ids: str | None) -> list[str]:
    """`pid (name)` of each process on the devices `ids` pins."""
    want = {i.strip() for i in (ids or "").split(",")}
    picked = [d for d in devs if d["id"] in want]
    vendor = picked[0]["vendor"] if picked else "cpu"
    if vendor == "nvidia":
        query = ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,name", "--format=csv,noheader"]
        rows = [[c.strip() for c in line.split(",", 2)] for line in _run(query).splitlines()]
        uuids = {d.get("uuid") for d in picked}
        return [f"{r[0]} ({r[2]})" for r in rows if len(r) == 3 and r[1] in uuids]
    if vendor == "amd":  # in a container, amd-smi puts every process on every GPU
        gpu_ids = {d["kfd"] for d in picked if d.get("kfd")}
        pids = {p.name for p in KFD_PROC.glob("[0-9]*") for g in gpu_ids if _vram(p / f"vram_{g}")}
        return [f"{pid} ({comm(pid)})" for pid in sorted(pids, key=int)]
    files = {f for d in picked for f in device_files(d)}
    return opened(files) if files else []


def device_files(dev: dict) -> set[str]:
    if dev["vendor"] == "neuron":
        return {f"/dev/neuron{dev['id']}"}
    if dev["vendor"] != "tpu":
        return set()
    files = {f"/dev/accel{dev['id']}"}  # TPU v2 to v4; later chips open their VFIO group
    with contextlib.suppress(OSError):
        if dev.get("bdf"):
            group = os.readlink(PCI / dev["bdf"] / "iommu_group")
            files.add(f"/dev/vfio/{os.path.basename(group)}")
    return files


def _vram(path: Path) -> int:
    with contextlib.suppress(OSError, ValueError):
        return int(path.read_text())
    return 0


def comm(pid: str) -> str:
    """A process's name; another pid namespace's (a container's host pid) has none here."""
    with contextlib.suppress(OSError):
        return (PROC / pid / "comm").read_text().strip()
    return "host pid"


def opened(files: set[str]) -> list[str]:
    out = []
    for fd in sorted(PROC.glob("[0-9]*/fd")):
        with contextlib.suppress(OSError):
            if any(os.readlink(f) in files for f in fd.iterdir()):
                out.append(f"{fd.parent.name} ({comm(fd.parent.name)})")
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def describe(devs: list[dict]) -> str:
    return ", ".join(f"{d['id']} ({d['vendor']}, {d['name']})" for d in devs)
