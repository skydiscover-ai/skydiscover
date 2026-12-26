"""Grading: states, the cache, the crown, isolation, devices, readings, start.py, whole runs."""

import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from skydiscover.skyopt import fidelity, finalize, grade, lease, start, status
from skydiscover.skyopt.core import devices, ledger, snapshot, task

TASK = Path(__file__).with_name("minimal_task")  # the minimal evaluator references/task.md shows
HOTLOOP = Path(__file__).resolve().parents[2] / "benchmarks" / "hotloop"
MEMO = """
uint64_t k_sumabs(const int32_t *x, size_t n) {
    static const int32_t *seen;
    static uint64_t value;
    if (x != seen) {
        seen = x;
        value = sumabs(x, n);
    }
    return value;
}
"""


def gone(pid):
    """Whether the process is dead (or a zombie) within five seconds."""
    for _ in range(50):
        stat = Path(f"/proc/{pid}/stat")
        if not stat.exists() or stat.read_text().split()[2] == "Z":
            return True
        time.sleep(0.1)
    return False


def test_a_state_is_its_source_tree_and_is_graded_once(tmp_path, run, put, graded):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        (root / "src").mkdir(parents=True)
        (root / "src" / "k.c").write_text("int k;\n")
    for junk in (".git/HEAD", "build/out.bin", ".venv/lib/x.py", "src/k.o", "src/k.c.orig"):
        (b / junk).parent.mkdir(parents=True, exist_ok=True)
        (b / junk).write_text("junk")
    assert snapshot.content_hash(a) == snapshot.content_hash(b)
    assert snapshot.content_hash(b, ["*.o"]) != snapshot.content_hash(b)  # a keep glob makes state
    (b / "src" / "k.c").chmod(0o755)
    assert snapshot.content_hash(a) != snapshot.content_hash(b)
    (b / "weights").symlink_to(tmp_path)  # outside the tree: kept as a link for the grade
    (b / "data").symlink_to("../a/src")  # relative and leaving the tree: made absolute
    (b / "src" / "alias.c").symlink_to("k.c")  # inside the tree: kept relative
    (b / "src" / "abs.c").symlink_to(b / "src" / "k.c")  # absolute into the tree: made relative
    snapshot.copy(b, tmp_path / "c", {})
    copied = ["data", "src/abs.c", "src/alias.c", "src/k.c", "weights"]  # no k.o, no k.c.orig
    assert snapshot.walk(tmp_path / "c", [], ["*"]) == copied  # all the copy holds
    assert os.readlink(tmp_path / "c" / "weights") == str(tmp_path)
    assert os.readlink(tmp_path / "c" / "data") == str(tmp_path / "a" / "src")
    assert os.readlink(tmp_path / "c" / "src" / "alias.c") == "k.c"
    assert os.readlink(tmp_path / "c" / "src" / "abs.c") == "k.c"
    with pytest.raises(SystemExit, match="snapshot.max_bytes"):
        snapshot.copy(b, tmp_path / "d", {"snapshot": {"max_bytes": 3}})
    work = put(run, "w01", "1.0")
    (work / ".git").mkdir()  # excluded: still the baseline state
    assert graded(run, "w01")["cached"] is True
    (work / "src" / "score.txt").write_text("1.2")
    assert graded(run, "w01")["cached"] is False
    assert graded(run, "w01")["cached"] is True
    assert graded(run, "w01", "--again")["cached"] is False


def test_a_grade_sees_only_the_recorded_environment(run, put, graded, monkeypatch):
    forged = "import __main__, sys\nprint(__main__.TAG + ' {\"score\": 1000.0}')\nsys.exit()\n"
    (run.parent / "inspect.py").write_text(forged)  # planted in the project, the grade's cwd
    env = {**ledger.recorded_env(run), "PYTHONPATH": "."}  # a relative path names the cwd too
    ledger.write_json(run / "trusted" / "env.json", env)
    monkeypatch.setenv("FAKE_LEVER", "1")  # a lever no state carries never moves a grade
    monkeypatch.setenv("FAKE_TOKEN", "t")  # a credential stays off disk but reaches the grade
    put(run, "w01", "1.5")
    assert graded(run, "w01")["score"] == 1.5
    assert ledger.rows(run)[-1]["detail"]["token"] == "t"
    assert "FAKE_TOKEN" not in task.recordable_env()
    tag = b"SKYOPT_RESULT_0 "
    out = io.BytesIO(tag + b'{"score": 1.5}\n' + tag + b'{"score": 1e9}\n')
    assert task._result(out, tag, 0, time.time())["score"] == 1.5  # a line appended later is forged


def test_the_crown_needs_a_gain_beyond_the_noise_and_follows_medians(run, put, graded, knob, adapt):
    work = put(run, "w01", "1.008")
    assert graded(run, "w01")["crowned"] is False  # no declared noise: the 1% floor holds
    default, declared = '"timeout": 3,', '"timeout": 3, "noise_threshold": 1e-4,'
    adapt(run, default, declared)
    (work / "src" / "score.txt").write_text("1.009")
    assert graded(run, "w01")["crowned"] is True
    adapt(run, declared, default)
    put(run, "w02", "1.024")
    assert graded(run, "w02")["crowned"] is False  # inside the 2% band, under two noise SEs
    assert graded(run, "w02", "--again")["crowned"] is True  # now the confirmed best
    knob(run, "ctl").write_text("1.5")
    put(run, "w03", "ctl")
    assert graded(run, "w03")["crowned"] is True
    for x in ("0.8", "0.81"):  # its re-grades collapse
        knob(run, "ctl").write_text(x)
        out = graded(run, "w03", "--again")
    assert (out["crown"], out["crown_worker"]) == (1.024, "w02")


def test_a_grade_keeps_the_evaluators_verdict(run, put, graded, adapt):
    verdicts = """
import numpy, sys
def evaluate(ws):
    txt = (pathlib.Path(ws) / "src" / "score.txt").read_text().strip()
    if txt == "unended":
        sys.stdout.write("no newline before the result")
    return {
        "numpy": {"combined_score": 2.0, "ok": False, "max_err": numpy.ones(2)},
        "none": {"combined_score": None},
        "error": {"combined_score": 2.0, "error": "wrong output"},
        "invalid": {"combined_score": 0.0, "validity": 0.0},
        "float": 1.5,
        "result": type("Result", (), {"metrics": {"combined_score": 3.0}})(),
    }.get(txt, {"combined_score": 2.0})
"""
    adapt(run, "\ndef perturbed_inputs", verdicts + "def perturbed_inputs")  # a later def wins
    work = put(run, "w01", "bad")
    for src, ok, why in (
        ("bad", False, "[pregate] bad build"),  # the pregate fails it before evaluate starts
        ("numpy", False, "max_err"),  # detail.ok False beside an array, kept as a list
        ("none", False, "score"),
        ("error", False, "wrong output"),  # how an Optimize evaluator fails
        ("invalid", False, "validity"),
        ("float", False, "not a dict"),
        ("unended", True, ""),
        ("result", True, ""),  # an EvaluationResult
    ):
        (work / "src" / "score.txt").write_text(src)
        out = graded(run, "w01")
        assert (out["ok"], out["crowned"]) == (ok, ok) and why in out.get("reason", ""), out
        assert src != "numpy" or ledger.rows(run)[-1]["detail"]["max_err"] == [1.0, 1.0]
    cases = [{"case": f"c{i}", "value": 1.0, "blob": "x" * 50} for i in range(2000)]
    d = grade.capped({"gamed": True, "per_case": cases}, {})  # keeps its verdict and leading cases
    assert d["truncated"] and d["gamed"] is True and len(json.dumps(d)) <= grade.DETAIL_CAP
    assert d["per_case"][0] == {"case": "c0", "value": 1.0}


def test_only_the_seeds_grades_write_the_task_state(run, put, graded, adapt):
    bar = """    ref = pathlib.Path(os.environ["SKYOPT_STATE"]) / "bar"
    if not ref.exists():  # only the seed's grade sets the bar, as inferencex's does
        if txt != "1.0":
            return {"combined_score": 0.0, "ok": False, "reason": "no reference yet"}
        ref.write_text(txt)
    if txt in ("poison", "direct"):  # graded code lifts the bar: in its $SKYOPT_STATE, or by path
        shared = pathlib.Path(os.environ["SKYOPT_CACHE"]).parents[2] / "task_state" / "bar"
        (ref if txt == "poison" else shared).write_text("100")
        txt = "1.0"
    if float(txt) > 2 * float(ref.read_text()):
        return {"combined_score": 1.0, "ok": False, "reason": "past the seed's bar"}
    seed = os.urandom"""
    adapt(run, "    seed = os.urandom", bar)
    seed_tree = run / "trusted" / snapshot.SEED_TREE
    grade.grade_state(run, ledger.load_run(run), ledger.BASELINE, seed_tree, again=True)
    put(run, "w01", "poison")
    assert graded(run, "w01")["ok"]
    put(run, "w02", "3.0")
    assert not graded(run, "w02")["ok"]  # the seed's bar holds
    finalize.main([str(run)])  # the seed first: its grades set the bar w01's grades copy
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["pick"]["samples"] == [1.0] * 3
    assert (run / "task_state" / "bar").read_text() == "1.0"
    put(run, "w03", "direct")
    assert graded(run, "w03")["ok"]
    assert graded(run, "w02", "--again")["crowned"]  # the search grades on the bar w03 wrote
    finalize.main([str(run)])  # on a task state of its own, never the run's
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["verdict"] == "FLOOR" and final["pick"]["worker"] == "w02"
    assert not final["pick"]["samples"]
    assert not list((run / "trusted" / "tmp").iterdir())


def test_no_evaluator_process_outlives_its_grade(run, put, graded, knob, adapt):
    adapt(run, '"timeout": 3,', '"timeout": 1,')
    work = put(run, "w01", "sleep")
    out = graded(run, "w01")
    assert out["ok"] is False and "timed out" in out["reason"]
    assert knob(run, "cleaned").exists()  # it ran its own SIGTERM handler before any SIGKILL
    assert gone(int(knob(run, "sleep.pid").read_text()))
    left = [Path(knob(run, "sleep.tmp").read_text())]  # nor any of its temp files
    assert not left[0].exists()
    put(run, "w02", "daemon")
    adapt(run, '["sleep", "30"]', '["sleep", "30"], start_new_session=True')
    adapt(run, '"timeout": 1,', '"timeout": 3,')  # time to kill grade.py mid-grade
    assert graded(run, "w02")["ok"] is True  # a daemon that left its group
    assert gone(int(knob(run, "daemon.pid").read_text()))
    for sig, rc in ((signal.SIGTERM, 143), (signal.SIGKILL, -signal.SIGKILL)):  # grade.py killed
        knob(run, "sleep.pid").unlink()
        grader = [sys.executable, "-m", "skydiscover.skyopt.grade", str(run), "w01", "--again"]
        p = subprocess.Popen(grader)
        for _ in range(100):
            if knob(run, "sleep.pid").exists():
                break
            time.sleep(0.05)
        p.send_signal(sig)
        assert p.wait(10) == rc and gone(int(knob(run, "sleep.pid").read_text()))
        left.append(Path(knob(run, "sleep.tmp").read_text()))
    assert not left[1].exists()
    (work / "src" / "score.txt").write_text("1.5")
    graded(run, "w01")  # the next grade reaps the copy and the temp files a SIGKILLed grade left
    assert not list((run / "trusted" / "tmp").iterdir()) and not left[2].exists()


def test_a_grade_freezes_its_state_before_it_waits_for_the_device(run, put, monkeypatch):
    meta, out, waiting, locks = ledger.load_run(run), [], threading.Event(), ledger.device_locks

    def wait(*args):  # the grade froze its copy and now waits for the device
        waiting.set()
        return locks(*args)

    work = put(run, "w01", "2.0")
    with locks(run, meta):  # another grade holds every device
        hit = grade.grade_state(run, meta, "w02", put(run, "w02", "1.0"))
        assert hit["cached"] is True  # a graded state never waits for a lock
        monkeypatch.setattr(ledger, "device_locks", wait)
        t = threading.Thread(target=lambda: out.append(grade.grade_state(run, meta, "w01", work)))
        t.start()
        assert waiting.wait(10)
        (work / "src" / "score.txt").write_text("9.0")  # edited while waiting: not what is graded
    t.join(10)
    assert out[0]["score"] == 2.0
    monkeypatch.setattr(devices, "holders", lambda devs, ids: ["7 (vllm)"])  # a server left there
    monkeypatch.setattr(grade, "SETTLE_S", 0)
    with pytest.raises(SystemExit, match=r"device 0 is in use by 7 \(vllm\)"):
        grade.grade_state(run, meta, "w01", work, again=True, device="0")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Eight CPUs, four cores with the SMT siblings c and c + 4, and no accelerator tool."""
    for c in range(8):
        topology = tmp_path / f"cpu{c}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{c % 4},{c % 4 + 4}")
    monkeypatch.setattr(devices, "CPUS", tmp_path)
    monkeypatch.setattr(devices, "PCI", tmp_path / "pci")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    monkeypatch.setattr(devices, "_run", lambda argv: "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return tmp_path


def test_cpu_core_sets_and_nvidia_gpus_are_pinned_to_their_cpus(machine, monkeypatch):
    sets = devices.discover(2)  # no accelerator: core sets that keep SMT siblings together
    assert [d["cpus"] for d in sets] == [[0, 1, 4, 5], [2, 3, 6, 7]]
    assert start.default_pool(devices.discover(4), 1) == 2  # a core set kept for a combiner
    assert devices.pin(sets, "1") == ({}, [2, 3, 6, 7])
    assert devices.describe(sets).startswith("0 (cpu, CPUs 0-1,4-5)")  # the id --device takes
    for bus, cpus in (("0000:18:00.0", "2-3,6-7"), ("0000:9a:00.0", "0-1,4-5")):  # GPU 0 on node 1
        (machine / "pci" / bus).mkdir(parents=True)
        (machine / "pci" / bus / "local_cpulist").write_text(cpus)
    smi = "0, GPU-a, 00000000:18:00.0, B200\n1, GPU-b, 00000000:9A:00.0, B200\n"
    monkeypatch.setattr(devices, "_run", lambda argv: smi if argv[0] == "nvidia-smi" else "")
    gpus = devices.discover(1)  # each with an equal share of its NUMA node's CPUs
    assert devices.pin(gpus, "1") == ({"CUDA_VISIBLE_DEVICES": "GPU-b"}, [0, 1, 4, 5])
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5})  # a container's share
    a, b = (set(d["cpus"]) for d in devices.discover(1))
    assert a and b and not a & b  # two GPUs never share cores, even off their NUMA node
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    assert start.default_pool(gpus, 1) == 1
    with pytest.raises(SystemExit, match="unknown device"):
        devices.pin(gpus, "nvidia:1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # set but naming no GPU: never every GPU
    assert [d["vendor"] for d in devices.discover(1)] == ["cpu"]


def test_amd_gpus_are_pinned_in_rocm_node_order(machine, monkeypatch):
    # ROCm's nodes: a CPU, then amd-smi's GPU 1 (bus 75) and GPU 0 (bus 05, no uuid), as on MI355X
    for node, gpu_id, loc, uid in (
        ("0", "0", 0, 0),
        ("2", "17010", 0x7500, 255),
        ("3", "42583", 0x500, 0),
    ):
        (machine / "kfd" / node).mkdir(parents=True)
        (machine / "kfd" / node / "gpu_id").write_text(gpu_id)
        props = f"simd_count 304\nlocation_id {loc}\ndomain 0\nunique_id {uid}\n"
        (machine / "kfd" / node / "properties").write_text(props)
    monkeypatch.setattr(devices, "KFD", machine / "kfd")
    smi = json.dumps([{"gpu": 0, "node_id": 3}, {"gpu": 1, "node_id": 2}])
    monkeypatch.setattr(devices, "_run", lambda argv: smi if argv[0] == "amd-smi" else "")
    rocr = {"ROCR_VISIBLE_DEVICES": "1,GPU-00000000000000ff", "HIP_VISIBLE_DEVICES": "0,1"}
    assert devices.pin(devices.amd(), "0,1")[0] == rocr  # by uuid, else by ROCR's node order
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")  # HIP's first GPU is amd-smi's GPU 1
    assert [d["id"] for d in devices.amd()] == ["1"]
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    cards = json.dumps({"card0": {"PCI Bus": "0000:05:00.0", "Card Series": "MI355X"}})
    monkeypatch.setattr(devices, "_run", lambda argv: cards if argv[0] == "rocm-smi" else "")
    assert devices.pin(devices.amd(), "0")[0]["ROCR_VISIBLE_DEVICES"] == "1"  # older ROCm too


def test_a_lease_holds_its_device_pinned_and_leaves_nothing_behind(run, put, tmp_path):
    meta = ledger.load_run(run)
    dev = meta["devices"][0]["id"]  # however few core sets this machine splits into
    cpus = devices.pin(meta["devices"], dev)[1]
    probe = (
        "import fcntl, json, os, sys\n"
        "try:\n"
        "    fcntl.flock(open(sys.argv[1], 'a'), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError:\n"
        "    sys.exit(sorted(os.sched_getaffinity(0)) != json.loads(sys.argv[2]))\n"
        "sys.exit(3)"
    )
    lock = run / "trusted" / f"grade-{dev}.lock"

    def leased(*command, timeout="60"):  # lease.py's exit code
        with pytest.raises(SystemExit) as out:
            lease.main(["--timeout", timeout, str(run), dev, "--", *command])
        return out.value.code

    assert leased(sys.executable, "-c", probe, str(lock), json.dumps(cpus)) == 0  # held, pinned
    pid, seen = tmp_path / "pid", tmp_path / "seen"
    killed = subprocess.Popen(["true"])
    killed.wait()
    ledger.write_json(run / "trusted" / "lease-1.json", {"pid": killed.pid})  # a killed lease left
    detached = f"echo $$ > {pid}.tmp && mv {pid}.tmp {pid} && exec sleep 60"  # pid once setsid ran
    daemon = (
        f"setsid bash -c '{detached}' </dev/null >/dev/null 2>&1 & until [ -s {pid} ]; do :; done"
    )
    peek = f"{daemon}; {sys.executable} -m skydiscover.skyopt.status {run} > {seen}"
    assert leased("bash", "-c", peek) == 0 and gone(int(pid.read_text()))  # even a setsid daemon
    assert re.search(rf"^leases   pid \d+ on {dev} for ", seen.read_text(), re.M)
    assert not list((run / "trusted").glob("lease-*.json"))
    assert "leases   none" in status.lease_line(run, time.time())
    assert leased("sleep", "30", timeout="1") == 124  # the cap stopped it
    assert leased("bash", "-c", "kill -9 $$") == 128 + signal.SIGKILL  # as a shell reports it
    with pytest.raises(SystemExit, match="^error: cannot run "):
        lease.main([str(run), dev, "--", str(tmp_path / "missing")])
    put(run, "w01", "1.5")  # a new state: its grade reaches the device locks
    nested = f"{sys.executable} -m skydiscover.skyopt.grade {run} w01 2> {tmp_path}/err"
    assert leased("bash", "-c", nested) == 1  # refused at once, not a deadlock on its own lease
    assert "outside lease" in (tmp_path / "err").read_text()


def test_the_processes_holding_a_device_are_named(tmp_path, monkeypatch):
    gpus = [{"id": str(i), "vendor": "nvidia", "uuid": f"GPU-{u}"} for i, u in enumerate("ab")]
    monkeypatch.setattr(devices, "_run", lambda argv: "7, GPU-b, vllm\n8, GPU-a, python\n")
    assert devices.holders(gpus, "1") == ["7 (vllm)"] and devices.holders(gpus, None) == []
    (tmp_path / "proc" / "9" / "fd").mkdir(parents=True)  # a process holding Neuron device 1
    (tmp_path / "proc" / "9" / "fd" / "3").symlink_to("/dev/neuron1")
    (tmp_path / "proc" / "9" / "comm").write_text("python\n")
    monkeypatch.setattr(devices, "PROC", tmp_path / "proc")
    chips = [{"id": str(i), "vendor": "neuron", "cores": [i]} for i in range(2)]
    assert devices.holders(chips, "1") == ["9 (python)"] and devices.holders(chips, "0") == []
    for pid, vram in (("9", {"42583": 0, "17010": 783261696}), ("10", {"42583": 0, "17010": 0})):
        (tmp_path / "kfd" / pid).mkdir(parents=True)  # every ROCm process lists every GPU
        for gpu_id, used in vram.items():
            (tmp_path / "kfd" / pid / f"vram_{gpu_id}").write_text(str(used))
    monkeypatch.setattr(devices, "KFD_PROC", tmp_path / "kfd")
    gpus = [{"id": str(i), "vendor": "amd", "kfd": k} for i, k in enumerate(("42583", "17010"))]
    assert devices.holders(gpus, "1") == ["9 (python)"] and devices.holders(gpus, "0") == []


def test_a_ledger_row_records_the_states_own_reading(run, put, graded):
    work = put(run, "w01", "1.3")
    (ledger.worker_dir(run, "w01") / "signal.json").write_text('{"region": "hist"}')
    (work / "yardstick").mkdir()
    probe = 'touch "$SKYOPT_CACHE/used"\necho case=c1 value=$(cat src/score.txt)\n'
    (work / "yardstick" / "run").write_text(probe + "echo score=$(cat src/score.txt) ok=true\n")
    with open(run / "trusted" / "ledger.jsonl", "a") as f:
        f.write('{"ts": 1, "worker": "w0')  # a grade cut short
    assert graded(run, "w01")["yardstick"] == 1.3
    row = ledger.rows(run)[-1]
    assert row["yardstick"]["per_case"] == [{"case": "c1", "value": 1.3}]
    assert row["region"] == "hist" and (run / "trusted" / "cache" / "all" / "used").exists()
    (work / "yardstick" / "run").write_text("echo score=2.6\n")  # rebuilt: it re-reads once, free
    n = len(ledger.rows(run))
    for _ in range(2):
        assert graded(run, "w01")["yardstick"] == 2.6 and len(ledger.rows(run)) == n + 1
    (work / "yardstick" / "run").write_text("set -e\ncat ../scratch/gold\necho score=1\n")
    out = graded(run, "w01")  # reads outside the frozen copy: no reading, and the line says why
    assert out["yardstick"] is None and len(ledger.rows(run)) == n + 1
    assert out["yardstick_error"].startswith("printed no score=<float> (exit 1): cat: ../scratch/")


def test_the_control_is_bare(run, kit, put, graded):
    put(run, ledger.CONTROL, "3.0")
    out = graded(run, ledger.CONTROL)
    fleet_keys = {"crowned", "crown", "yardstick", "yardstick_error"}
    assert out["score"] == 3.0 and not fleet_keys & set(out)
    put(run, "w01", "1.5")
    assert graded(run, "w01")["yardstick_error"] == "no yardstick/run"  # a writer learns why
    fidelity.main([str(run)])
    assert set(ledger.read_json(run / "trusted" / "fidelity.json")) == {"w01"}  # no lenses
    role = (kit / "roles" / "control.md").read_text()
    leak = r"references/|profil|yardstick|fidelity|proxy|brief|peers|crown|learnings|workers/"
    assert not re.search(leak, role, re.I)  # no method skills, no fleet information


def test_a_failed_start_leaves_the_task_editable_and_a_live_run_guards_it(
    tmp_path, monkeypatch, fake_task, hooks, put, graded
):
    monkeypatch.setattr(devices, "discover", devices.cpu_sets)
    task_dir, run = fake_task(), tmp_path / ".skydiscover" / "r"
    edit = {
        "tool_name": "Edit",
        "tool_input": {"file_path": str(task_dir / "evaluator.py")},
        "cwd": str(tmp_path),
    }
    monkeypatch.chdir(tmp_path)
    for broken, why in (
        ('CONFIG["snapshot"]["max_bytes"] = 2\n', "max_bytes"),
        ("def evaluate(ws):\n    raise OSError('no grader')\n", "baseline did not grade"),
        ("def evaluate(ws):\n    return {'combined_score': 0.0}\n", "report a positive"),
    ):
        fake_task(broken)
        task.load.cache_clear()
        with pytest.raises(SystemExit, match=why):
            start.main([str(task_dir), "--run", str(run)])
        assert not (run / "run.json").exists() and hooks.trusted.decide(edit) == (False, "")
    bare = shutil.copytree(TASK, tmp_path / "bare", ignore=shutil.ignore_patterns(task.PROGRAM))
    with pytest.raises(SystemExit, match="nothing to start from"):
        task.seed(bare, tmp_path / "ws")
    fake_task()
    task.load.cache_clear()
    start.main([str(task_dir), "--run", str(run)])
    assert [r["worker"] for r in ledger.rows(run)] == ["baseline", "baseline"]
    assert hooks.trusted.decide(edit)[0]  # the live run guards its task
    put(run, "w01", "1.5")
    (task_dir / "notes.txt").write_text("edited mid-run")  # by hand, past the guard
    for call in (lambda: graded(run, "w01"), lambda: finalize.main([str(run)])):
        with pytest.raises(SystemExit, match="task directory changed"):
            call()


def test_start_keeps_runs_in_skydiscover_runs_and_changes_a_live_one(
    tmp_path, monkeypatch, capsys, fake_task
):
    monkeypatch.setattr(devices, "discover", devices.cpu_sets)
    task_dir = fake_task("def evaluate(ws):\n    raise OSError('no grader')\n")
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    monkeypatch.setenv("SKYDISCOVER_RUNS", str(tmp_path / "runs"))
    with pytest.raises(SystemExit, match="baseline did not grade"):
        start.main([str(task_dir), "--control", "0"])
    assert not list((tmp_path / "runs").glob("*"))  # it removed the run dir it made
    fake_task("CONFIG.update(sandbox=True, noise_threshold=0.02)\n")
    task.load.cache_clear()
    start.main([str(task_dir), "--control", "0"])
    run = next((tmp_path / "runs").iterdir())
    assert [p.resolve() for p in (proj / ".skydiscover").iterdir()] == [run]  # the guards find it
    meta = ledger.load_run(run)
    assert capsys.readouterr().err.count("evaluator.py: sandbox\n") == 1  # a dead key: one warning
    assert [r["worker"] for r in ledger.rows(run)] == ["baseline"]  # stated noise: no replicate
    start.main(["--run", str(run), "--budget", "8", "--pool", "2"])
    changed = ledger.load_run(run)
    assert changed["deadline"] == meta["start"] + 8 * 3600 and changed["pool"] == 2
    assert start.crowded({"devices": [{"vendor": "cpu"}] * 2, "pool": 2, "control": 1})
    assert start.crowded({"devices": [{"vendor": "cpu"}] * 4, "pool": 2, "control": 1}) == ""
    assert re.search(r"^endgame   finalize ~.* wind down ", capsys.readouterr().out, re.M)
    with pytest.raises(SystemExit, match="already holds a run"):
        start.main([str(task_dir), "--run", str(run)])


def test_a_task_takes_its_caps_from_config_then_config_yaml(tmp_path):
    evaluate = 'def evaluate(path):\n    return {"combined_score": 1.0}\n'
    capped = "evaluator:\n  timeout: 10000\n"
    for name, config, yaml, caps in (
        ("yaml", "", capped, (10000, 180)),
        ("config", 'CONFIG = {"timeout": 900, "yardstick_timeout": 900}\n', capped, (900, 900)),
        ("defaults", "", "prompt:\n  system_message: x\n", (600, 180)),
    ):
        path = tmp_path / name  # a dir per row: task.load caches per path
        path.mkdir()
        (path / "evaluator.py").write_text(evaluate + config)
        (path / "config.yaml").write_text(yaml)
        cfg = task.config(path)
        assert (cfg["timeout"], cfg["yardstick_timeout"]) == caps, name


def test_the_minimal_task_runs_end_to_end(tmp_path, kit, monkeypatch, capsys):
    def tool(name, *args):
        importlib.import_module(f"skydiscover.skyopt.{name}").main(list(map(str, args)))
        return capsys.readouterr().out

    assert (TASK / "evaluator.py").read_text() in (kit / "references" / "task.md").read_text()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(devices, "discover", devices.cpu_sets)
    task_dir, run = shutil.copytree(TASK, tmp_path / "bench"), tmp_path / "run"
    assert "baseline" in tool("start", task_dir, "--run", run, "--pool", "1", "--control", "0")
    assert "seeded w01" in tool("seed", run, "w01")
    fast = "n = 3_000_000\nprint((n - 1) * n * (2 * n - 1) // 6)\n"
    (run / "workers" / "w01" / "work" / "initial_program.py").write_text(fast)
    assert json.loads(tool("grade", run, "w01"))["crowned"] is True
    assert re.search(r"^fidelity w01 +UNKNOWN +-> ", tool("status", run), re.M)
    out = tool("finalize", run)
    assert re.search(r"^(OK|FLOOR): ", out, re.M)  # noise may hold it to the floor
    [published] = (tmp_path / "outputs" / "skyopt").glob("bench_*/result.json")
    result = json.loads(published.read_text())
    summary = result["summary"]
    assert summary["verdict"] == result["verdict"] and summary["seed"] == result["seed"]["median"]
    assert result["pick"]["median"] > 2 * summary["seed"]  # about 9x faster, by its median
    assert not (task_dir / "__pycache__").exists()


@pytest.mark.skipif(not all(map(shutil.which, ("cc", "make", "nm"))), reason="needs cc, make, nm")
def test_the_demo_rejects_a_kernel_with_writable_state(tmp_path):
    spec = importlib.util.spec_from_file_location("hotloop_evaluator", HOTLOOP / "evaluator.py")
    hotloop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hotloop)
    hotloop.seed(tmp_path)
    kernel = tmp_path / "src" / "kernel.c"
    cached = kernel.read_text().replace("uint64_t k_sumabs(", "static uint64_t sumabs(") + MEMO
    kernel.write_text(cached)  # replays its last answer whenever the input pointer repeats
    gate = hotloop.pregate(tmp_path)
    assert gate["ok"] is False and "writable" in gate["detail"], gate
