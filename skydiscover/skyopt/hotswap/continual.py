"""Recompile as traffic drifts: keep the deployed engine code specialized to the traffic's shape."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..core import snapshot
from . import REPO, aiter_swap, candidates, costmodel, launch, parallelism

WAIT_EXTRA_S = 3600  # finalize and slack beyond the fleet's hours, before a compilation gives up
RETRY_S = 1800  # before a shape whose compilation failed compiles again (config: retry_s)
MAX_ATTEMPTS = 2  # compilations of one shape that fail before the loop leaves it
SETTLED_S = 60  # finalize writes result.json before the rest of the run's folder
REQUEST = (  # the lead's prompt
    "/skyopt {task} with {writers} writers and {control} for {hours} hours. Each agent has "
    "{grades} for grades. work/yardstick/run measures a workspace's edits on a persistent engine "
    "on a separate GPU and needs no lease. The deliverable is a clean diff of work/{engine} for "
    "a pull request{aiter}. Start a new run: an earlier run of this task is over, so do not resume "
    "or finalize it, and leave its files in place. Read references/serving.md before launching "
    "writers. Start keepalive.sh. Never delete files by wildcard. Do not ask questions."
)


def shape_key(traffic: dict, config: dict) -> str:
    """What makes two compilations interchangeable, as a short hash."""
    # the cases, model, engine, GPU model, server args, and what parallelism selection weighs
    cases = {k: traffic.get(k) for k in ("prefill", "decode")}
    ident = [cases, config["model"], config["engine"], config["hardware"]]
    if server_args := config.get("server_args"):
        ident.append(server_args)
    if par := config.get("parallelism"):
        ident.append({k: par[k] for k in ("sla", "top", "max_gpus", "spec") if k in par})
    return hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:10]


class Compiler:
    """The loop. Every side effect is one method, so a test can replace it."""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.config = json.loads(config_path.read_text())
        self.state = Path(self.config["state"])

    # --- deciding ------------------------------------------------------------------------------
    def run(self) -> None:
        while True:
            try:
                did = self.step()
            except (Exception, SystemExit) as e:  # a failed compilation waits for the next shape
                did = f"failed: {type(e).__name__}: {e}"
            if did != "unchanged":
                print(time.strftime("%H:%M:%S"), did, flush=True)
            time.sleep(self.config.get("poll_s", 60))

    def step(self) -> str:
        """Act on the current shape once, under the config as it is now; return what it did."""
        self.config = json.loads(self.config_path.read_text())
        key = shape_key(self.traffic(), self.config)
        current = self.current()
        if (current and current["key"] == key) or self.given_up(key):
            return "unchanged"
        if (self.state / "deployments" / key / "deployment.json").exists():
            self.deploy(key)
            return f"redeployed {key}"
        try:
            self.compile(key)
        # costmodel and launch exit on a bad config or a failed start; an interrupt stops the loop,
        # and a stopped loop's shape is not a failed one
        except (Exception, SystemExit) as e:
            self.mark_failed(key, f"{type(e).__name__}: {e}"[-400:])
            raise
        self.deploy(key)
        return f"compiled {key}"

    def deploy(self, key: str) -> None:
        """Serve shape `key`'s tree, with `serve` in the config, and make it current."""
        serve = self.config.get("serve")
        if serve:
            tree = self.state / "deployments" / key / "tree"
            self.engine_command(serve, ["stop", serve["state"]])
            start = ["start", serve["state"], "--plain", "--tree", str(tree)]
            self.engine_command(serve, start, key)
        self.set_current(key)

    def given_up(self, key: str) -> bool:
        """Whether shape `key` failed under RETRY_S ago, or MAX_ATTEMPTS times."""
        path = self.state / "failed" / key
        if not path.exists():
            return False
        failed = json.loads(path.read_text())
        wait = self.config.get("retry_s", RETRY_S)
        return failed["attempts"] >= MAX_ATTEMPTS or time.time() - failed["at"] < wait

    def compile(self, key: str) -> None:
        template, model = Path(self.config["template"]), self.config["model"]
        theirs = json.loads((template / "serve.json").read_text())["model"]
        if theirs != model:  # the template's prompt and limits are its own model's
            raise RuntimeError(
                f"{template} serves {theirs}, not {model}: make a task for {model} with newtask "
                "and use it as the template"
            )
        seed = self.deployed_tree()
        task = self.task_path(key)
        if self.config.get("parallelism"):
            self.select(key, str(seed))
        self.make_task(key)
        self.setup_task(task, seed)  # writes the corpus the yards' workload reads
        self.restart_yards(seed, key)
        started = time.time()
        self.launch_fleet(task, key)
        try:
            output = self.wait_for_result(task, key, started)
        finally:
            self.end_fleet(key)
        self.record(key, str(seed), str(output))

    def restart_yards(self, seed: Path, key: str) -> None:
        """Each persistent engine's tree must be the seed, or a workspace's diff means nothing."""
        workload = str(self.task_path(key) / "workload.json")
        for yard in (self.config["yard"], self.config.get("yard_fast")):
            if yard:
                self.engine_command(yard, ["stop", yard["state"]])
                tree = Path(yard["state"] + "-tree")
                if tree.exists():
                    shutil.rmtree(tree)
                candidates.copy_tree(seed, tree, self.config["engine"])
                args = ["start", yard["state"], "--tree", str(tree), "--capture-for", workload]
                self.engine_command(yard, args, key)

    # --- writing ------------------------------------------------------------------------------
    def select(self, key: str, seed: str) -> None:
        """Measure the cost model's shortlist for this shape and record the best scheme."""
        par, engine_name = self.config["parallelism"], self.config["engine"]
        gpus = par["gpus"].split(",")
        folder = self.state / "parallelism" / key
        folder.mkdir(parents=True, exist_ok=True)
        workload, template = self.shape_workload(), Path(self.config["template"])
        corpus = (template / workload["corpus"]).resolve()
        if not corpus.is_file():
            raise RuntimeError(f"{corpus} is missing: run {template}/evaluator.py setup once")
        workload["corpus"] = str(corpus)
        (folder / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
        m = costmodel.Model.from_hf(par["hf_config"])
        spec = costmodel.load_spec(par.get("spec") or [self.config["hardware"]])
        pi = costmodel.load_pi(m, par.get("routing"), 0.0)
        sla = (par["sla"]["ttft"], par["sla"]["tps"])
        budget = self.gpu_budget()
        k = par.get("top") or parallelism.top_k(sla)
        # the yards serve the choice, and no engine's swaps cover attention-DP ranks: SGLang's
        # server swaps one (sglang_server.py), and vLLM's DP engines were never checked
        top = parallelism.shortlist(m, workload, sla, k, budget, spec, pi, attention_dp=False)
        if not top:
            raise RuntimeError(f"no scheme on {budget} GPUs or fewer meets the SLA {sla}")
        measured = []
        for s, modeled in top:
            given = self.config.get("server_args", [])
            args = given + parallelism.server_args(s, engine_name, given)
            row: dict = {"scheme": str(s), "gpus": s.n, "server_args": args, "model_tpm": modeled}
            try:
                state = folder / str(s).replace("/", "_")
                reading = self.measure(args, gpus[: s.n], folder / "workload.json", seed, state)
            except (Exception, SystemExit) as e:  # launch.start exits when the engine fails
                row["error"] = f"{type(e).__name__}: {e}"[-400:]
            else:
                row.update({k: reading.get(k) for k in ("cases", "stats", "nll", "ready_s")})
                row.update(parallelism.score(workload, reading, s.n, sla))
            measured.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "stats"}), flush=True)
        chosen = parallelism.choose(measured)
        record = {"isl_osl": parallelism.traffic(workload), "sla": par["sla"], "max_gpus": budget}
        record.update(spec=spec["source"], seed=seed, candidates=measured, choice=chosen)
        (self.state / "parallelism" / f"{key}.json").write_text(json.dumps(record, indent=1) + "\n")

    def make_task(self, key: str) -> None:
        """A copy of the task template whose workload is this shape; setup links the seed."""
        template, task = Path(self.config["template"]), self.task_path(key)
        if task.exists():
            shutil.rmtree(task)
        shutil.copytree(template, task, ignore=shutil.ignore_patterns("pristine", "golden.json"))
        (task / ".gitignore").write_text("*\n")  # the loop's copy: git ignores all of it
        (task / "workload.json").write_text(json.dumps(self.shape_workload(), indent=2) + "\n")
        serve = task / "serve.json"  # grades serve what the yards serve; compile checked the model
        spec = json.loads(serve.read_text())
        spec["server_args"] = self.server_args(key)
        serve.write_text(json.dumps(spec, indent=1) + "\n")

    def record(self, key: str, seed: str, output: str) -> None:
        """The deployment: the seed with the run's verified diff applied, and both diffs."""
        result = json.loads((Path(output) / "result.json").read_text())
        verdict = (result.get("summary") or result).get("verdict")
        if verdict not in ("OK", "FLOOR"):
            raise SystemExit(
                f"{output}: the run verified nothing (verdict {verdict}); nothing to deploy"
            )
        folder = self.state / "deployments" / key
        new = folder.with_name(f".{key}.new")  # built beside it: the seed may be its own tree
        if new.exists():
            shutil.rmtree(new)
        candidates.copy_tree(Path(seed), new / "tree", self.config["engine"])
        # FLOOR reports the control's state, or the seed's, when the fleet's pick did not clear it:
        # still the best state the run verified
        step = (Path(output) / "patch.diff").read_text()
        if step:
            git = ["git", "apply", "-"]
            subprocess.run(git, cwd=new / "tree", input=step, text=True, check=True)
        (new / "step.diff").write_text(step)
        pristine = Path(self.config["pristine"])
        (new / "pr.diff").write_text(tree_diff(pristine, new / "tree", self.config["engine"]))
        if (new / "tree" / "aiter").is_dir():  # against aiter's root, for its own repository
            old_aiter, new_aiter = pristine / "aiter", new / "tree" / "aiter"
            aiter = tree_diff(old_aiter, new_aiter, *aiter_swap.EDITABLE, skip=aiter_swap.SKIPPED)
            (new / "aiter.diff").write_text(aiter)
        shutil.copy(Path(output) / "result.json", new / "result.json")
        meta = {"key": key, "verdict": verdict, "seed": seed, "output": output}
        meta.update(traffic=self.traffic(), recorded=time.time())
        if selected := self.selection(key):
            meta["parallelism"] = selected
        (new / "deployment.json").write_text(json.dumps(meta, indent=1) + "\n")
        if folder.exists():
            shutil.rmtree(folder)
        new.rename(folder)

    def set_current(self, key: str) -> None:
        tree = self.state / "deployments" / key / "tree"
        current = {"key": key, "tree": str(tree), "deployed": time.time()}
        (self.state / "current.json").write_text(json.dumps(current, indent=1) + "\n")

    def mark_failed(self, key: str, error: str = "") -> None:
        path = self.state / "failed" / key
        path.parent.mkdir(parents=True, exist_ok=True)
        attempts = json.loads(path.read_text())["attempts"] + 1 if path.exists() else 1
        record = {"at": time.time(), "attempts": attempts, "error": error}
        path.write_text(json.dumps(record) + "\n")

    # --- reading ------------------------------------------------------------------------------
    def traffic(self) -> dict:
        return json.loads(Path(self.config["traffic"]).read_text())

    def shape_workload(self) -> dict:
        """The template's workload with the current shape's cases."""
        workload = json.loads((Path(self.config["template"]) / "workload.json").read_text())
        traffic = self.traffic()
        workload.update({case: traffic.get(case, []) for case in ("prefill", "decode")})
        return workload

    def selection(self, key: str | None) -> dict | None:
        """The parallelism `select` chose for shape `key`, if it chose one."""
        path = self.state / "parallelism" / f"{key}.json"
        return json.loads(path.read_text()) if key and path.exists() else None

    def server_args(self, key: str | None) -> list[str]:
        """What the engines of shape `key` serve with: its parallelism choice's, or the config's."""
        selected = self.selection(key)
        return selected["choice"]["server_args"] if selected else self.config.get("server_args", [])

    def gpu_budget(self) -> int:
        """The most GPUs a scheme may take: within each pin and each agent's share of grade GPUs."""
        par, fleet = self.config["parallelism"], self.config["fleet"]
        engines = (self.config["yard"], self.config.get("yard_fast"), self.config.get("serve"))
        counts = [len(par["gpus"].split(",")), *(len(e["pin"].split(",")) for e in engines if e)]
        env = fleet.get("env", {})
        if grades := next((env[v] for v in launch.PIN_VARS if v in env), None):
            agents = fleet["writers"] + (1 if fleet.get("control", True) else 0)
            counts.append(max(1, len(grades.split(",")) // agents))  # each agent's share, or 1
        return min(par.get("max_gpus", counts[0]), *counts)

    def current(self) -> dict | None:
        path = self.state / "current.json"
        return json.loads(path.read_text()) if path.exists() else None

    def deployed_tree(self) -> Path:
        """The code a compilation starts from: the deployed tree, or the original source."""
        current = self.current()
        return Path(current["tree"]) if current else Path(self.config["pristine"])

    def has_aiter(self) -> bool:
        return candidates.aiter_checkout(self.deployed_tree()) is not None

    def task_path(self, key: str) -> Path:
        template = Path(self.config["template"])
        return template.parent / f"{template.name}-{key}"  # its evaluator finds the repo by depth

    # --- side effects --------------------------------------------------------------------------
    def engine_command(self, where: dict, args: list[str], key: str | None = None) -> None:
        """Run engine.py on `where`'s pin."""
        # a parallelism choice on n GPUs takes the first n of the pin
        pin, selected = where["pin"], self.selection(key)
        if args[0] == "start":
            args = args + ["--model", self.config["model"], "--engine", self.config["engine"]]
            if where.get("layers"):  # a fast tier
                args += ["--layers", str(where["layers"])]
            if server_args := self.server_args(key):
                args += ["--", *server_args]
            if selected:
                pin = ",".join(pin.split(",")[: selected["choice"]["gpus"]])
        env = {k: v for k, v in os.environ.items() if k not in launch.PIN_VARS}  # only `pin`
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
        env.update(launch.pin(pin))
        cmd = [sys.executable, "-m", "skydiscover.skyopt.hotswap.engine", *args]
        subprocess.run(cmd, cwd=REPO, env=env, check=True)

    def setup_task(self, task: Path, seed: Path) -> None:
        """Run the task's setup on the seed: its pristine link, corpus and golden.json."""
        argv = [sys.executable, "evaluator.py", "setup", str(seed)]
        subprocess.run(argv, cwd=task, env={**os.environ, **self.fleet_env(task)}, check=True)

    def measure(
        self, server_args: list[str], gpus: list[str], workload: Path, tree: str, state: Path
    ) -> dict:
        """bench.py's reading of `workload` on a cold production engine, as a grade's."""
        opts = launch.options(self.config["model"], self.config["engine"], tree, server_args)
        opts["pin"] = launch.pin(",".join(gpus))
        return launch.cold_reading(state, opts, workload)

    def launch_fleet(self, task: Path, key: str) -> None:
        """Start the lead of shape `key`'s SkyOpt run in tmux."""
        fleet = self.config["fleet"]
        n = (self.selection(key) or {"choice": {"gpus": 1}})["choice"]["gpus"]
        request = REQUEST.format(
            task=task,
            writers=fleet["writers"],
            control="a control" if fleet.get("control", True) else "no control",
            hours=fleet["hours"],
            grades="its own GPU" if n == 1 else f"{n} GPUs of its own (seed --device with {n} ids)",
            engine=self.config["engine"],
            aiter=" (and one of work/aiter for aiter)" if self.has_aiter() else "",
        )
        argv = ["env", *(f"{k}={v}" for k, v in self.fleet_env(task).items())]
        argv += ["claude", "--dangerously-skip-permissions"]
        if fleet.get("model"):
            argv += ["--model", fleet["model"]]
        subprocess.run(["tmux", "kill-session", "-t", session(key)], capture_output=True)
        tmux = ["tmux", "new-session", "-d", "-s", session(key), "-c", self.config["project"]]
        subprocess.run([*tmux, shlex.join([*argv, request])], check=True)

    def end_fleet(self, key: str) -> None:
        subprocess.run(["tmux", "kill-session", "-t", session(key)], capture_output=True)

    def decline_prompts(self, session: str) -> None:
        """Answer No to a confirmation the lead's CLI asks despite skipped permissions."""
        # nobody watches the loop, and a waiting lead stops the whole run
        pane = subprocess.run(["tmux", "capture-pane", "-p", "-t", session], capture_output=True)
        tail = pane.stdout.decode(errors="replace")[-3000:]
        if "Do you want to proceed?" not in tail:
            return
        prompt = tail.rsplit("Do you want to proceed?", 1)[1]  # its options, not older text's
        no = re.search(r"(\d)\.\s+No\b", prompt)
        subprocess.run(["tmux", "send-keys", "-t", session, no[1] if no else "Escape"])

    def fleet_env(self, task: Path) -> dict:
        """What the fleet's yardsticks read: the engines' state directories, the task's workload."""
        env = {"HOTSWAP_STATE": self.config["yard"]["state"]}
        env["HOTSWAP_WORKLOAD"] = str(task / "workload.json")
        if self.config.get("yard_fast"):
            env["HOTSWAP_STATE_FAST"] = self.config["yard_fast"]["state"]
        return env | self.config["fleet"].get("env", {})  # e.g. ROCR_VISIBLE_DEVICES: grade GPUs

    def wait_for_result(self, task: Path, key: str, started: float) -> Path:
        """The run's published folder: outputs/skyopt/<task>_<run start>."""
        outputs = Path(self.config["project"]) / "outputs" / "skyopt"
        deadline = started + self.config["fleet"]["hours"] * 3600 + WAIT_EXTRA_S
        while time.time() < deadline:
            for result in outputs.glob(f"{task.name}*/result.json"):
                mtime = result.stat().st_mtime
                # file times are coarser than time.time(): one written right after the start
                # can read as before it
                if mtime > started - 1 and time.time() - mtime > SETTLED_S:
                    return result.parent
            self.decline_prompts(session(key))
            time.sleep(60)
        raise RuntimeError(f"no result for {task.name} in {outputs} by the deadline")


def session(key: str) -> str:
    """The tmux session of the lead compiling shape `key`."""
    return f"continual-{key}"


def tree_diff(old: Path, new: Path, *dirs: str, skip: tuple[str, ...] = ()) -> str:
    """A text diff of `dirs` from `old` to `new`, as git apply takes it from their roots."""
    names = {p.name for root in (old, new) if root.is_dir() for p in root.iterdir()}
    ignore = [f"/{name}" for name in sorted(names - set(dirs))] + [f"/{s}" for s in skip]
    return snapshot.diff(old, new, {"snapshot": {"ignore": ignore}})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("run", "adopt", "status"))
    ap.add_argument("config", type=Path)
    ap.add_argument("output", type=Path, nargs="?", help="adopt: a SkyOpt run's output folder")
    a = ap.parse_args()
    if a.cmd == "adopt" and not (a.output and (a.output / "result.json").is_file()):
        ap.error("adopt takes a SkyOpt run's output folder, which holds result.json")
    compiler = Compiler(a.config.resolve())
    if a.cmd == "run":
        compiler.run()
    elif a.cmd == "adopt":
        key = shape_key(compiler.traffic(), compiler.config)
        compiler.record(key, str(compiler.deployed_tree()), str(a.output.resolve()))
        compiler.deploy(key)
        print(f"adopted {a.output} as deployment {key}")
    else:
        found = sorted((compiler.state / "deployments").glob("[!.]*/deployment.json"))
        rows = [json.loads(p.read_text()) for p in found]
        for r in rows:
            if selected := r.pop("parallelism", None):
                r["scheme"] = selected["choice"]["scheme"]
        rows = [{k: v for k, v in r.items() if k != "traffic"} for r in rows]
        failed = {
            p.name: json.loads(p.read_text()) for p in sorted((compiler.state / "failed").glob("*"))
        }
        out = {"current": compiler.current(), "deployments": rows, "failed": failed}
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
