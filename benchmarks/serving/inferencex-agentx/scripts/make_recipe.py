"""make_recipe.py <harness points dir> <config dir> <shape>:<conc> ...: write recipe/ and points/.

Example: python3 scripts/make_recipe.py $HARNESS/points config hicache:64
"""

import json
import sys
from pathlib import Path

points, config, pairs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
engine = json.loads((config / "task.json").read_text())["engine"]
grader_flags = (engine["model_flag"].lstrip("-"), engine["name_flag"].lstrip("-"), "host", "port")
(config / "recipe").mkdir(exist_ok=True)
(config / "points").mkdir(exist_ok=True)
for pair in pairs:
    shape, conc = pair.split(":")
    spec = json.loads((points / f"c{conc}" / "server.json").read_text())
    argv, args = spec["argv"], {}  # the tokens before the first flag are the grader's
    flags = [i for i, tok in enumerate(argv) if tok.startswith("--")]
    for i, end in zip(flags, flags[1:] + [len(argv)]):
        values = argv[i + 1 : end]  # a flag's values run up to the next flag
        args[argv[i][2:]] = values[0] if len(values) == 1 else values or True
    for key in grader_flags:  # the grader sets these
        args.pop(key, None)
    env = {**spec["env"], "HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub"}
    recipe = config / "recipe" / f"{shape}.json"
    if not recipe.exists():  # the first point of a shape defines its recipe
        recipe.write_text(json.dumps({"args": args, "env": env}, indent=1) + "\n")
    bench = (points / f"c{conc}" / "bench.env").read_text().splitlines()
    skip = ("export AGENTIC_OUTPUT_DIR=", "export RESULT_DIR=", "export AIPERF_SERVER_URL=")
    keep = [line for line in bench if not line.startswith(skip)]  # agentx.sh sets these per run
    (config / "points" / f"c{conc}.env").write_text("\n".join(keep) + "\n")
    print(f"{pair}: recipe/{shape}.json, points/c{conc}.env")
