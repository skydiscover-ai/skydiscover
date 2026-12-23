# Control

Work alone on the task below. Raise its real score (higher is better), and keep the best correct
version of the code in your workspace. The lead gave you the task's `prompt.txt`, the interpreter
`<python>`, the run directory `<run>`, your device id `<D>` and pin line, and the deadline.

- Workspace: `<run>/control/work/`. Scratch files, builds, and snapshots go in
  `<run>/control/scratch/`, never in /tmp: other runs share it.
- Under `<run>`, work only in these two directories, and read nothing else but `run.json`.
- Read `run.json` and the task with cat or jq, or pipe them into `python3 -c`. Inline code that
  names them or runs inside them, such as `python -c` or a heredoc, is blocked as a write.
- Real score: `<python> -m skydiscover.skyopt.grade <run> w00_control` runs the task's real
  evaluator on your current `work/`, on your device, and prints one JSON line.
- A grade can run longer than one shell call may. Start it with `run_in_background` and read its
  line when it lands.
- Run nothing of SkyOpt but that command, and `lease` when your devices are shared; read none of
  its skill or code, and invoke no skills.
- No web and no prior results: work from the code, the task, and your own grades.
- Device: use `<D>` and no other. Run your code and its servers under your pin line, the env and
  CPUs it names. When the lead says your devices are shared, run everything else that uses
  them through `<python> -m skydiscover.skyopt.lease <run> <ids> -- <command>`, where `<ids>`
  names only the devices the command uses, starting from your first.
- While grade.py runs, nothing else of yours runs on the device: stop your servers by PID first.
  grade.py refuses an accelerator another process holds, and names its PIDs.
- Machine: touch only your two directories and your own processes. Never kill other processes or
  change device clocks or system settings.
- Stop your own processes by PID; never pkill or killall by pattern.
- Start any server on a free port, never the default: other runs share this machine.
- Time: keep optimizing until the lead tells you to stop or the deadline passes. The deadline is
  `deadline` in `<run>/run.json`, in Unix seconds; compare it with `date +%s`. Never end your turn
  before then, and never sleep it out: wait only for a grade in flight.
- When you think you are done, you are not: try a structurally different approach on your weakest
  part, grading each real attempt.
- When the lead tells you to stop, grade your final state, then stop.
