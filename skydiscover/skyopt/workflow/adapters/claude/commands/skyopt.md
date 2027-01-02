---
description: >
  Optimize an existing codebase against its own trusted evaluator with a fleet of coding agents
  that build cheap yardsticks, climb them, and confirm every gain with real grades.
argument-hint: <task directory to optimize, or resume <run>>
---

This file is a thin entry point. The workflow lives at the plugin root, three directories above
this file's `commands/` directory, beside `roles/`, `references/`, and `hooks/`.

1. Read `${CLAUDE_PLUGIN_ROOT}/SKILL.md`: the lead workflow, its rules, and its references.
2. Follow it as the lead, with the user's request as the task to optimize:

$ARGUMENTS
