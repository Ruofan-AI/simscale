# pstack

The pstack folder is the `installPath` of `pstack@cursor-plugins` in `~/.claude/plugins/installed_plugins.json`. The repo's `.claude/settings.json` enables pstack for this repo.

## Setup

- When `installed_plugins.json` has no pstack entry, ask the human to install pstack. When its pstack entries name more than one `installPath`, ask which one to use.
- Read `docs/harness/claude-code.md` in the pstack folder once per session. It maps the Cursor names in pstack files to Claude Code.
- To use the skill `<name>`, read `skills/<name>/SKILL.md` in the pstack folder.
- To use the playbook `<name>`, read `skills/poteto-mode/playbooks/<name>.md` in the pstack folder. Write `<name>` in kebab case, such as `opening-a-pr`.

## worker.md

- When a brief tells a subagent to read `skills/poteto-mode/worker.md`, state in it that `AGENTS.md` and `docs/agents/` override that file. `worker.md` lets a brief override it only when the brief says so in words.

## The panel

- The panel is the set of adversaries that the `interrogate` skill runs. The `interrogate reviewers` line in `~/.claude/rules/pstack-models.md` sets its models.
- The `interrogate` skill asks each adversary only for findings that the output of a command proves. Its verify step keeps only those. Step 2 of "Steps for each gate document" in `docs/agents/workflow.md` also accepts three kinds of findings that quoted lines prove. Ask each adversary for those findings too. In the verify step, keep such a finding when each quoted line matches its document and the lines prove it.

## Skills for each job

For each job in this table, use the pstack skill or playbook that its row names. You can also use other skills that fit the job. They can come from pstack or from another plugin.

| Job | Use |
| --- | --- |
| Before you write `prd.md` | Steps 1 to 4 of the `sharpen` skill, for the task whose `prd.md` you will write. Skip the skill's prompt rewrite. |
| Write `design.md` | The `architect` skill. |
| Do a work item or a chore | The playbook that fits the change, such as `feature`, `bug-fix`, `refactoring`, or `perf-issue`. |
| Write a document, a commit message, or a PR body | The `technical-writing` skill and the `unslop` skill. |
| Open a PR | The `opening-a-pr` playbook. When `installed_plugins.json` has no `cursor-team-kit` entry, skip its `/deslop` step. |
| Report or act on a performance number that you measured | The `benchmark-checklist` skill. |
