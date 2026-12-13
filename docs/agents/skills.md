# Skills

- Give each skill scenarios. A scenario is an input and the measurable properties that the skill's output must have.
- Run each scenario at least three times, each time in a new scenario run.
- Start each scenario run as a new process in a folder outside every checkout of this repo. Give it only the skill with its scripts, the input, and the line `Follow only this brief.`
- After each change to a skill, run all its scenarios. Open the PR of a skill change only when each run passes. In the PR body, give the number of runs that passed and the number that ran.
- Put each step of a skill that needs no judgment in a script that exits 0 only on success. In the skill text, keep only judgment and when to run each script.
