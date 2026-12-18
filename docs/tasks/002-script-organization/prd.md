# 002 Script organization: product requirements

Reviewed against: none

## Answer

Give each command in `scripts/` one main block.
Share code in support modules so maintainers can change a check or option in one place.

## Problem

- `verified` at 8f1e6d2. The demo check imports the LeRobot check and supplies its simulator globals (`scripts/checks/check_yam_demos.py:16,124–126`).
- `verified` at 8f1e6d2. The Mimic check imports the demo check for input data (`scripts/checks/check_yam_mimic.py:19`).
- `verified` at 8f1e6d2. Mimic imports live production code before it handles `--write-golden` (`scripts/checks/check_yam_mimic.py:20,175–177`).
- `verified` at 8f1e6d2. The benchmark imports the overlay check (`scripts/checks/check_yam_benchmark.py:54`). The overlay check tests `__name__` four times (`scripts/checks/check_yam_overlays.py:176,209,216,222`).
- `verified` at 8f1e6d2. Replay and Mimic generation each define five of the same options (`scripts/replay_data.py:112–127`, `scripts/mimic/generate_dataset.py:88–103`).
- `inferred` from these imports and definitions. A maintainer must check several commands before changing shared behavior.

## Goal

Users can run the same commands after the refactor.
A maintainer can reuse a check without loading another check command.

## Requirements

Use the merged revision `8f1e6d2d6d7bda829a343d7e8283f4ec3fe75be5` as the reference.
A check command is a command in `scripts/checks/`.
A support module is a Python file in `scripts/` that defines no command.

`verified` at 8f1e6d2. The baseline runner lists ten checks (`scripts/checks/run_yam_baseline.py:24–31`).
These commands count the 21 Python commands and the nine checks with `--output-dir`, respectively (`scripts/checks/check_common.py:154–158`).

```sh
git grep -l 'if __name__' 8f1e6d2 -- 'scripts/*.py' | wc -l
git grep -l 'check_common.add_check_args' 8f1e6d2 -- 'scripts/checks/*.py' | wc -l
```

- R1. Keep the paths, help, options, defaults and exit statuses of the reference commands. Include hidden options and replay's `--write-golden --help` form.
- R2. Give each command one module-level `if __name__ == "__main__"` block, called the main block. Give support modules no main block. On import, run no command from a support module.
- R3. Share capture validation, replay export validation, demo inputs and the per-step frame observer. Supply no simulator imports by changing another module's globals. Load no check command from another check command in the same process.
- R4. Share output directory validation across the nine YAM checks that accept `--output-dir`. Before launch, reject existing directories and paths inside the golden directory.
- R5. In `scripts/checks/`, keep imports at module scope. Keep `check_common` independent of `pxr`, `torch` and `simscale`. After simulator launch, load the modules that need a running simulator. On failure after launch, close the app with a nonzero status. On success, close it with zero.
- R6. For `--write-golden`, use the current checks with the pinned production code as specified below.
- R7. Define the shared frame trimming and appearance options once for replay and Mimic generation. Reuse the four material switches. Keep each command's distinct help text.
- R8. Keep all ten baseline checks. Preserve their output comparisons, repeat behavior and camera checks as specified below.

### Golden files for R6

Keep the production revision pinned to `2daf695eba9ef1acfecf78ce163b55fe9bef2729`.
For the production comparison, check `simscale/` and `scripts/` except `scripts/checks/`.
Use the same comparison as the reference (`scripts/checks/check_common.py:232–242`).
Apply R1 under the same production code conditions.

- In the parent process that handles `--write-golden`, import no project production modules.
- In the worker and its children, load project production modules only from the pinned archive.
- Use the current check commands, support modules and demo inputs.
- If production code differs before launch, preserve the previous files and exit nonzero without starting the worker.
- If production code differs when the worker finishes, refuse publication and exit nonzero.
- If production code changes during publication, restore the previous files and exit nonzero.
- If production code still matches and the check succeeds, publish all expected golden files and exit zero.

### Shared options for R7

`verified` at 8f1e6d2. Both commands use these options (`scripts/replay_data.py:112–127`, `scripts/mimic/generate_dataset.py:88–103`).
The last four switches already share a definition in `simscale/configs/appearance.py:6–22`.

- `--discard_first_n_frames` and `--discard_last_n_frames`
- `--enable_domain_randomization`, `--hdris_path` and `--materials_path`
- `--enable_material_replacement` and `--disable_material_replacement`
- `--enable_material_properties` and `--disable_material_properties`

### Output and camera checks for R8

The nine checks that accept `--output-dir` have two comparison modes.
In normal mode, compare the run with the saved golden files.
With `--repeat`, compare two independent runs with each other.
In both modes, require identical keys, shapes, data types and array bytes in each expected file.
With `--output-dir`, write the outputs without comparing them.
For the benchmark, require two successful runs in repeat mode without comparing timing results.

Require a new render for each required camera or viewport on each step.
For each frame counter in the reference, require an increase over the previous value.
One exception applies when the policy episode terminates or truncates.
On that step, require a positive camera counter after reset, even if the previous value was higher.

For overlays, compare the image at save and the decoded PNG with the live top camera pixels at capture.
For the instrumented benchmark, compare the decoded PNG with the top camera pixels at the end of warmup.
Require exact RGB equality in each comparison.

## Out of scope

- Changes to simulator behavior, datasets, tracked golden values or robot settings.
- Changes to how production replay and Mimic commands start when checks load them.
- Splitting files solely to shorten them.

## Acceptance criteria

| ID | Criterion | Check |
| --- | --- | --- |
| T1 | At each original path, help matches the reference under equivalent paths and environments, including replay's `--write-golden --help`. | command |
| T2 | The parsed arguments for public and hidden options match R1, including defaults. | command |
| T3 | Exit statuses match R1 for success, argument errors, existing directories and subprocess failures. | command |
| T4 | The main block count is one per command and zero per support module. | command |
| T5 | Importing a support module starts no command. | command |
| T6 | No check command loads another check command in its process. | command |
| T7 | Each shared operation in R3 and R4 has one implementation used by all its callers. | command |
| T8 | Each of the nine checks accepts a new output directory outside the golden directory. | command |
| T9 | Each of the nine checks rejects an existing output directory before launch. | command |
| T10 | Each of the nine checks rejects an output path inside the golden directory before launch. | command |
| T11 | Each import in `scripts/checks/` is at module scope. | command |
| T12 | Each check command loads modules that require a running simulator only after launch. | command |
| T13 | On import failure after launch, the app receives a nonzero close status. | command |
| T14 | On success, the app receives a zero close status. | command |
| T15 | With production code matching R6, golden workers resolve the current support modules and demo inputs. | command |
| T16 | Golden workers and their children load project production modules only from the pinned archive, even when live modules are available. | command |
| T17 | A production difference before launch prevents worker startup and leaves the golden files unchanged on nonzero exit. | command |
| T18 | A production change during publication causes a nonzero exit with the previous golden files intact. | command |
| T19 | Both commands use one definition for each option in R7. | command |
| T20 | All ten baseline checks succeed. | command |
| T21 | For each of the nine checks, repeat mode exits nonzero on any R8 array difference between the two runs. | command |
| T22 | A step without a required camera or viewport render fails the check. | command |
| T23 | The overlay check rejects any difference between the top camera render time and simulation time at capture, in seconds. | command |
| T24 | The overlay check requires exact equality with live poses at capture for position in meters, unitless quaternion components and yaw in radians. | command |
| T25 | On check failure after launch, the app receives a nonzero close status. | command |
| T26 | Importing `check_common` loads none of `pxr`, `torch` or `simscale`. | command |
| T27 | No check command injects simulator imports into another module's globals. | command |
| T28 | Outside the R8 policy reset exception, a frame counter that stays constant or decreases fails the check. | command |
| T29 | On a terminal or truncated policy step, any positive frame counter passes the counter check, including a reset from 50 to 1. | command |
| T30 | On a terminal or truncated policy step, a nonpositive frame counter fails the check. | command |
| T31 | In normal mode, each of the nine checks exits nonzero on any R8 array difference from the saved golden files. | command |
| T32 | Benchmark repeat mode exits zero exactly when two runs succeed, regardless of timing differences. | command |
| T33 | The `--write-golden` parent process imports no project production modules, including during Mimic startup. | command |
| T34 | In a temporary checkout matching R6, a successful golden run writes every expected file with the worker's output and exits zero. | command |
| T35 | The overlay check rejects any pixel difference at save even when the render time and frame counter are correct. | command |
| T36 | The overlay check rejects any decoded PNG pixel difference from the live capture. | command |
| T37 | The instrumented benchmark rejects any decoded PNG pixel difference from the warmup snapshot. | command |
| T38 | Each of the nine checks exits zero when both repeat runs succeed and their arrays match, even if saved values differ. | command |
| T39 | With valid inputs and `--output-dir`, each of the nine checks writes the expected outputs without comparing them with saved values. | command |
| T40 | A production difference when the worker finishes causes a nonzero exit without replacing any golden files. | command |
