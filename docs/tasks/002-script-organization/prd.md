# 002 Script organization: product requirements

Reviewed against: none

## Answer

Give each command in `scripts/` one main block.
Share code in support modules so maintainers can change a check or option in one place.

## Problem

- `verified` at 325b884. The demo check imports the LeRobot check and supplies its simulator globals (`scripts/checks/check_yam_demos.py:16,124–126`).
- `verified` at 325b884. The Mimic check imports the demo check for input data (`scripts/checks/check_yam_mimic.py:19`).
- `verified` at 325b884. The benchmark imports the overlay check (`scripts/checks/check_yam_benchmark.py:54`). The overlay check tests `__name__` four times (`scripts/checks/check_yam_overlays.py:176,209,216,222`).
- `verified` at 325b884. Replay and generation define the same frame trimming options (`scripts/replay_data.py:112–115`, `scripts/mimic/generate_dataset.py:88–91`).
- `inferred` from these imports and definitions. A maintainer must check several commands before changing shared behavior.

## Goal

Users can run the same commands after the refactor.
A maintainer can reuse a check without loading another check command.

## Requirements

After PR #100 merges and the task design is approved, start implementation.
Use the 21 Python commands in `scripts/` at 325b884 in PR #100 as the reference.
A check command is a command in `scripts/checks/`.
A support module is a Python file in `scripts/` that defines no command.

- R1. Keep the paths, help, options, defaults and exit statuses of the reference commands. Include hidden options and replay's `--write-golden --help` form.
- R2. Give each command one module-level `if __name__ == "__main__"` block, called the main block. Give support modules no main block. On import, run no command from a support module.
- R3. Share capture validation, replay export validation, demo inputs and the per-step frame observer. Supply no simulator imports by changing another module's globals. Load no check command from another check command in the same process.
- R4. Share output directory validation across the nine YAM checks that accept `--output-dir`. Before launch, reject existing directories and paths inside the golden directory.
- R5. In `scripts/checks/`, keep imports at module scope. Keep `check_common` independent of `pxr`, `torch` and `simscale`. After simulator launch, load the modules that need a running simulator. On failure after launch, close the app with a nonzero status. On success, close it with zero.
- R6. Keep the production revision pinned to `2daf695eba9ef1acfecf78ce163b55fe9bef2729` for golden runs. In a checkout with matching production code, run current check commands with their support modules and demo inputs. Load the project's production modules only from the pinned archive. If production code differs, refuse publication. Apply this refusal before launch and during publication. For golden runs, this rule determines the exit status in R1.
- R7. Define the shared frame trimming and appearance options once for replay and Mimic generation. Keep each command's distinct help text.
- R8. Keep all ten baseline checks and their existing repeat behavior. Reject missing renders, stale captures and pose mismatches.

R7 covers these options.

- `--discard_first_n_frames` and `--discard_last_n_frames`
- `--enable_domain_randomization`, `--hdris_path` and `--materials_path`
- `--enable_material_replacement` and `--disable_material_replacement`
- `--enable_material_properties` and `--disable_material_properties`

## Out of scope

- Changes to simulator behavior, datasets, saved golden values or robot settings.
- Changes to how production replay and Mimic commands start when checks load them.
- Splitting files solely to shorten them.

## Acceptance criteria

| ID | Criterion | Check |
| --- | --- | --- |
| T1 | At each original path, help output matches R1 for both ordinary and replay golden help under equivalent paths and environments. | command |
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
| T15 | In a checkout matching the R6 revision, golden runs resolve their support modules and demo inputs. | command |
| T16 | Golden runs load production modules from the pinned archive even when live modules are present. | command |
| T17 | A production difference before launch prevents the golden subprocess from starting. | command |
| T18 | A production change during publication leaves the previous golden files intact. | command |
| T19 | Both commands use one definition for each option in R7. | command |
| T20 | All ten baseline checks succeed. | command |
| T21 | In repeat mode, nine checks compare both runs and the benchmark requires two successful runs. | command |
| T22 | A step without a required camera render fails the check. | command |
| T23 | A capture with the wrong render time fails the check. | command |
| T24 | A mismatch in recorded position, quaternion or yaw at capture fails the overlay check. | command |
| T25 | On check failure after launch, the app receives a nonzero close status. | command |
| T26 | Importing `check_common` loads none of `pxr`, `torch` or `simscale`. | command |
| T27 | No check command injects simulator imports into another module's globals. | command |
| T28 | A camera frame counter that fails to advance during a required render fails the check. | command |
