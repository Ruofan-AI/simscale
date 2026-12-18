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
The publication rules apply to write requests after argument parsing. A help request never starts publication.

Use a shared lock on the golden directory throughout each comparison with saved outputs.
For publication, hold an exclusive lock from before the first production comparison through publication or rollback.
An existing `.pending` directory marks an unfinished update.
After acquiring either lock, check for `.pending` in the golden directory.
If it exists, exit nonzero before comparing saved outputs or starting a golden worker.
Leave the golden files and the contents of `.pending` intact on refusal.

- In the parent process that handles `--write-golden`, import no project production modules.
- In the worker and its children, load project production modules only from the pinned archive.
- Use the current check commands, support modules and demo inputs.
- If production code differs before launch, preserve the previous files and exit nonzero without starting the worker.
- If production code differs when the worker finishes, refuse publication and exit nonzero.
- After the worker succeeds, check every expected file against the R8 array rules before replacing any golden file.
- Before replacement, check every destination. Allow missing files and writable regular files only.
- Reject symbolic links, other file types, files without write bits and files that deny write access.
- If any destination fails validation, leave all golden files unchanged and exit nonzero.
- Before the first replacement, create `.pending` and back up each existing destination there.
- If a replacement fails, roll back any completed replacements.
- After all replacements, compare production code again. If it differs, roll back the replacements.
- If publication fails, exit nonzero. On rollback, restore previous files and remove newly created files.
- If rollback fails, keep `.pending` with the remaining backups and report its location.
- Unless rollback fails, attempt to remove the current update's `.pending` directory before releasing the lock.
- If removal fails, release the lock and exit nonzero. If the final production comparison succeeded, keep the published outputs.
- Exit zero only after publishing every expected output and passing the final comparison.

For T34 and T42, use a temporary checkout with no pending update and no file system errors.
Use valid destinations and a successful worker with valid outputs.
Require matching production code at each R6 comparison.

### Shared options for R7

`verified` at 8f1e6d2. Both commands use these options (`scripts/replay_data.py:112–127`, `scripts/mimic/generate_dataset.py:88–103`).
The last four switches already share a definition in `simscale/configs/appearance.py:6–22`.

- `--discard_first_n_frames` and `--discard_last_n_frames`
- `--enable_domain_randomization`, `--hdris_path` and `--materials_path`
- `--enable_material_replacement` and `--disable_material_replacement`
- `--enable_material_properties` and `--disable_material_properties`

### Output and camera checks for R8

The nine checks that accept `--output-dir` have four modes.
In normal mode, compare the run with the saved golden files.
With `--repeat`, compare two independent runs with each other.
In both modes, require identical keys, shapes, data types and array bytes in each expected file.
With `--output-dir`, write and validate the outputs without comparing them with saved files.
With `--write-golden`, publish the outputs under R6.
For the benchmark, require two successful runs in repeat mode without comparing timing results.

Apply these array rules in all four modes.
Reject missing or unreadable expected outputs, including malformed NPZ and HDF5 files.
Reject any nonfinite floating-point or complex array value, even when both files contain identical bytes.
Apply these checks to saved files used for comparison too.

Require a new render for each required camera or viewport on each step.
For each frame counter in the reference, require an increase over the previous value.
One exception applies when the policy episode terminates or truncates.
On that step, require a positive camera counter after reset, even if the previous value was higher.

Require exactly three cameras in the policy check.
On every step, require a nonblack RGB observation of shape `(1, 64, 64, 3)` from each policy camera.
For overlays and the instrumented benchmark, require exactly three cameras including `top_camera`.

For the viewport check, require exactly three viewports in top, left wrist and right wrist order.
On every step, check the camera paths against `CAMERAS` in the reference `scripts/checks/check_yam_viewports.py`.
Require a USD camera at each of those paths on every step.

Check saved captures for overlays, the standalone benchmark command and the instrumented benchmark.
Require a PNG in RGB mode with a width and height of 64 pixels each.
Reject an all-black capture even when its pixels match the live image.
For overlays, compare the image at save and the decoded PNG with the live top camera pixels at capture.
For the instrumented benchmark, compare the decoded PNG with the top camera pixels at the end of warmup.
Require exact RGB equality in each comparison.

For overlays, require exactly 50 entries in the `episodes` list in `manifest.json`.
Require each entry's `episode_index` and `seed` to equal its zero-based position in the list.
Match each `image` to the corresponding saved path, from `top_camera/episode_000.png` through `top_camera/episode_049.png` in order.

For the instrumented benchmark, request one warmup step followed by two timed steps.
Check that the environment completes exactly three steps in total.

### LeRobot and demo replay for R3 and R8

The two replay commands in this section and its criteria are `check_yam_lerobot.py` and `check_yam_demos.py`.
Apply these requirements in all four modes. Exit nonzero on any validation failure.
For LeRobot only, require the input recording to match Git blob `51ff33cc01f18611939bf5f74e061a9d4b9c8a86` before replay or golden worker launch.
For each LeRobot run, use those verified bytes for the source actions, replay and any golden worker.

Use the actions from source episodes 0, 1 and 2 in order.
Require exactly one replay step per source action, with recording active at each step.
Require the action sent to each step to equal the corresponding source action exactly.

Require exactly three cameras. Request images 64 pixels wide and 48 pixels high.
Reject an all-black RGB observation from any camera on any replay step.
For each image feature, check both `video_info` and `info`.
Require the height, width and channel count to match the feature shape exactly.
Require each video frame rate to equal the dataset frame rate in frames per second.

Require the exported episode count and total frame count to match the source episodes and their action counts.
Use the export metadata's `data_path` and `chunks_size` to determine the expected Parquet paths for those episodes.
Require exactly that set of `.parquet` files under the export's `data/` directory.
In each episode table, require one row per source action.
Require each `episode_index` to equal the zero-based episode number.
Require `frame_index` to start at zero and increase by one per row in each episode.
Require exactly one `action` column and one `observation.state` column.
Each of these two columns must contain 14 `float32` values per row.

Match the 14 exported positions to the live joints by name, using each name exactly once.
Allow any column order for this comparison. Preserve the exported order for the R8 array comparisons.
For every frame, require exact equality with the positions measured immediately before the corresponding replay step.
Use radians for arm joints and meters for finger joints.

When the demo command collects each export, require exactly three features with `dtype` equal to `video`.
Use `video_path` and `chunks_size` to determine the expected MP4 paths for every video feature and episode.
Require exactly that set of `.mp4` files under the export root.
Reject any empty file in the demo export.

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
| T18 | With a working file system, a difference at the final R6 comparison restores the previous golden files and causes a nonzero exit. | command |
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
| T34 | Under the R6 test conditions, publication creates missing files and replaces existing files with the worker's outputs, then exits zero. | command |
| T35 | The overlay check rejects any pixel difference at save even when the render time and frame counter are correct. | command |
| T36 | The overlay check rejects any decoded PNG pixel difference from the live capture. | command |
| T37 | The instrumented benchmark rejects any decoded PNG pixel difference from the warmup snapshot. | command |
| T38 | Each of the nine checks exits zero when both repeat runs succeed and their arrays match, even if saved values differ. | command |
| T39 | With valid inputs and `--output-dir`, each of the nine checks writes the expected outputs without comparing them with saved values. | command |
| T40 | A production difference when the worker finishes causes a nonzero exit without replacing any golden files. | command |
| T41 | Each invalid destination in R6 causes a nonzero exit without changing any golden file, even when the worker succeeds. | command |
| T42 | Under the R6 test conditions, a production edit made and undone between replacements leaves all worker outputs published with exit status zero. | command |
| T43 | Each R8 check of a saved capture rejects all-black images, even when pixel comparisons would succeed. | command |
| T44 | Each R8 check of a saved capture rejects the wrong format, color mode or dimensions. | command |
| T45 | On every step, including terminal and truncated steps, the policy check rejects all-black images and images with the wrong R8 shape. | command |
| T46 | In each of the four modes, a violation of the R8 array rules causes a nonzero exit without changing any golden file. | command |
| T47 | If a worker succeeds with an output that violates the R8 array rules, publication fails before the first replacement. | command |
| T48 | If a later replacement fails and rollback succeeds, the command restores every original file and exits nonzero. | command |
| T49 | Successful rollback removes all newly created golden files after either a failed replacement or a final production difference. | command |
| T50 | A failed rollback causes a nonzero exit, keeps `.pending` with the remaining backups and reports its location. | command |
| T51 | During a normal comparison, another reader can compare saved outputs while a writer must wait. | command |
| T52 | From the first production comparison through publication or rollback, competing golden comparisons and writes wait for the writer to release its lock. | command |
| T53 | With an unfinished update, normal mode exits nonzero before comparison and preserves the golden files and `.pending` contents. | command |
| T54 | With an unfinished update, a golden write exits nonzero before worker launch and preserves the golden files and `.pending` contents. | command |
| T55 | LeRobot and demo replay each request the R8 replay resolution. | command |
| T56 | LeRobot and demo replay each reject any camera count other than three. | command |
| T57 | Both replay commands reject an all-black observation on any step, even when all three frame counters advance. | command |
| T58 | Both replay commands reject any mismatch in dimensions, channel count or frame rate in either R8 video metadata record. | command |
| T59 | Both replay commands reject missing, duplicate or unknown joint names. | command |
| T60 | With `--output-dir`, both replay commands accept correctly reordered position columns with matching names and values. | command |
| T61 | Both replay commands exit nonzero for any exported position that differs from its live R8 value, including with `--output-dir`. | command |
| T62 | Before the first replacement, `.pending` exists and contains a backup of every existing destination. | command |
| T63 | After successful publication, failure before replacement or successful rollback, the writer removes its own `.pending` before unlocking if the file system permits removal. | command |
| T64 | After a failed rollback, subsequent comparisons and writes fail as specified in T53 and T54 until recovery clears `.pending`. | command |
| T65 | The policy check rejects any camera count other than three. | command |
| T66 | LeRobot rejects a recording that differs from the R8 blob before replay or golden worker launch. | command |
| T67 | Both replay commands reject any step outside an active recording. | command |
| T68 | Both replay commands reject any difference between the action sent to a step and its source action. | command |
| T69 | Both replay commands reject missing or extra replay steps. | command |
| T70 | Both replay commands reject missing or unexpected Parquet files under the R8 data directory. | command |
| T71 | Both replay commands reject incorrect episode or frame totals in the export metadata. | command |
| T72 | Both replay commands reject any episode table with the wrong row count or incorrect episode or frame indices. | command |
| T73 | Both replay commands reject missing or duplicate `action` or `observation.state` columns. | command |
| T74 | Both replay commands reject an incorrect R8 width or data type in `action` or `observation.state`. | command |
| T75 | Demo export collection rejects any video feature count other than three. | command |
| T76 | Demo export collection rejects missing or unexpected MP4 files for any episode or video feature. | command |
| T77 | Demo export collection rejects any empty export file, including a file outside the MP4 set. | command |
| T78 | If `.pending` removal fails after the final comparison succeeds, the writer keeps the published outputs, releases the lock and exits nonzero. | command |
| T79 | While `.pending` remains after failed removal, comparisons and writes fail as specified in T53 and T54. | command |
| T80 | If the original recording changes after verification, LeRobot still reads source actions from the verified bytes and replays those bytes. | command |
| T81 | If the original recording changes after verification, the LeRobot golden worker receives the verified bytes. | command |
| T82 | The overlay check and the instrumented benchmark reject any camera count other than three. | command |
| T83 | With three cameras, the overlay check and the instrumented benchmark reject a missing `top_camera`. | command |
| T84 | The viewport check rejects any viewport count other than three. | command |
| T85 | The viewport check rejects a wrong camera path on any step, including swapped wrist cameras with advancing frame counters. | command |
| T86 | The viewport check rejects a missing USD camera even when the viewport reports the correct path and its frame counter advances. | command |
| T87 | The overlay check rejects an incorrect manifest entry count, episode index, seed or image path, even when pixels and poses match. | command |
| T88 | The instrumented benchmark requests the R8 warmup and timed step counts and rejects any total other than three environment steps. | command |
