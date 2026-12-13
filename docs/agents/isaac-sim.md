# Isaac Sim

## Install

- Install Isaac Sim only with `uv`, from `pyproject.toml` and `uv.lock`.
- In `pyproject.toml`, allow only Python 3.12. Isaac Sim needs it.
- Add the NVIDIA index, `https://pypi.nvidia.com`, to `pyproject.toml`. Mark it `explicit`.
- In `[tool.uv.sources]`, map these packages to the NVIDIA index:
  - each `isaacsim-extscache-*` package. PyPI has only a source package for it. The wheel is on the NVIDIA index.
  - each package whose pinned version PyPI lacks, such as `opencv-python-headless-noffmpeg`
- List each of these packages in `dependencies` too. `uv` applies an index only to direct dependencies.
- Never use the `unsafe-best-match` index strategy.
- Isaac Sim starts only after the human accepts the NVIDIA EULA in their own environment. When it is not accepted, ask the human to accept it. Never accept it for anyone, and never commit the acceptance.

## Code

- Run each process that uses Isaac Sim with the Python of the project environment. A scenario run is one example.
- To check how an Isaac Sim, Kit, or OpenUSD API behaves, run code in that environment. These APIs change between releases.
- Import no module from the `isaacsim/extsDeprecated` folder.

## Type checks

- Pyright cannot find the modules of Kit and its extensions, even when `extraPaths` lists their folders.
- Keep a script that links the Python packages of Kit and its extensions into one folder. The script skips `extsDeprecated`.
- Put that folder inside `.venv` at the repo root, and add it to Pyright's `extraPaths`. Run the script after each `uv sync`.
- When NVIDIA's code or stub has a missing or wrong type, add a fix to that script. When a fix finds the type already correct, the script fails. Then delete that fix.
- When an Isaac Sim API has a partially unknown type, pass the object to a `Protocol` parameter. Never use `cast`, because Pyright does not check it.

## Isaac Sim checks

- An Isaac Sim check is a pytest test with the `isaac_sim` marker. It steps and renders the simulation, then asserts the results. It also asserts that the viewport rendered at least one frame per step.
- Use Isaac Sim checks to test the code that imports Isaac Sim modules, and each asset that Isaac Sim loads. Assert the units and the up axis of each asset.
- Before each commit that changes such code, asset, asset build, or Isaac Sim check, run the Isaac Sim checks.
- When an acceptance criterion needs Isaac Sim, make its command run an Isaac Sim check.
- Configure pytest to deselect each Isaac Sim check unless the run selects the `isaac_sim` marker.
- Name each Isaac Sim check file `test_isaac_sim_<name>.py`. Pytest imports each file that it collects, and runs its decorators, before it applies `-m` or starts a fixture. So in that file and in `tests/conftest.py`, import these modules only inside a test or a fixture:
  - each Isaac Sim or Kit module except `pxr`. Before Isaac Sim starts, `omni`, `carb`, and `usdrt` do not exist, and importing `isaacsim` loads Kit.
  - each module whose import loads one of them, directly or through another module
- In a test, start Isaac Sim only through one session-scoped pytest fixture. The fixture does these steps:
  - Before it starts Isaac Sim, it removes pytest's arguments from `sys.argv`. Otherwise Kit crashes on them.
  - It turns off Kit's structured log. Otherwise Kit sends telemetry to NVIDIA, and a run with no network waits for timeouts.
  - After the session ends, it closes Isaac Sim with pytest's exit status. Otherwise a failed test can exit 0.
- Block network access for each Isaac Sim check, because Kit looks up NVIDIA hosts even with its telemetry off.
- Run each Isaac Sim check on a GPU that the locked Isaac Sim version supports.
- With the output of each Isaac Sim check, give the Isaac Sim version and the GPU model.
