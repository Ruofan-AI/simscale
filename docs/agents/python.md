# Python

## Code and tests

- Write each record as a frozen dataclass. Put the value checks that `AGENTS.md` asks for in `__post_init__`. Raise `ValueError` for a bad value.
- In a pytest test, use `tmp_path` as the temporary folder.

## Scripts that edit Markdown files

- Give the script the git blob id of each file before and after its edits. Compute each id with `git hash-object --no-filters`. Use `none` for a file that does not exist.
- When a file already has its after id, the script skips it.
- Otherwise, when a file has its before id, the script edits it. After the edit, when the file does not have its after id, the script fails.
- Otherwise, the script fails.

## Tools

- Keep the settings of each Python tool in `pyproject.toml` at the repo root. Add no other config file, such as `pyrightconfig.json`.
- In `pyproject.toml`:
  - For Ruff and Pyright, set no `include` or `exclude` list, or any other setting that changes which files they check.
  - List each tool that you start with `uv run` as a development dependency.
- Commit `uv.lock`.
- Run each `uv` command from the repo root of the checkout that holds your change. Otherwise, Ruff and pytest can leave files unchecked.

## Checks before each commit

- Run Pyright and the Ruff linter. When the repo has a test without the `isaac_sim` marker, also run pytest.
- Run each check through `uv run` with its `--locked` option. Without it, `uv run` can update an out-of-date `uv.lock` and report no error.
- Set Pyright's `--project` option to the repo root. Put no other file or folder on a check's command line. Without `--project`, Pyright can use a `pyrightconfig.json` from a folder above the repo.
- Each tool skips some files. Check what these runs cover. Ruff and Pyright must check each tracked Python file. Pytest must run each tracked test without the `isaac_sim` marker, except a skip that the human confirmed.
  - Ruff's `--show-files` option lists the files that it would check, without checking them.
  - Pyright finds only files whose names end in `.py` or `.pyi`. End the name of each Python file in `.py` or `.pyi`. Pyright's `--verbose` option lists the patterns and folders that it skips, such as `**/.*` for names that start with a dot.
  - Name each test file `test_<name>.py`, and put it directly in the `tests` folder at the repo root. Write each test as a module-level function whose name starts with `test_`. Pytest's `-v` option lists each test result.
