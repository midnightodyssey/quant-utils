---
name: verify
description: Verify your own change in quant-utils, offline. Use after editing code, tests, notebooks or packaging here, before claiming it is done or opening a PR. Gives pass/fail per step - import check, tests, smoke run, public API and pins, public-repo check, diff read.
---

# Verify

Run from the root of the checkout you changed (Git Bash on Windows), after your **last** edit. An edit after a step makes that step stale: rerun it.

Offline, on seeded synthetic data: no market-data call, no `.env*` file.

## 0. Interpreter

Shell state may not carry between tool calls, so start each command that uses `$PY` with this line. It takes this checkout's `.venv`, else the main checkout's:

```
MAIN="$(git worktree list --porcelain | sed -n '1s/^worktree //p')"; for PY in "$PWD/.venv/Scripts/python.exe" "$PWD/.venv/bin/python" "$MAIN/.venv/Scripts/python.exe" "$MAIN/.venv/bin/python"; do [ -x "$PY" ] && break; done; export PY PYTHONPATH="$PWD/src"
```

`PYTHONPATH` makes this tree win over the venv's editable install of another checkout. Prove it:

```
"$PY" -c "import sys, pathlib, quant_utils; got = pathlib.Path(quant_utils.__file__).resolve(); print(sys.version.split()[0], got); sys.exit(pathlib.Path('src').resolve() not in got.parents)"
```

Pass: exit 0 and a path inside this checkout. No venv at either place, or your change edits dependencies in `pyproject.toml`: create `.venv` in this checkout and `pip install -e ".[dev]"` into it, leaving a shared venv as it is.

## 1. Tests

The repo's gate is the whole suite, which takes seconds:

```
"$PY" -m pytest -q -rs
```

Pass: exit 0 and no `SKIPPED` lines (the pairs cross-checks skip without `statsmodels`: NOT RUN). A change in behaviour needs a test that fails without it.

## 2. Smoke run

```
"$PY" .claude/skills/verify/smoke_api.py
```

Pass: last line `SMOKE OK`, exit 0. It checks every `__all__` name, version agreement, one textbook option price and one hand-computed backtest. If your change moves one of those numbers on purpose, redo the arithmetic by hand, update the script, and report the value change.

Notebooks have no automated run. If you changed a name or behaviour that `notebooks/` uses (`grep -rn <name> notebooks`), report them as NOT RUN.

## Lint (optional, not a gate)

The repo configures no linter or type checker, and CI runs only the tests. For a cheap error check, limit ruff to syntax errors and pyflakes on the files you changed:

```
FILES="$( (git diff --name-only --diff-filter=d origin/main -- '*.py'; git ls-files -o --exclude-standard -- '*.py') | sort -u)"; [ -z "$FILES" ] || ruff check --isolated --select E4,E7,E9,F --target-version py310 $FILES
```

Pass: exit 0. No `ruff` on PATH: NOT RUN. Leave existing files in their current format; a format or full-rule run rewrites lines you did not change.

## 3. Public API and pins

Private projects pin this library by git tag. Read `git diff origin/main -- src pyproject.toml` for a **breaking** change: a public name or module removed or renamed; a signature or default changed; a number that comes out different for the same input; a higher Python or dependency floor. Put each one at the top of your report, naming it, even when intended.

A release bumps `version` in `pyproject.toml`, `__version__`, and adds a `CHANGELOG.md` section; step 2 checks that the three agree. A behaviour change is written up there with old and new values. Tags and publishing belong to the owner.

This package never imports from the private repos that depend on it, and holds no broker or live-runner code (`AGENTS.md`).

## 4. Public-repo check

This repo is public. `git add` new files, then:

```
git diff origin/main | grep -nE '^\+.*([A-Za-z]:[\\/]+(Users|Code)|/c/(Users|Code)/|/home/[a-z]|PRIVATE KEY-{5}|AKIA[0-9A-Z]{16}|DU?[0-9]{7})'
```

Pass: no output (grep exits 1). Judge any hit. The pattern cannot know names, hosts, account details or private-repo internals: read the diff and `git log origin/main..HEAD --format=%B` for those yourself. Committed notebooks carry outputs, so check those too.

## 5. Read your diff

`git status --short` and `git diff origin/main`.

Pass: every changed line is intended; code still runs on Python 3.10; new money and rate values you introduce are `Decimal` where they stay outside the float engine.

## 6. Report

One line per step: `PASS`, `FAIL` or `NOT RUN`, the exact command, and the real last line of its output. Failures, gaps and breaking changes go first. Name the Python version from step 0: the floor is 3.10, so behaviour on 3.10 is NOT RUN locally unless you ran it there; CI runs it on the PR.
