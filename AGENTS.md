# Agent notes (quant-utils)

Public shared quant primitives. Private trading systems depend on this package;
this package must **never** depend on private repos.

## Scope

- Own: backtest engine, risk metrics, sizing, indicators, Black–Scholes,
  momentum strategies, pairs cointegration, market-making simulator, demos.
- Do **not** add: broker adapters, live runners, account credentials, ops
  host config, research ledgers, or anything that assumes a funded account.

## Dependency rule

`trading-strategies` (and other private repos) → `quant-utils` only.
Never import `framework.*`, runners, or private research packages from here.

## Pull requests

1. Prefer small, reviewable PRs with `pytest -q` green.
2. After `main` moves, update the PR branch (`gh pr update-branch` / the
   `update-open-prs-from-main` workflow) before marking ready.
3. Use the PR template checklist.

## Releases

Bump the version in `pyproject.toml` and `__version__` in
`src/quant_utils/__init__.py`, and add a `CHANGELOG.md` section. The owner then
tags `vX.Y.Z` and pushes the tag so private repos can pin deliberately (see
`trading-strategies` `requirements.txt`).

## Secrets

Never commit `.env`, API keys, IBKR/Databento credentials, or account IDs.
Synthetic/sample data only in this repo.

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues, via the `gh` CLI. This repo is public, so keep private details out of issues and PRs. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created only when a term or decision gets settled. See `docs/agents/domain.md`.
