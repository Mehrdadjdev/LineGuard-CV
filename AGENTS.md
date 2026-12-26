# AGENTS.md

Instructions for any coding agent (and any human contributor) working in this repository.

## What this project is

LineGuard-CV is an in-line visual inspection station built in software: a simulated
conveyor feeds a real-time pipeline that detects and tracks parts, inspects each one with
an unsupervised anomaly model (PatchCore, implemented here), sends OK / NOK to a mock PLC
over OPC UA, monitors its own health and keeps an audit trail.

## Read these first, in this order

1. `JOURNAL.md` — the "Current state" block says where the work stands and what is next.
2. `docs/plans/lineguard-cv/overview.md` — milestones, task index, acceptance criteria.
3. `docs/plans/2026-12-25-lineguard-cv-design.md` — architecture and decisions D-001 to D-022.
4. `docs/requirements.md` — requirement IDs (FR, NFR, QT) that everything traces to.
5. `docs/DECISIONS.md` — decisions taken after the design was approved.

## Working protocol

- One milestone at a time, one task at a time, in the order of the task index.
- Before starting a milestone: run a short spike against the installed library versions,
  then write its plan file `docs/plans/lineguard-cv/mN.md` (decision D-023).
- Each task: write the failing test, run it and see it fail, implement the minimum, run the
  tests, then run `make check`.
- A task is done only when its acceptance criteria are checked and `make check` exits 0.
  Report the actual command output; never report a result that was not run.
- At milestone exit: generate the reports, update `JOURNAL.md`, the README roadmap and the
  task statuses in the plan overview.
- A change to scope, an interface in the design doc, or a numeric gate needs an entry in
  `docs/DECISIONS.md` and the owner's agreement before the code changes.

## Commands

Available from the end of milestone M1 (task 01 creates them).

| Command | Purpose |
|---|---|
| `make setup` | Create the environment with `uv sync --all-groups` |
| `make lint` | `ruff check` and `ruff format --check` |
| `make type` | `mypy src` |
| `make test` | Default test run (no network, no datasets, no pretrained weights) |
| `make check` | Lint, type check and tests; the gate for every task |
| `make readme` | Write `README.md` from `tools/readme.template.md` and the reports |
| `make demo` | Generate parts, build the bundle, write `artifacts/demo.mp4` |
| `uv run lineguard --help` | CLI entry point |

## Repository layout

```
configs/            YAML line configurations
data/               datasets, generated or downloaded (gitignored)
artifacts/          bundles, simulation runs, audit logs (gitignored)
docs/requirements.md, docs/DECISIONS.md
docs/plans/         design doc and implementation plan
docs/reports/       generated benchmark and evaluation reports (committed)
src/lineguard/      config, data, simulator, detection, tracking, anomaly, export,
                    runtime, pipeline, plc, audit, monitoring, api, cli
tests/              mirrors src/lineguard
tools/              README template and its generator
docker/             edge container
notes/              owner's private notes (gitignored)
```

## Engineering rules

**Code**
- Python 3.12, type hints on every public function, `mypy` clean, `ruff` clean.
- Small modules with one responsibility. Frozen dataclasses or Pydantic models for data
  that crosses a module boundary.
- `runtime`, `pipeline`, `tracking`, `plc`, `audit`, `monitoring` and `api` must not import
  torch. The edge runtime depends on ONNX Runtime, NumPy and OpenCV only.
- Configuration only through the Pydantic schemas in `lineguard.config`; unknown keys are
  errors. No magic numbers in code that belong in configuration.

**Determinism**
- All randomness comes from `numpy.random.Generator` objects seeded from configuration.
  No global seeds, no `random` module, no unseeded generators.
- Logic never reads the wall clock directly; it takes a clock object. Tests use the
  simulated clock.

**Tests**
- Test first. Tests are deterministic and need no network, no dataset download and no
  pretrained weights. Tests that need those carry the `weights` or `mvtec` marker and are
  excluded from the default run.
- Coverage of at least 85% for packages finished in a milestone.

**Data and media**
- Never commit anything under `data/` or `artifacts/`.
- MVTec AD is CC BY-NC-SA 4.0: never commit MVTec images or media derived from them.
  Committed GIFs and figures use synthetic parts only.

**Honesty of results**
- Every number in the README comes from a file in `docs/reports/` that a documented
  command regenerates. Edit `tools/readme.template.md`, never `README.md`, then run
  `make readme`. Reports are never edited by hand.
- Results on synthetic parts are labelled synthetic. Simulated components (camera, belt,
  PLC, reject gate) are called simulated wherever they are described.
- If a result is unfavourable (for example INT8 is not faster), report it as measured.

**Dependencies**
- Keep them lean. Adding a dependency needs a line in `docs/DECISIONS.md` with the reason.
- An optional dependency group is added to `pyproject.toml` in the milestone that first
  needs it.

## Git

- Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`), one
  logical change per commit, imperative subject under 72 characters.
- Commit messages and pull request text contain no tool or AI attribution lines.
- Work on a short-lived branch per milestone (`feat/m1-...`) and commit after each completed
  task. When the milestone's acceptance checks pass, fast-forward `main` and push it.
  Do not force-push, open pull requests or change repository settings without an explicit
  request from the owner.

## Journal

`JOURNAL.md` is the hand-over between sessions. At the end of every working session:

1. Update the "Current state" block in place.
2. Add an entry at the top of the log: date, milestone and tasks touched, what was done,
   verification evidence (commands and their results), decisions (with `D-` IDs), open
   questions, next step.

Keep entries factual and short. Do not record personal information about the owner.
