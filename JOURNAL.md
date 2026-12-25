# Journal

Hand-over log between working sessions. Rules for writing it are in `AGENTS.md`.

## Current state

| Field | Value |
|---|---|
| Phase | Planning complete, implementation not started |
| Active milestone | M1 — Foundation and simulator |
| Next task | `docs/plans/lineguard-cv/task-01.md` |
| Code in repository | None |
| Blocking items | None |

## Log

### 2026-12-25 — Project definition and planning

**Done**
- Requirements specification written: `docs/requirements.md` (FR-01 to FR-16, NFR-01 to NFR-10, QT-01 to QT-04).
- Design written: `docs/plans/2026-12-25-lineguard-cv-design.md` (architecture, algorithms, decisions D-001 to D-022, acceptance criteria per milestone, risks).
- Implementation plan written: `docs/plans/lineguard-cv/overview.md`, with detailed task files for M1.
- Repository conventions written: `AGENTS.md`, `CLAUDE.md`, this journal, `.gitignore`, `.python-version`.

**Verification evidence**
- `uv pip compile` for Python 3.12 and 3.13 on macOS arm64 resolves the full dependency set:
  torch 2.11.0, torchvision 0.26.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.23.2,
  opencv-python-headless 5.1.0.95, numpy 2.5.5, scipy 1.18.1, pydantic 2.14.4,
  asyncua 3.0.1, fastapi 0.168.5, scikit-learn 1.10.0. Nothing was installed.
- MVTec AD licence confirmed as CC BY-NC-SA 4.0 on the MVTec dataset page.

**Decisions**
- D-001 to D-022, recorded in the design doc.
- An independent review of the first design draft found seven blocking gaps (fail-safe holes in the PLC interface, an ambiguous threshold protocol, contradictory audit criteria, requirements without acceptance criteria). All were fixed in the design and requirements before any code was written; the main change is that the PLC, not the vision station, owns the fail-safe rule "no result means reject".
- Detailed task files for M2 to M7 are deliberately not written yet. Each is written at the
  start of its milestone, after a spike against the installed library versions
  (OpenCV 5, asyncua 3 and the current torch ONNX exporter are major versions whose
  behaviour must be checked first).

**Open questions**
- Per-category image counts of MVTec AD are not assumed anywhere; the loader reports them
  when the dataset is first scanned (M3).

**Next step**
- M1 task 01.
