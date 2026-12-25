# Decision log

Decisions D-001 to D-022 were taken during design and are recorded, with their reasons and
rejected alternatives, in section 5 of
[the design doc](plans/2026-12-25-lineguard-cv-design.md). That table is frozen once the
design is approved.

Every later decision is appended below. A decision that replaces an earlier one names it.

## Template

```
## D-0NN — Title
Date: YYYY-MM-DD · Milestone: Mx · Replaces: D-0NN or none

Context: what forced a decision.
Decision: what was chosen.
Alternatives: what was rejected and why.
Consequences: what changes in code, tests, requirements or acceptance gates.
```

## Log

## D-023 — One compact plan file per milestone from M2 on
Date: 2026-12-26 · Milestone: M2 · Replaces: none

Context: the M1 task files contain full test code. Executing them showed that the code in
the plan and the code in the repository immediately become two versions of the same thing.
Decision: from M2 on, each milestone has one file, `docs/plans/lineguard-cv/mN.md`, with the
spike result, the interfaces and a table of what each task must test. Test code lives only
in `tests/`.
Alternatives: keep writing `task-NN.md` files with code; rejected as duplicated content.
Consequences: the task numbers and their order in the plan overview do not change.

## D-024 — Second design review: audit scope, line bundle, two-phase handshake
Date: 2026-12-26 · Milestone: M2 · Replaces: details of D-007, D-013, D-015

Context: a second independent review of the design found three contradictions: whether
undelivered OK parts are audited, which bundle runs on the line, and what the PLC rejects
after the vision heartbeat stops.
Decision:
- Undelivered parts are audited whatever their result, and a record is written once, when
  the part is closed.
- The line bundle is built and calibrated on in-line crops; offline models are for
  evaluation only.
- The gate rule stays the only safety rule: no OK latched in time means reject. The
  heartbeat alarm informs the operator.
- `ResultSeq` becomes a two-phase counter (odd while writing), because a single increment
  cannot reveal a write that is still in progress.
- The PLC refuses an OK that arrives after the deadline.

Alternatives: relying on the OPC UA server to apply a multi-node write atomically; rejected
because this project should not depend on an implementation detail of one server.
Consequences: design sections 3.3, 4.2, 4.5, 4.7, 4.9 and the M3 and M5 criteria changed.
