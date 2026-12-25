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

## D-025 — Recall threshold at the midpoint of the gap
Date: 2026-12-26 · Milestone: M3 · Replaces: detail of D-007

Context: the design asked for the highest threshold that meets the recall target on the
calibration half. That value is the score of the weakest required defect itself. On the
synthetic category, where good and defective scores are perfectly separated (AUROC 1.0),
it gave a recall of 0.90 to 0.97 on the evaluation half: any defect slightly weaker than
the weakest calibration defect was missed although the gap to the good parts was wide.
Decision: place the threshold midway between the last required defect and the next lower
calibration score. The decisions on the calibration data are unchanged.
Alternatives: subtract a fixed margin; rejected because it needs one more tuned constant.
Consequences: chosen on synthetic data, before any result on MVTec AD had been seen.

## D-026 — A dataset must prove where it comes from
Date: 2026-12-26 · Milestone: M3 · Replaces: none

Context: the first evaluation run labelled synthetic images as MVTec AD, because the folder
had been generated before the marker file existed and "no marker" was read as "MVTec".
Decision: a report is only written when the folder carries the synthetic marker or the
MVTec AD readme. Otherwise the evaluation stops with an error.
Alternatives: a command line flag for the source; rejected because a wrong flag gives a
wrong label again.
Consequences: synthetic categories generated before this change must be generated again.

## D-027 — An acknowledgement means "latched"
Date: 2026-12-26 · Milestone: M5 · Replaces: detail of design section 4.7

Context: the design said in one place that the PLC sets `AckSeq` when it has latched a
result, and in another that it also does so for a result that matches no part.
Decision: only a latched result is acknowledged. A late OK or an unmatched result gets no
acknowledgement, so the vision station audits it as undelivered.
Alternatives: acknowledge every received result; rejected because the audit log would then
claim a delivery for a part that the PLC rejected.
Consequences: a refused result costs the client the acknowledgement timeout (200 ms), which
is far below the part spacing.

## D-028 — Dependencies for the PLC link and the status API
Date: 2026-12-26 · Milestone: M5 · Replaces: none

Decision: `asyncua` in the group `plc`; `fastapi` and `uvicorn` in the group `api`;
`httpx` in `dev`, because FastAPI's test client needs it. Metrics are written as Prometheus
text by a short function instead of adding `prometheus-client`.
Reasons: D-013 and D-016. asyncua is LGPL-3.0 and is used as an unmodified library.
Consequences: the core install still runs the line without a PLC and without the API.

## D-029 — Verdicts are matched to ground truth by trigger time
Date: 2026-12-26 · Milestone: M5 · Replaces: none

Context: the vision station numbers the parts it has triggered. After one missed part its
numbers and the simulator's differ by one, and a comparison by number would blame every
later part.
Decision: run reports match by trigger time within the PLC's matching window, exactly as
the PLC does. `part_id` stays the station's own number in results and audit records.
