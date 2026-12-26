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

## D-030 — Sharpness is normalised by brightness, limits come from a sweep
Date: 2026-12-26 · Milestone: M5 · Replaces: detail of design section 4.8

Context: the first robustness sweep showed that Laplacian variance falls with the square of
the lighting gain: at gain 0.7 it was at 0.49 of its nominal value, the same as for a blur
of sigma 0.5. A failing lamp would have raised a focus alarm.
Decision: sharpness is the Laplacian variance divided by the squared mean gray level. The
default limits are 0.8 to 1.2 for brightness and 0.4 to 2.0 for sharpness. The sharpness
limit lies between the last acceptable and the first unacceptable blur level on MVTec AD
`metal_nut` (about 0.47 and 0.13).
Consequences: the limits are per product. `lineguard robustness` measures them for a bundle;
for `metal_nut` with ResNet-18 the usable gain ends below 1.1, tighter than the default.

## D-031 — Belt parts are resampled like the dataset images
Date: 2026-12-26 · Milestone: M5 · Replaces: none

Context: in a run without any drift, the monitoring reported that the scores of good parts
had moved. It was right. Dataset images are rendered at 288 px and scaled to the 272 px of
the belt, but generated belt parts were rendered at 272 px directly. They were sharper than
everything the model had learned from (17 of 34 windows below p 0.01).
Decision: generated belt parts are rendered at the dataset size and scaled in the same way.
After the change 0 of 20 windows were below p 0.01.
Consequences: the drift scenarios include one without drift as a control. The same effect
is expected on a real line when training images and line images take different paths.

## D-032 — Image quality reference comes from the bundle
Date: 2026-12-26 · Milestone: M5 · Replaces: detail of design section 4.8

Context: the first window after every start was the reference for brightness and sharpness.
A station restarted with a dim lamp would have called the dim image normal.
Decision: `bundle.json` stores brightness and sharpness of the good validation parts next to
their scores, and the monitoring compares with them from the first window on. The NOK rate
is still learned from the first window with inspected parts, because it belongs to the
process and not to the model.
Consequences: bundles built before this change are refused and must be built again.

## D-033 — A score that is not a number is an inspection error
Date: 2026-12-26 · Milestone: M5 · Replaces: none

Context: a review showed that a NaN score compared as "below the threshold" and was
published as OK, the one mistake a fail-safe station must not make.
Decision: a score that is not finite is published as UNINSPECTED with the reason
`inspection_error`.
Consequences: none for normal parts; no image is known to cause such a score.

## D-034 — Corrections to the evaluation after a review
Date: 2026-12-26 · Milestone: M5 · Replaces: detail of D-030, QT-02 (interval method)

An independent review of code and reports found the following. All reports were generated
again after the corrections.

- The robustness sweep blurred images that already contained sensor noise. A real lens
  blurs before the sensor adds noise. The sweep removed the noise, understated the sharpness
  the monitoring would see, and overstated the damage. The drift now acts in the simulator.
- Belt runs with dataset images drew from the whole test set. They now show the evaluation
  half only, so no part has influenced the threshold.
- Intervals of recall and false-reject rate are exact (Clopper-Pearson) instead of
  bootstrapped. The bootstrap gives zero width when every part is judged correctly.
- INT8 and FP32 are compared at the best thread count of each, and all settings are timed in
  turns. The earlier comparison used a thread count that is slow for FP32.
- The critical PSI limit is the larger of 0.25 and the 99% quantile of the noise for the
  given sample sizes. With 40 reference scores, 0.25 is often exceeded by chance.
- The detector is validated on scenes with other belts and parts than in training.
- Trigger to acknowledgement is measured per part; the sum of two p95 values is no bound.

Consequence for D-030: the lower sharpness limit is now 0.6 instead of 0.4. On `metal_nut`
with ResNet-18, sharpness 0.68 (sigma 0.75) is acceptable and 0.50 (sigma 1.0) is not. On
synthetic parts the change lies between 0.70 and 0.57.

## D-035 — Input size as an option of the bundle
Date: 2026-12-26 · Milestone: M8 · Replaces: the fixed 224 x 224 input of the design doc, section 4.2
Accepted by the owner on 2026-12-26, after the implementation.

Context: the second real part, `screw`, reproduces the published AUROC at the published input
size, yet at the threshold for 99% recall about half of the good parts are rejected. A short
trial pointed to the input size: at 224, one patch covers 32 x 32 pixels of the original image,
and the defects are small.
Decision:
- `lineguard build --input-size N` sets the input size (multiple of 32). The bundle already
  stores its preprocessing, and the runtime now follows it instead of insisting on 224. The
  resize before the centre crop and the smoothing of the anomaly map scale with the size.
- 224 stays the default and the only size for the comparison with the paper. The tolerance
  of QT-03, written for `metal_nut`, is applied to `screw` as well.
- `--max-bank N` limits the number of memory bank entries. The number of patches grows with
  the square of the input size, and with a fixed coreset ratio the time of the
  nearest-neighbour search would grow with its fourth power.
- Images smaller than the network input are enlarged with linear interpolation. Reduction
  still uses area averaging, so nothing changes at 224.
- `lineguard input-size` measures accuracy and latency for several sizes, on belt crops and
  on the original images, because the simulated camera shows a part with 256 pixels only.
Not adopted: turning each part to a standard pose before inspection. The trial gave mixed
results, and it adds a step that can fail on the line.
Consequences: the sizes are compared on the test set, so the best row of the report is
optimistic. The report therefore also gives the result of the whole procedure: size and
threshold chosen on one half of the test set, judged on the other half.
Existing bundles stay valid.
Result: on `screw` a larger input improves the ranking for both backbones and both image
sources. On belt crops the false-reject rate stays high at every size; the original images do
better at 320 and 384, which points to the camera resolution as the next limit. On `metal_nut` there is no clear effect. The default stays 224.
WideResNet-50-2 above 224 exceeds the 150 ms of NFR-02 on the reference laptop.

## D-036 — Camera resolution as a property of the line
Date: 2026-12-26 · Milestone: M9 · Replaces: none

Context: the input size study (D-035) suggested the camera resolution as the next limit on
`screw`, because the original images did better than crops with 256 pixels per part. That
comparison changes more than the resolution, so it does not prove it.
Decision:
- `scale_camera` and `configs/line.camera2x.yaml` describe the same line with more pixels:
  every length in pixels grows, belt speed in m/s, timing and field of view stay.
- `lineguard build --config LINE` builds the bundle for that line. The bundle stores the side of
  its part images, and a line that cuts out another size refuses it. The default of 256 is
  not stored, so the hashes of existing bundles do not change.
- `lineguard camera-study` compares 256, 384 and 512 pixels per part with the backbones, input
  sizes, splits and seed of D-035.
- Rule, written before the full study: more pixels count as better only where the paired
  interval of the AUROC or of the false-positive rate at 95% recall, on the same parts,
  excludes zero. The reference line changes only if that holds for both backbones.
  A result without clear differences is reported as such.
- Up to twice the resolution. At three times, rendering a frame alone takes 25 to 28 ms of
  the 33 ms between frames, so a live run would measure the simulator.
Known before the study: a trial with ResNet-18 on the same images gave no clear difference.
Limits: noise per pixel stays equal and there is no motion blur, both in favour of the better
camera.
Result: the rule is not met. On `screw` 1 of 12 comparisons is clear, on `metal_nut` none, about
what chance alone gives with 24 uncorrected intervals per part. The reference line keeps 256
pixels per part. Not covered by the rule and examined only afterwards: with input size and
threshold chosen on one half, more pixels lower the false-reject rate on `screw` for both
backbones by 14 to 24 percentage points at a similar recall. That justifies the option, not a
new default. The statement in the README that the camera comes before a bigger model is withdrawn.

## D-037 — 200 random splits instead of 5
Date: 2026-12-26 · Milestone: M9 · Replaces: detail of QT-01 and QT-02 (number of splits)

Context: the mean over 5 random halvings of the test set still depended on the draw. For
`screw`, ResNet-18 with 512 pixels per part, 5 splits gave a false-reject rate of 14.3% and 200
splits 34.8%. For the original images the README had published 15.2%; 200 splits give 37.2%. The headline table
for `metal_nut` changes as well: false rejects 18.8% instead of 29.1% for ResNet-18, 6.9% instead
of 1.8% for WideResNet-50-2.
Decision: every figure at a deployed threshold is the mean over 200 splits, with the range of
the middle 80%. The first split still sets the threshold of a bundle.
Alternatives: more parts would be better, but the dataset has no more.
Consequences: anomaly evaluations repeated; input size and camera studies computed again from
their stored scores, the measured times are unchanged. More splits remove the luck of the draw,
not the uncertainty of a small test set: the exact intervals of the first split stay in the
reports.
