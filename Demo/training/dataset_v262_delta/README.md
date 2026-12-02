# Dataset v262 incremental delta

This is a one-image additive overlay on the verified `dataset_v261` baseline at parent commit `63b31bf4b6d85c8b74c6dd416eba5c4eb7a65a9a`. It is not a full dataset export and does not replace or copy the parent snapshot. Apply this delta to that exact parent to reproduce the recorded accepted-image counts.

- New accepted clean image: 1 (validation)
- After applying delta: 1,323 accepted clean images; 25 pending; 3,677 remaining to the 5,000 goal
- Accepted split counts: train 1,023; validation 232; locked test 68
- Test split: unchanged; no test IDs or files are modified
- New boxes: class 0 motorcycle 2; class 1 seated rider wearing helmet 1; class 2 seated rider without helmet 0
- Existing aggregate class-box totals were not recalculated because the parent records disagree; see the dated review report.

The new source group is assigned wholly to validation. Keep any additional images from the same source series in validation to prevent split leakage. Pending items are not counted as accepted.

Contents: `val/images/` contains the downscaled source derivative; `val/labels/` contains YOLO labels; `review_evidence/` contains the full-frame checked overlay; `manifest_delta.json` and `source_metadata/` contain image, source, review, license, and hash records. See `ATTRIBUTION.md` for required attribution and modification notice.
