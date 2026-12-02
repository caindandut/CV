# Review session — 2026-12-02 (v262 delta)

## Baseline and result

- Live `main` was checked immediately before preparing the update and remained at commit `63b31bf4b6d85c8b74c6dd416eba5c4eb7a65a9a` (dataset v261).
- v261 verified baseline: 1,322 accepted clean images; 25 pending; 3,678 remaining. Splits: train 1,023, validation 231, locked test 68.
- This session accepted **1** newly reviewed clean image. Delta result: **1,323 accepted**, **25 pending**, **3,677 remaining**; train 1,023, validation 232, test locked at 68.
- No pending image was promoted. No test image, ID, or lock record was modified.

## Accepted image

[“Vân Anh Iced Tea by night 30-12-2025 E36.jpg”](https://commons.wikimedia.org/wiki/File:V%C3%A2n_Anh_Iced_Tea_by_night_30-12-2025_E36.jpg), Kennyhoang29863, Wikimedia Commons, CC BY-SA 4.0. The file page and location metadata support Tú Mỡ Street, Hanoi, Vietnam. The 4080 × 3060 original (SHA-256 `233360ebdaaa2b3d54a93bc39029b199bee078b2b6faa137909b4e1721c513d7`) was downscaled to 1280 × 960 and recompressed at JPEG quality 90, without cropping or perspective change. Dataset derivative SHA-256: `334f1083978ff9cc467e640913cc8d6e08a4e127b3fde488dfe4e8e3e4fc86d7`.

Full-frame visual review supports three labels: two class 0 motorcycles and one class 1 seated rider wearing a helmet. The rider and occupied motorcycle have separate boxes. A parked motorcycle is also labeled. A red-jacketed person seated on a stool is a pedestrian and excluded; distant traffic is too blurred for reliable boxes. The label and overlay hashes are recorded in `dataset_v262_delta/manifest_delta.json`; the overlay is included as review evidence. This source and any further images from its series are assigned to validation.

New delta box counts: class 0: 2; class 1: 1; class 2: 0. These are counts for this one image only, not a reconciliation of prior totals.

## Candidate dispositions

Five source candidates were considered: one accepted (the Hanoi night image above); three excluded because the actual crop/occlusion prevents clean, exhaustive motorcycle/rider annotation (Wolkenkratzer, “Vietnam, Hanoi, Motorradfahrerin.jpg,” CC BY-SA 4.0; Vinnie Cartabiano, “-i---i- (26295300908).jpg,” CC BY 2.0; and Vinnie Cartabiano, “-i---i- (28679296457).jpg,” CC BY 2.0); one Minsk motorcycle image was skipped because its pHash already matches an image in v236. The candidate accepted here is absent by source/title from the v261 manifest; its pHash `a9ae4b7d348a6455` has nearest distance 18 among the v261 pHashes checked. Candidate images were visually inspected before disposition.

## Snapshot and known limitations

`dataset_v262_delta/` is a durable additive snapshot overlay on the exact v261 parent, with image, YOLO label, review overlay, manifest delta, source metadata, attribution, and delta statistics. The parent dataset was not rewritten. The full parent class-box totals remain unresolved and are retained only as historical values; only the new delta counts above are verified. The v261 README/statistics and prior aggregate box-count discrepancy documented in `review_session_2026-12-02.md` are not repaired by this image addition.

The 25 pending DataSet2 entries remain pending. User permission covers the DataSet2 videos as previously recorded; this Commons source has its own CC BY-SA 4.0 terms. No license claim is made for the user-provided video.
