# Review session — 2026-12-02

## Verified baseline

- Repository head checked before this report: `672b6fe7dc80bdac4927f77917f6de1bee7598e2` (dataset v261).
- Accepted clean images: **1,322**; pending in the snapshot: **25**; remaining to 5,000: **3,678**.
- Split counts: train 1,023; validation 231; locked test 68.
- Newly accepted in this review session: **0**. The 25 pending snapshot rows were not cleared or counted.
- No new dataset snapshot was created because no new image/label pair passed review.

## Source candidates visually reviewed

1. [Ho Chi Minh City, Vietnam, Heavy traffic.jpg](https://commons.wikimedia.org/wiki/File:Ho_Chi_Minh_City,_Vietnam,_Heavy_traffic.jpg) — Vyacheslav Argenberg, CC BY 4.0, 3,984 × 2,656. The photo is a tight side view: riders and helmets are prominent, but motorcycle bodies are mostly cropped or occluded. **Excluded from admission** because clean motorcycle boxes are not supportable. The reviewed original had SHA-256 `3c9f817a5f00cb75c1ec3fbc122fea306b19bea41a021bd1d08a4eda5df630ac`.

2. [HANOI STREET VIETNAM FEB 2012 (6940936953).jpg](https://commons.wikimedia.org/wiki/File:HANOI_STREET_VIETNAM_FEB_2012_(6940936953).jpg) — calflier001, CC BY-SA 2.0, page ID 28884029, 3,648 × 2,736. Vietnam context is supported by the Commons Hà Trung Street/Hanoi categorization and visible street signage. Dense traffic leaves numerous distant or overlapping people and motorcycles; a full, consistent pass over vehicle, seated-rider, and helmet boxes was not established. **Deferred outside the snapshot; not counted.**

3. [Hanoi old quarter (7354080248).jpg](https://commons.wikimedia.org/wiki/File:Hanoi_old_quarter_(7354080248).jpg) — Francisco Anzola, CC BY 2.0, page ID 32182818, 4,416 × 3,312. Commons records Hanoi coordinates and location. The intersection has many partly occluded and edge-cropped subjects, so an exhaustive clean annotation was not established. **Deferred outside the snapshot; not counted.**

4. [Hanoi street scene — motorbikes (22522817795).jpg](https://commons.wikimedia.org/wiki/File:Hanoi_street_scene-_%2822522817795%29.jpg) — already present in v245 (`Hanoi_street_commuters_leopard_polkadot_manual_v245.png`). **Recognized as an existing source; not counted again.**

Candidate dispositions: 0 accepted, 1 excluded for labelability, 2 deferred outside the snapshot, 1 already represented in the dataset.

## Reconciliation items

- `dataset_v261/README.md` still identifies itself as v210 and reports 1,118 images, while v261 statistics, manifest split counts, and progress report 1,322. The parent snapshot was left unchanged.
- The class-instance totals disagree: `statistics.json` totals 2,488 / 1,496 / 656 for classes 0 / 1 / 2; `progress_5000.json` totals 2,531 / 1,529 / 658; manifest `labels` arrays (including recorded label changes) total 1,933 / 1,062 / 583 across accepted splits. The v261 verifier checks image counts, splits, test lock, image hashes, and box validity, but does not reconcile these aggregate box totals. No class totals were changed here.
- The local clone is on a separate `work` branch at `f8bdf49`; its v165 image files are LFS pointer text. `git fetch origin main` failed because the configured proxy could not connect. Consequently, the current snapshot's 25 DataSet2 pending images were not visually reviewed in this session.

Counts remain at v261's verified image totals; no pending item was promoted and the 68 test IDs remain locked.
