# Verification report — dataset_v267_delta

**Status:** Review-only snapshot; no image or label added. The 5,000-image goal is not complete.  
**Parent main head:** `1913e9c571a5ff162911b16f4aac6e973875b080`.  
**Review date:** 2026-12-02.

## Counts

| Measure | Before | Added | After |
|---|---:|---:|---:|
| Accepted clean images | 1,322 | 0 | 1,322 |
| Pending review | 25 | 0 | 25 |
| Remaining to 5,000 | 3,678 | — | 3,678 |
| Train | 1,023 | 0 | 1,023 |
| Validation | 231 | 0 | 231 |
| Locked test | 68 | 0 | 68 |

Pending images do not count. No image, label, or split assignment changed.

## Candidate review

Thirteen Commons files were visually screened. Ten matched an existing source or fell within the project pHash duplicate threshold of 6. Three failed labelability: the frame showed only a helmeted head without a motorcycle, a foreground rider with the motorcycle out of frame and only a tiny distant bike, or a parking row with many inseparable scooters. Candidate titles, page links, pHash distances, and dispositions are recorded in `candidate_audit.json`.

A parked white scooter matched v237 at distance 0; the Minsk and Hà Giang photos matched v236 and v235 at distance 0. Other near-duplicate distances were 3–5. The two Vinnie Cartabiano files were checked against existing records at distances 3 and 4; no source or label was added. The exact-source/duplicate policy prevailed even when a candidate could otherwise be boxed.

## Integrity and limitations

- Accepted count is carried forward from the live `progress_5000.json`; this review does not rebuild every historical image/label artifact.
- The 25 pending items remain pending and are not counted.
- The locked test split remains 68 images; no test ID changed.
- Historical cumulative class-box totals remain unresolved and were not recalculated.
- No claim of 5,000 accepted clean images or completion is made.
