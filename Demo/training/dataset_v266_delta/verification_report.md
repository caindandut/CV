# Verification report — dataset_v266_delta

**Status:** Review-only snapshot; no image added. The 5,000-image goal is not complete.  
**Parent main head:** `51dbf2237dce5982fa02e00ecdd3612601240d5e` (v265).  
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

Pending items do not count. No image, label, or split assignment changed.

## Candidate review

Seven additional Commons candidate frames were checked. The HCMC family photo (page ID 530296, CC BY-SA 2.5) is visually labelable, but the exact source already has a prior acquisition-review record in `Demo/training/record_external_batch42.py`. It was therefore not added or counted again; its inclusion in the current clean-image tally was not recalculated during this audit.

Three other candidate files were exact source/perceptual duplicates of accepted images (Hamming distance 0) and were skipped. Three frames were excluded because the family riders overlap heavily or the people are lying/reclining on parked mopeds rather than seated/driving riders. Details and source links are in `candidate_audit.json`.

The duplicate scan used 2,484 existing source-hash records and a pHash cutoff of 6. For the repeated HCMC family source, page identity took precedence: the full-original pHash minimum was 18, but a prior crop/source record with the same Commons page ID was present. This is why source-ID checking is retained alongside pHash.

## Integrity and limitations

- Accepted count stays at 1,322; 25 pending DataSet2 items stay pending.
- Split counts remain train 1,023, validation 231, locked test 68.
- Historical aggregate class-box totals remain unreconciled and are carried forward without recalculation.
- No claim of 5,000 accepted clean images or completion is made.
