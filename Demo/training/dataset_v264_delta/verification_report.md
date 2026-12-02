# Verification report — dataset_v264_delta

**Status:** 1 new individually reviewed clean image accepted; this does not complete the 5,000-image goal.  
**Parent main head:** `c6afa2412671ecbed7bf917871d35d49c79e29bc` (v263).  
**Snapshot date:** 2026-12-02.

## Counts

| Measure | Before | Added | After |
|---|---:|---:|---:|
| Accepted clean images | 1,321 | 1 | 1,322 |
| Pending review | 25 | 0 | 25 |
| Remaining to 5,000 | 3,679 | — | 3,678 |
| Train | 1,022 | 1 | 1,023 |
| Validation | 231 | 0 | 231 |
| Locked test | 68 | 0 | 68 |

The accepted image adds 2 class-0 motorcycle boxes and 3 class-1 helmeted seated-rider boxes. It adds no class-2 boxes. Pending and excluded images do not count toward the goal.

## Image review and provenance

The accepted image is Wolfgang Weber's “Motorbike In Hcmc (239273231).jpeg,” Wikimedia Commons file page 75820233, licensed CC BY 3.0. The metadata file records the source URL, author, license, attribution, source SHA-1/SHA-256 and derivative SHA-256. The image was resized from 2048×1196 to 1280×748; YOLO boxes are stored separately. Three other inspected candidates were excluded for overlap/crowding or blur/rotation. The accepted photo has a clear foreground cargo motorcycle and helmeted rider. A left-side motorcycle and two helmeted seated riders are individually boxed; a farther-left clipped figure is excluded as ambiguous, and pedestrians are not labeled.

## Duplicate and split checks

The accepted Commons page ID is absent from the parent source rows checked. The closest perceptual-hash match among 2,484 parent hash records has Hamming distance 18; the duplicate cutoff is 6. The accepted image is assigned to train. No test IDs changed; the locked test count remains 68.

## Annotation checks

All 5 YOLO rows were parsed as class IDs 0–2 with normalized centers, widths and heights in [0,1]. Reconstructed box edges remain within the image. The annotation overlay is included under `review_evidence/`. The far-left cropped figure and pedestrians are excluded.

Historical class-box totals in the progress record are carried forward without reconciliation; the v264 delta counts above are checked directly from the new label file. This report does not claim 5,000 images or completion.
