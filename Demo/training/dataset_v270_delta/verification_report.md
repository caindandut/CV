# Verification report — dataset_v270_delta

Verified against live main `e30c38d3238a4327a1e5e3a40c49c9497e0ab8a4` on 2027-01-01.

## Counts

- Accepted clean images: **1,325 / 5,000**
- Newly accepted in this snapshot: **1**
- Pending review: **25** (not counted)
- Remaining: **3,675**
- Train / validation / locked test: **1,026 / 231 / 68**

## Accepted image

“Virinoj-motorciklistoj en Nha Trang 01.jpg,” by RG72, Wikimedia Commons, CC BY-SA 4.0. The source page identifies Nha Trang, Vietnam. A 1,800×2,304 foreground crop was resized to 800×1,024. The derivative has one separate class-0 motorcycle box and one class-1 seated helmeted-rider box. Nearby overlapping traffic and pedestrians were excluded. See the overlay and source metadata.

The source page ID 98859175 was absent from the parent manifest and attribution ledger. Its derivative pHash nearest distance was 18/64 across 2,487 parent rows, above the <=6 duplicate cutoff. Related RG72 Nha Trang travel-series files are already in train, so this image was also assigned to train. The locked 68 test IDs and all pending counts are unchanged.

The other six candidates were not added: three exact pHash duplicates, two previously accepted Commons source identities, and one poor-labelability image of a resting person on a stationary moped. Detailed decisions are in `candidate_audit.json`.

Historical cumulative class-box totals remain unreconciled. This batch adds 1 class-0, 1 class-1, and 0 class-2 boxes.
