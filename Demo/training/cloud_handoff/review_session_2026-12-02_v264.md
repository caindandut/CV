# Review session v264 — 2026-12-02

- Main head checked before update: `c6afa2412671ecbed7bf917871d35d49c79e29bc`.
- Reviewed 4 Wikimedia Commons candidates; accepted one, excluded three.
- Accepted source: Wikimedia Commons file page 75820233, Wolfgang Weber, CC BY 3.0. The file page/categories identify Ho Chi Minh City; the original and crops were visually checked.
- Deduplication: source page ID absent from parent image rows; minimum 64-bit pHash Hamming distance 18 across 2,484 parent hashes (exclude at <=6).
- Manual boxes: 2 motorcycles and 3 helmeted seated riders. A farther-left clipped figure is excluded as ambiguous; pedestrians are excluded.
- Added 1 clean image to train. Post-snapshot counts: 1,322 accepted / 5,000; 25 pending; 3,678 remaining. Train 1,023, validation 231, locked test 68.
- The locked test split is unchanged. Historical aggregate class-box totals were carried forward unreconciled; the verified v264 delta adds 2 class-0 and 3 class-1 boxes.
