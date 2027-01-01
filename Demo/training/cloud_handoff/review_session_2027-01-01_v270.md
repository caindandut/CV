# Review session — 2027-01-01 (dataset_v270_delta)

Based on live main `e30c38d3238a4327a1e5e3a40c49c9497e0ab8a4`. I inspected seven Wikimedia Commons candidates and compared the accepted derivative pHashes and recorded source identities.

- Accepted: page 98859175, “Virinoj-motorciklistoj en Nha Trang 01.jpg,” RG72, CC BY-SA 4.0. The Nha Trang location is explicit in the Commons file description. I cropped a foreground scooter and its helmeted seated rider, reviewed the original/crop/overlay, and added two separate boxes to train.
- Exact pHash duplicates already accepted: pages 86056476 (v222 HCMC street life), 124404546 (v246 coffee street), and 24311730 (v233 Hanoi traffic).
- Already accepted source identities: page 768967 (v184 Mummed Woman on Moped) and page 80522495 (Hanoi cement bags).
- Excluded for labelability: page 29038061 shows a resting/asleep person on a stationary motorcycle; distant traffic is too small for reliable rider boxes.

The accepted image pHash is `e232b8534df2113f`; nearest of 2,487 parent rows is at Hamming distance 18/64 (duplicate cutoff <=6). RG72 Nha Trang travel-series images already in train; this image was assigned train to keep the source series together. Counts become 1,325 accepted, 25 pending, 3,675 remaining; train/validation/test are 1,026/231/68. Test IDs are unchanged. Historical aggregate box totals remain unreconciled; this delta adds 1 motorcycle and 1 helmeted rider box.
