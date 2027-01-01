# Verification report — dataset_v268_delta

Verified against live main `1c8b09f4748ddfe145891c899d0f9756bcde95d4` on 2027-01-01.

## Counts

- Accepted clean images: **1,323 / 5,000**
- Newly accepted in this snapshot: **1**
- Pending review: **25** (excluded from accepted total)
- Remaining: **3,677**
- Train / validation / locked test: **1,024 / 231 / 68**

## Review evidence

One Commons image was accepted after inspecting the full original and rider detail. It contains one identifiable scooter and two seated riders; both riders appear helmetless. The scooter is partly clipped at the right image boundary, and the vehicle box is clipped to that boundary. Boxes are class 0 motorcycle and two class 2 seated riders without helmets. No ambiguous pedestrian is labeled. The saved overlay is in `review_evidence/overlay_v268.jpg`.

The source page ID 184059845 was not in the parent attribution ledger. The saved derivative's pHash was compared with all 2,483 parent-manifest rows; nearest Hamming distance was 18/64 (exclude at <=6). No duplicate or split leakage was found. The 25 pending rows remain uncounted; locked test IDs are unchanged.

Source: Hoàng Đức Xuyên T59, “Brisk morning of Vũ Phạm Hàm Street 15-02-2026 E2.jpg,” Wikimedia Commons, CC BY-SA 4.0. Derivative edits and full source URL are recorded in `ATTRIBUTION.md` and `source_metadata/commons_184059845.json`.

Historical aggregate class-box counts remain unreconciled; this delta adds 1/0/2 boxes for classes 0/1/2 respectively.
