# Verification report — dataset_v269_delta

Verified against live main `f77a8eac3cb2a8853031bfd4a4a800fbcbb7b583` on 2027-01-01.

## Counts

- Accepted clean images: **1,324 / 5,000**
- Newly accepted in this snapshot: **1**
- Pending review: **25** (not counted)
- Remaining: **3,676**
- Train / validation / locked test: **1,025 / 231 / 68**

## Image and labels

The accepted image is “Saigon street Scooters.jpg,” by William Whyte, CC BY-SA 2.0. Five distinguishable motorcycles and three riders are boxed separately. The three rider boxes represent one visibly helmeted rider (class 1) and two visibly unhelmeted riders (class 2). Two other close riders' headgear was not clear enough to label, and distant traffic was omitted. See the overlay evidence and source metadata.

The source was absent from the parent ledger. Its pHash was compared against 2,483 manifest rows; nearest Hamming distance was 18/64, above the <=6 duplicate cutoff. No leakage was introduced. Locked test IDs are unchanged. The 25 pending rows do not count toward the goal.

Historical aggregate class-box totals remain unreconciled; this batch independently adds 5/1/2 boxes for classes 0/1/2.
