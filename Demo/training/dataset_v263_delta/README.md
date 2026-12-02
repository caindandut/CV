# Dataset v263 delta snapshot

This versioned overlay is based on `dataset_v262_delta` at main commit `7aba31bd83f803473ce3362c1b6ae301bd253d74`. It contains two accepted-row exclusions and one corrected label; it admits **zero** new images.

Apply both entries in `exclusions.json` to the active accepted manifest, then apply the label override in `corrections.json` to the retained train image. Do not alter either historical parent snapshot. `verification_delta.json` records resulting image/split counts, label hashes, and box-count arithmetic.

After applying the delta: **1,321 accepted clean images**, **25 pending**, **3,679 remaining**. Splits: train **1,022**, validation **231**, locked test **68**. No test ID, image, label, or split assignment changed. Pending rows do not count.

The parent’s aggregate class-box totals remain unresolved; the box deltas below apply only to the three documented operations. DataSet2 video permission remains as recorded by the parent; this snapshot makes no open-license claim for those videos. Commons photo attributions and licenses are listed in `ATTRIBUTION.md`.
