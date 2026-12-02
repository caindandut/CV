# Review session — 2026-12-02 (v263 delta)

## Baseline and result

- Dataset repository: `caindandut/CV`. Live `main` was checked and matched parent commit `7aba31bd83f803473ce3362c1b6ae301bd253d74` (v262).
- Parent state: **1,323 accepted clean images**, **25 pending**, **3,677 remaining**; train 1,023, validation 232, locked test 68.
- This session added **0** accepted images. It excluded two accepted duplicate rows and corrected one existing train annotation. Result: **1,321 accepted clean images**, **25 pending**, **3,679 remaining**; train 1,022, validation 231, locked test 68.
- All nine external Commons candidates were visually inspected. Six source pages were already represented in the parent dataset (five unique accepted pages plus one page whose annotation was corrected); three candidates were excluded for labelability. No pending item was promoted.

## Annotation correction

The accepted train image `commons_vietnam/rural_newspaper_delivery_loudspeaker_manual_v211.png` is Wikimedia Commons page 115770742, “Vietnam-0778.jpg,” by BluesyPete, CC BY-SA 3.0. The image shows a seated person wearing a conical straw hat and face covering. The prior label incorrectly called the rider class 1 and started below the head, covering cargo rather than the full person. The corrected override keeps the class-0 motorcycle box and marks the full visible person as class 2 (seated rider without a motorcycle helmet). A distant cyclist at left remains excluded because it is not clearly a motorcycle target.

- Image LFS SHA-256: `fc46b5a5ed80be6f22dd33f28aa0dffc154b709f192ad50c76fe5d82658a9ca0` (source image remains unchanged).
- Old label SHA-256: `aa039158419c7bf6d5cabd8360b58d8117afa251ca12f2e53233e1894698bcac`.
- Replacement label SHA-256: `c443f2a50cafbc8cfd57c6f1a290262e4aa871c6f18ff617eb2aa487a8621191`.
- Review overlay SHA-256: `756715ad8280a3dc66bf28509e319876d06098db7f71da874e28544f47959b96` (1280 × 1711 display derivative; full image visually inspected).
- The correction changes box classes by class 1 −1, class 2 +1; box count stays 2.

## Duplicate exclusions and leakage check

1. Exclude `commons_vietnam/Motorcycle_in_Vietnam_pair_riders_manual_v185.png` from train (image SHA-256 `28c27acbcaa6e48a7f79a21744a01dd5badbcc618fc36474628a37995a809118`; label SHA-256 `06c26071d32b9cbfa7edfaaff3112e956c1b8b270bce82fe996d9b51cdc2cd95`). It is the same Commons source photo, page 113561496, as the retained full-frame train canonical `commons_vietnam/Vietnam_NgoGiaTu_touring_commuters_manual_v221.png` (image SHA-256 `689f179d34ae2cf7fd1a48baea05db96d4d245010fac16fc22888b2b95957b47`). Keep the full-frame record and remove the older crop.
2. Exclude `commons_vietnam/Vietnam_red_honda_unhelmeted_commuters_manual_v221.png` from validation (image SHA-256 `619fca7979d7ab5d2fafd9cc8acd344c8fc325e95c9e857b9d46c3c8d3dead02`; label SHA-256 `7f533f7612f94affd88b14b26405b735162cdfd81808e7169205d9e99e792e0a`). It is the same source page 6373843 as the retained cleaner train canonical `commons_vietnam/Red_Motorcycle_in_Vietnam_riders_manual_v182.png` (image SHA-256 `b21ed379188e878eb36b1b0e01fa91c278ab3c23e89ec82799fe28a2752003e6`; label SHA-256 `9b7997f421368e3501d6e3ac7b9f8f40a9f95fda4a6a22dc740dda1aab9098ae`). Removing the validation row closes the source-level train/validation leak and avoids its ambiguous background labels.

The removed labels contain class counts {0:3, 1:3, 2:2}; combined with the correction (class 1 −1, class 2 +1), the documented net box delta is {0:−3, 1:−4, 2:−1}. These are delta-only arithmetic. Historical aggregate class-box totals remain unresolved and are carried forward without recalculation.

## Candidate review record

- **Already represented in parent:** page 113561496 “Motorcycle in Vietnam (27834499599).jpg” (Vinnie Cartabiano, CC BY 2.0); page 199927838 “Motorbike river ferry Vietnam.jpg” (Gzzz, CC BY-SA 4.0); page 6373843 “Red Motorcycle in Vietnam.jpg” (Andrew Kneebone, CC BY-SA 2.0); page 115770738 “Vietnam-0647.jpg,” page 115770740 “Vietnam-0648.jpg,” and page 115770742 “Vietnam-0778.jpg” (BluesyPete, CC BY-SA 3.0). Exact source-page matches were not counted again.
- **Excluded for labelability:** page 113561568 “A motor biker in Vietnam (25093094107).jpg” (selfie-like crop with no clean foreground motorcycle/rider boxes); page 115770748 “Vietnam-0539.jpg” (tree cargo obscures rider and motorcycle geometry); page 115770739 “Vietnam-0649.jpg” (overlapping animal-transport motorcycles make clean separate boxes and helmet status unreliable).
- Candidate licenses, source links, reasons and hash-screen data are itemized in `dataset_v263_delta/candidate_audit.json`. pHash is only a screening aid; exact source-page and group checks govern these dispositions.

## Snapshot and limits

`dataset_v263_delta/` stores the exclusion/correction overlay, source metadata, label override, attribution, and visual evidence. Apply it to v262 to obtain the counts above; it is not a rewritten full dataset. The locked test split remains exactly 68 images. DataSet2 videos remain under the user permission recorded by the parent and are not claimed as open licensed.
