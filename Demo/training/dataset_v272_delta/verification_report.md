# Verification report — dataset_v272_delta

- **Parent main head:** `e77ee20975b5a9e8c1c5dc84b5c1eff2bba1dea1`
- **Accepted clean images:** 1,326 → **1,327** (+1)
- **Pending review:** 25 (not counted)
- **Remaining to 5,000:** 3,673
- **Splits:** train 1,028; validation 231; locked test 68
- **Locked test changed:** no
- **New image labels:** 1 motorcycle, 0 helmeted riders, 1 unhelmeted seated rider

## Manual review

The original, final 800×1461 crop and rendered overlay were visually inspected. The crop shows a person seated at the controls of a scooter, with uncovered hair and no helmet visible, facing away from the camera. The vehicle and rider are boxed separately as classes 0 and 2. No class-1 rider is visible in the selected crop.

## Source and duplicate checks

The source is shankar s., “Motorcycles on a street in the Hanoi old quarter (31308429072).jpg,” Wikimedia Commons page ID `204483331`, licensed CC BY 2.0. The page ID, title, and author are absent from the parent manifest/attribution ledger. The source derivative pHash is `b54152734bacac9e`; the nearest parent row, `commons_vietnam/Hanoi_TaHien_parked_scooter_manual_v220.png`, is at Hamming distance 20/64, above the ≤6 duplicate cutoff. Its distance to the v271 image is 26/64. It is grouped in train as `group_shankar_hanoi_2016`.

## Integrity

- Derivative SHA-256: `f7829023b4ab622ed49fc235e18d5cb72e5b30b144fbcd6df9f1c017b8ae3a59`
- Label SHA-256: `10a472ad360fe05a304a2c2b920728fcde340890d505c9c2cdb361a053533ebb`
- Overlay SHA-256: `22627f9ee4cfb784a9fad0535d12c8abe08c8c98955b031fea7b183be0df8ba1`
- Source SHA-256: `c880bc76289b414e9363d0f90920992cbcff4363df5ec1612ab6974f91b6d25f`

Source credit, license, and modifications are recorded in `ATTRIBUTION.md` and source metadata.
