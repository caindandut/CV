# Verification report — dataset_v271_delta

- **Parent main head:** `420f3b749d8ee51aa661c3bc7154e1c76702b6fb`
- **Accepted clean images:** 1,325 → **1,326** (+1)
- **Pending review:** 25 (not counted)
- **Remaining to 5,000:** 3,674
- **Splits:** train 1,027; validation 231; locked test 68
- **Locked test changed:** no
- **New image labels:** 1 motorcycle, 1 seated helmeted rider, 0 unhelmeted riders

## Manual review

The full Commons original, the crop, the final derivative and the rendered overlay were visually inspected. The image shows a woman seated on a motorcycle transporting goods on Hanoi Ceramic Road. A visible hard-shell helmet supports class 1. The motorcycle and rider are boxed separately; attached cargo/rack is included within the motorcycle box. No class-2 object is visible. The other road vehicles in the crop are cars or trucks.

## Source and duplicate checks

The source page is Wikimedia Commons page ID `34228297`, “2014-06 vietnam 21 (14748767664).jpg,” by Erwin Verbruggen, CC BY-SA 2.0. The page ID and title were absent from the 2,487-row parent manifest and attribution ledger. The derivative DCT pHash is `389c1c62c3b19f9e`; its nearest parent row is `train/IMG_5030-2_MOV-10_jpg.rf.78f22d2938086cd70e602960f4be9067.jpg` at Hamming distance 18/64, above the ≤6 duplicate cutoff. It is 30/64 from the v270 image.

The source is grouped in train as a separate Hanoi June 2014 scene. Its source page is absent from the parent data, and no same-scene crop was found. Other screened sources were either already present or unsuitable for unambiguous individual boxes; the audit records each decision.

## Integrity

- Derivative SHA-256: `d08a6f6d564a05425569ac511d1f00c06ce780673c8b2a75649d1fa9eeb6d8a9`
- Label SHA-256: `30e077a96fb1f97fc2a85f9038800de759f588b21fd58b4a3294a9159ced4467`
- Overlay SHA-256: `caacb90c53ca8e40d6e24c121172df7a9087d1584f08998d0c01ff28589fc660`
- Source SHA-256: `bea0e084939d9d757ddcdfb0ea741a6c4443977784b087e5b0b3040992538dda`

The source and derivative/annotations use CC BY-SA 2.0; changes and credit are listed in `ATTRIBUTION.md` and source metadata.
