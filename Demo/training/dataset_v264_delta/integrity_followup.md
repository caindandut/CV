# Integrity follow-up — dataset_v264

A post-commit read-back found that `artifact_manifest.json` and `snapshot.json` had a literal `\\n` suffix and were not valid JSON. This follow-up corrects the serialization, regenerates the artifact hashes, and verifies every JSON file, each indexed SHA-256 and byte count, the 1280×748 derivative, and all five in-bounds YOLO rows. The correction adds no image and changes no split or count: 1,322 accepted, 25 pending, 3,678 remaining, with test locked at 68.
