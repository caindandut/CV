# Integrity follow-up — v266 snapshot

The post-commit audit found that `artifact_manifest.json` listed `progress_5000.json`, but the first v266 tree contained only the root cloud-handoff progress file. The exact root progress text matches the snapshot copy prepared before commit. This follow-up adds that missing snapshot copy and records itself in the artifact manifest.

No accepted image, label, count, pending item, or split assignment changed. The accepted total remains 1,322; 25 images remain pending; train/validation/locked-test counts remain 1,023/231/68.
