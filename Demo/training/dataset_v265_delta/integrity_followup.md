# v265 artifact manifest integrity follow-up

The initial `artifact_manifest.json` SHA-256 values in the v265 review commit were incorrect because of a checksum-calculation implementation error. This correction regenerates the hashes from the stored UTF-8 contents, checks the SHA-256 implementation against the standard `abc` test vector, and records those corrected hashes in the manifest.

No image, label, accepted count, pending count, or split assignment changed. Main head before this correction: `23ee63cdcd1f95c995382f0741b97cc0f5ae68d2`.
