# Code provenance

The experiment's recorded run summary contains the SHA-256 of the feature-extraction script used for the local run. The copy in this release changes only the model-checkpoint cache path: it uses COCOXGEN_TORCH_HOME with a portable local-cache default instead of a machine-specific directory. Image decoding, resizing, normalization, feature extraction, and integrity checks are unchanged.

The original recorded feature-extraction script SHA-256 is ba719d94bfdb7dd2d749ea7c93b7577640a9406b27b22d7101ca2de009ccf4ea. The pre-specified config, data manifest, and split files in this release are copied byte-for-byte from the audited run. The paired-gap, prompt-overlap, and codec-sensitivity scripts are secondary analyses that consume saved prediction-level outputs and reuse the same split files.
