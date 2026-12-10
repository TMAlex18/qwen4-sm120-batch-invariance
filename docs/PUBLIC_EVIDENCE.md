# Public evidence provenance

The published tree is a research-alpha derivative of a private, validated release candidate. It is not a byte-for-byte export of the private research history.

- A real hardware GPU UUID and boot identifier were replaced with consistent, format-preserving pseudonyms across the public evidence. The aliases establish equality within this snapshot, not real hardware identity.
- Exact file digests referencing modified payloads were updated transitively. Affected compressed payloads were repacked. The original and public file hashes, sizes and change classifications are recorded in `reproducibility/public-derivation.json`. The original evidence, original digests and operational logs are retained privately; real identifier values and the mapping are not distributed.
- Before the documentation-only additions, an independent byte-level comparison of all 543 tracked source files and their uncompressed payloads, including 6,306 JSONL rows and four compressed archives, confirmed that the only payload differences were the two identifier substitutions and the corresponding file-digest substitutions. The numeric samples, generated IDs, logprobs, schedules and timing records were not changed.
- The public derivative passed the existing offline numerical verifier and CPU unit tests. Original GPU execution and log-based gate observations are historical records, not newly executed tests. The public snapshot does not let an external reader verify the identity of the private device, original run logs, or external Phase 0 archive independently. No new performance results were generated during redaction.

The derivation manifest covers the transformation of the previously validated candidate, not subsequent documentation-only additions or the manifest itself. The current public SHA-256 manifest includes the derivation manifest. The private original remains the authoritative record for any future audit of the original experiment.

The pinned vLLM license is retained from revision `020d3b0e4`. The public Hugging Face model metadata for revision `849378c8db0d4537b7c6731738147378729d8920` was checked and reported Apache-2.0, public and not gated. Model weights, runtime binaries, original private history and operational logs are excluded. Third-party license terms still apply to separately obtained dependencies.
