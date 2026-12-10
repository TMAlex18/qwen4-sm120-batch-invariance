# Strict threshold model regression V1 — startup failure

The actual worker exited 1 before model initialization/inference: completed_calls=0. The report and original log digests agree with the failed foreground journal. Reconstructing the byte-pinned worker's transformed source identifies line 93 as the all-overlay-modules import provenance assertion, not the line printed from the untransformed parent source. The new strict helper was imported later, so it was absent from sys.modules when the assertion ran. No numerical or performance result from this run. The original log remains in artifacts/threshold-regression-v1/worker.log.

A separate V2 runner imports the new helper before the unchanged full provenance assertion and uses a distinct compile filename for accurate transformed-source traceback line numbers. The overlay ZIP and model/checkpoint configuration remain byte-identical. Do not overwrite this failed run or relax the provenance gate.
