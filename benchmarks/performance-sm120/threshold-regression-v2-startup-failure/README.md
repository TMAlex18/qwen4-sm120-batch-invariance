# Strict threshold V2 startup failure

The corrected runner passed overlay provenance and entered model construction, but QSAIndexer.__init__ raised NameError: envs was not defined. Zero completed inference calls. Journal/report/log digests were verified. The next overlay revision changes only the missing import; all selector arithmetic and existing policy remain unchanged. V1/V2 evidence is retained; original log remains in artifacts/threshold-regression-v2/worker.log.
