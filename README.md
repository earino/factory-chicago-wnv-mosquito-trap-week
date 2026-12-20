---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-4f538236df4b9d4f**

[Dataset website](https://earino.github.io/factory-chicago-wnv-mosquito-trap-week/versions/v-4f538236df4b9d4f/) · [GitHub release](https://github.com/earino/factory-chicago-wnv-mosquito-trap-week/releases/tag/v-4f538236df4b9d4f) · [Hugging Face](https://huggingface.co/datasets/earino/factory-chicago-wnv-mosquito-trap-week/tree/v-4f538236df4b9d4f) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: da1532bccf061eb9f5a646c135be50eb18101b3d45d4ab4272c32b766f73858b
<!-- /dataset-factory:links -->

# West Nile virus positivity in Chicago mosquito trap-week collections

Will a Chicago Department of Public Health mosquito trap's weekly Culex collection contain at least one West Nile virus-positive pool?

Derived from Chicago Department of Public Health. This is not its official product.

Prediction time: Immediately after collection, species identification and pooling of the week's Culex catch, before PCR; approximated by WEEK_START/WEEK_END. Non-Culex pools are dropped from the trap-week; TEST DATE, TEST ID and RESULT are excluded from features.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7974797865314938,
    "brier": 0.09603466596716724
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.09219439965828473
  },
  "calendar_identity": {
    "auc": 0.7120856908276367,
    "brier": 0.08713165434534949
  }
}
```

## Limitations

- Upstream license is the City of Chicago's custom Data Terms of Use, not an open licence; it reserves intellectual property rights and allows the City to require termination of distribution. Any redistribution must include the City's exact required disclaimer, and CC0 applies only to our derived contribution.
- The source is a current-vintage snapshot; the exact sorting and pooling timestamp is not recorded. The decision instant is inferred from the documented collection-sorting-pooling-PCR workflow and approximated by collection week; TEST DATE and TEST ID are excluded.
- Zero-mosquito trap records are included in the source only from 5/28/2024 onward; they are excluded, so the tested-pool denominator is not fully comparable across 2007-2026. The 2026 season is partial and provisional through 2026-10-03.
- Multiple pools per trap-week are aggregated to one trap-week row to reduce dependence; species shares and pool counts are only known after sorting, not at the instant of trap collection.
- Surveillance is not a random sample: trap locations and effort vary over time, and trap placement may respond to prior positives; causal prior-history features can encode past vector-control decisions.
- The data are provisional and subject to change; pools with null, TBD, Testing Error or Not Tested results are excluded.
- NUMBER OF MOSQUITOES ranges from 0 to 77 in the source even though the program describes pools of up to 50; pool-size values are used as recorded.
- No weather, land-use, human-case or mosquito-abundance covariates are included in this first release; adding them would require additional joins and is left as an extension.
- Upstream license is the City of Chicago custom Data Terms of Use, not an open licence; it reserves intellectual property rights and allows the City to require termination of distribution. Redistribution must include the City's required disclaimer.
- The source is a current-vintage, provisional snapshot; it does not provide an as-of date or historical version, and the exact sorting, pooling and PCR release timestamp is not published. Prediction time is approximated by collection week.
- Zero-mosquito trap records are included in the source only from 5/28/2024 onward; they are excluded, so the tested-pool denominator is not fully comparable across 2007-2026.
- The 2026 season is partial and provisional through 2026-10-03.
- Multiple pools per trap-week are aggregated to one row; species composition and pool counts are known only after collection and sorting, not at the instant the trap is set.
- Surveillance is not a random sample; trap locations and effort vary over time, and trap placement may respond to prior positives, so prior-history features can encode past vector-control decisions.
- The source species label UNSPECIFIED CULEX is treated as Culex and counted in species_share_other; non-Culex pools are removed at the pool level, and a trap-week remains eligible when at least one tested Culex pool is present.
- Pools with null, TBD, Testing Error or Not Tested results are excluded at trap-week level; unknown outcomes are never converted to negative labels.
- Prior 4-week rates for eval and holdout use only training-split labels whose TEST DATE is before the scored row. Because scored eval and holdout labels are excluded and the split policy has seasonal embargoes, these rates are null when no eligible training label falls in the 28-day lookback; they are not imputed as zero.
- Some included trap-weeks may lack TEST DATE; those labels cannot contribute to prior-rate history, and no date is imputed.
- No weather, land-use, human-case or mosquito-abundance covariates are included; pool sizes are used as recorded even when above the documented 50-mosquito target.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
