# ESMC-SolR

ESMC-SolR predicts soluble protein expression from amino acid sequences. The analyses examine ranking, candidate selection under fixed assay budgets, agreement between high-scoring sequence regions, and reliability across cohorts.

## Archives

Extract the six ESMC archives into the same directory to merge their shared `01_ESMC` folder. Each ZIP opens independently.

| Archive | Contents |
| --- | --- |
| ESMC_01_Code.zip | Model script and stage 00–03 audit summaries |
| ESMC_02_Pilot_Profile.zip | Pilot data audit, profile screening and method design |
| ESMC_03_Baselines.zip | Pilot results for frozen and adapted baselines |
| ESMC_04_Full_Audits.zip | Full model, statistical audit, ensemble, subgroups and stability |
| ESMC_05_Frozen.zip | Frozen mean pooling runs |
| ESMC_06_LoRA.zip | LoRA mean pooling runs |
| 02_Analysis.zip | Combined analysis script and aggregate results |

## Inspect the results

The analysis results are organized into three directories. The extended analysis covers performance, calibration, risk and collection effects. The regional analysis covers interval composition, positional controls and screening. The sensitivity analysis covers seed comparisons, grid placement, shared errors and class-specific coverage.

## Run the analysis from saved predictions

The public summaries do not contain the individual predictions needed for recomputation. The tested run used the original archives `3.zip`, `5.zip`, `05_full(1).zip` and `ket_qua_nhe.zip`. Place these in a local input directory. From the directory containing `analysis.py`, run

```bash
python -m pip install numpy pandas scipy scikit-learn threadpoolctl
python analysis.py --input ./inputs
```

The run writes aggregate tables and manifests to `inputs/ket_qua_phan_tich/public_results.zip`. Keep the individual records private. The optional original test mapping requires a single matching `test_dataset*.fasta` file.

## Data and training

The [UESolDS benchmark](https://doi.org/10.5281/zenodo.10675340) is publicly available. The external cohort was obtained from the PLM_Sol authors and is subject to access restrictions.

The training script imports a separate project module, `output_paths.py`. This module is missing from the current code archive. The archived results can be inspected without running the training script.
