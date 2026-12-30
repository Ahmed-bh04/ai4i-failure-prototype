# Data

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, 2020
- **DOI:** https://doi.org/10.24432/C5HS5C
- **Page:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Downloaded:** 30 December 2026, with the Download button on the page

| File | What it holds |
| --- | --- |
| `ai4i2020.csv` | The original file, unchanged: 10,000 synthetic records, 14 columns |
| `train.csv` | 7,000 rows. Label first, then the 8 features. No header |
| `validation.csv` | 1,500 rows, same layout |
| `test_inputs.csv` | 1,500 rows, the 8 features only. No label, no record number, no header |
| `test_labels.csv` | `record_id` and label for the test rows, in the same order as `test_inputs.csv` |

The four split files are adapted from the original by `notebooks/01_prepare_data.ipynb`. The feature order is in `model/preprocessing.json`.

## Checksum of the original file

- Size: 522,048 bytes
- SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

`.gitattributes` stops Git from changing line endings, so the checksum still matches after a clone.
