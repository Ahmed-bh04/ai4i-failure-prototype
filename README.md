# Equipment failure classifier on Amazon SageMaker

A technician enters six readings from a machine and gets back a class: **1 = failure, 0 = no failure for this record**. It is a prototype built on public synthetic data. The output describes the record that was entered. It does not forecast whether equipment will fail on a later day.

A small XGBoost model is trained with a SageMaker training job, saved, deployed to a real-time endpoint for a short demonstration, deleted, and rebuilt from the saved file.

![Workflow](docs/fig1_workflow.png)

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (2020), [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- 10,000 synthetic records, 339 failures (3.4%), nothing missing and no duplicates
- SHA-256 of `ai4i2020.csv`: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- Inputs: Type (L, M, H), air and process temperature (K), rotational speed (rpm), torque (Nm), tool wear (minutes)
- Left out: UDI and Product ID, which identify a row, and TWF, HDF, PWF, OSF and RNF, which are only known after a failure and give the answer away

Column details are in [data/data_dictionary.md](data/data_dictionary.md).

## Results

RESULTS_PLACEHOLDER

## Setup

Python 3.12 was used on the PC. The SageMaker notebook used the `conda_python3` kernel (LAB_PYTHON_PLACEHOLDER) with `xgboost==1.7.4`, the version inside the built-in container `1.7-1`.

```bash
git clone https://github.com/Ahmed-bh04/ai4i-failure-prototype.git
cd ai4i-failure-prototype
python -m venv .venv
.venv\Scripts\activate          # Windows. On Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Exact package versions are in [requirements.txt](requirements.txt). For the AWS steps, copy `config.example.json` to `config.json` and fill in your region, bucket and permitted instance types. The role can stay as it is inside a SageMaker notebook: the notebook then uses its own role. `config.json` is ignored by Git.

## How to run

1. **Prepare the data.** Run `notebooks/01_prepare_data.ipynb`. It checks the file, makes the 70/15/15 split and writes the model inputs.
2. **Train.** Upload the folder to a SageMaker notebook and run `notebooks/02_aws_train_deploy.ipynb` up to step 8. This is one training job. Steps 1 to 3 are opening the lab, filling in `config.json` and starting the notebook.
3. **Choose the threshold.** Step 8 applies the rule to the validation rows. Put the value in `config.json` as `"confirmed_threshold"`, delete `model/model_metadata.json` if you trained a new model, and run the freeze cell.
4. **Deploy and predict.** Steps 9 to 13 create the endpoint, test the client, score the whole test set and compare it with the saved model.
5. **Clean up and recreate.** Step 14 deletes everything. `notebooks/03_recreate_endpoint.ipynb` rebuilds the endpoint from the saved model, without training, and deletes it again.
6. **Evaluate.** `python src/evaluate.py` turns the endpoint's predictions into `results/metrics_test.json` and Figure 4.

Test rows are locked: the client refuses to send them until the threshold is frozen.

## Prediction examples

EXAMPLES_PLACEHOLDER

## Tests

```bash
python -m pytest
```

The tests need no AWS account. They cover the split, the preprocessing, the four invalid cases, the feature order, reading the scores, the threshold rule and the version.

## Model and limits

MODEL_PLACEHOLDER

- **The score** runs from 0 to 1, and higher means the reading looks more like past failures. It has not been checked as a probability, so do not read it as one.
- **Dataset limit:** the records are synthetic and neighbouring rows are related. 1,380 of the 1,500 test rows have a direct neighbour in training, so results on real machines could be worse.
- **Prototype limit:** the client checks that readings are present, numeric and finite. It does not check that they are physically sensible, and nothing watches the model after deployment.

## Cleanup

An endpoint costs money for as long as it exists. Step 14 of notebook 02 and step 17 of notebook 03 delete the endpoint, its configuration and the SageMaker model, then check by name that nothing is left. AWS Academy lab users may not delete SageMaker models. In that case the model entry stays until the lab environment is deleted. It has no instance and no running cost. A safety timer also deletes each endpoint after 60 minutes. To remove the files as well, delete the `ai4i-xgb-v1-0-0/` folder in your bucket.

## Version

Model `v1.0.0`, release tag `v1.0.0`. The version, threshold, settings and checksum of the model are in [model/model_metadata.json](model/model_metadata.json).

## Acknowledgements

- The order of the SageMaker steps (upload, train, deploy, transform) follows AWS Academy Machine Learning Foundations labs 3.4 and 3.5. The notebooks here were written for this dataset with boto3 and contain no lab code or text.
- Dataset: AI4I 2020, cited above.
- Libraries: XGBoost, pandas, NumPy, scikit-learn, Matplotlib, boto3, pytest.
