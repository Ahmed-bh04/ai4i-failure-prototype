# Data dictionary

One row for each of the 14 columns in `ai4i2020.csv`.

| Column in the file | Name in the code | Meaning | Unit or values | Used? | Reason |
| --- | --- | --- | --- | --- | --- |
| UDI | `record_id` | Row number | 1 to 10,000 | Matching only | Identifies a row. Never sent to the model |
| Product ID | none | Type letter and a serial number | text | Left out | Identifier, and its first letter repeats Type |
| Type | `type`, then `type_H`, `type_L`, `type_M` | Product quality variant | L (low), M (medium), H (high) | Input | One-hot encoded |
| Air temperature [K] | `air_temperature_k` | Air temperature | kelvin | Input | Reading |
| Process temperature [K] | `process_temperature_k` | Process temperature | kelvin | Input | Reading |
| Rotational speed [rpm] | `rotational_speed_rpm` | Spindle speed | rpm | Input | Reading |
| Torque [Nm] | `torque_nm` | Torque | Nm | Input | Reading |
| Tool wear [min] | `tool_wear_min` | Time the tool has been in use | minutes | Input | Reading |
| Machine failure | `machine_failure` | 1 = failure for this record, 0 = no failure | 0 or 1 | Target | What the model predicts. Never an input |
| TWF | none | Tool wear failure | 0 or 1 | Left out | Known only after a failure, gives the answer away |
| HDF | none | Heat dissipation failure | 0 or 1 | Left out | Same |
| PWF | none | Power failure | 0 or 1 | Left out | Same |
| OSF | none | Overstrain failure | 0 or 1 | Left out | Same |
| RNF | none | Random failure | 0 or 1 | Left out | Same |
