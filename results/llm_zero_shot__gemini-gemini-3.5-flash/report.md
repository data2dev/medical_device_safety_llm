# llm_zero_shot__gemini-gemini-3.5-flash

Zero-shot: labeling-guide rules and class definitions in the prompt. Model gemini/gemini-3.5-flash (gemini-3.5-flash), temperature 0, prompt v1, about 10.0 reports per request.

- Gold reports: 300; macro-F1 **0.863** (95% CI 0.809–0.910); accuracy 0.897
- Re-weighted to the test population: macro-F1 0.875, accuracy 0.960
- Prediction matches the primary or the secondary gold label: 0.910
- Invalid outputs: 0.0%
- Trained on: none (prompted)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.96  |    0.98  | 0.97  |        49 |          50 |
| physical_damage    |       0.898 |    1     | 0.946 |        53 |          59 |
| therapy_delivery   |       0.773 |    0.85  | 0.81  |        20 |          22 |
| sensing_readings   |       1     |    1     | 1     |        14 |          14 |
| electrical_lead    |       0.963 |    0.867 | 0.912 |        30 |          27 |
| wireless_comm      |       0.786 |    0.917 | 0.846 |        12 |          14 |
| software_interface |       0.941 |    0.696 | 0.8   |        23 |          17 |
| alarm              |       0.6   |    1     | 0.75  |         3 |           5 |
| migration_position |       0.8   |    1     | 0.889 |        24 |          30 |
| use_error          |       0.9   |    0.692 | 0.783 |        13 |          10 |
| patient_event      |       0.946 |    0.921 | 0.933 |        38 |          37 |
| other_unclear      |       0.867 |    0.619 | 0.722 |        21 |          15 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.803 |       0.89 |
| bsc_pacemaker | 100 |      0.893 |       0.92 |
| minimed600    | 100 |      0.794 |       0.88 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              48 |                 0 |                  0 |                  0 |                 0 |               0 |                    1 |       0 |                    0 |           0 |               0 |               0 |
| physical_damage    |               0 |                53 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 17 |                  0 |                 0 |               0 |                    0 |       1 |                    2 |           0 |               0 |               0 |
| sensing_readings   |               0 |                 0 |                  0 |                 14 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| electrical_lead    |               0 |                 3 |                  0 |                  0 |                26 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              11 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| software_interface |               0 |                 1 |                  0 |                  0 |                 0 |               2 |                   16 |       1 |                    0 |           0 |               1 |               2 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   24 |           0 |               0 |               0 |
| use_error          |               1 |                 0 |                  0 |                  0 |                 0 |               1 |                    0 |       0 |                    2 |           9 |               0 |               0 |
| patient_event      |               0 |                 1 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                    1 |           0 |              35 |               0 |
| other_unclear      |               1 |                 1 |                  4 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               1 |              13 |
