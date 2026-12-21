# llm_zero_shot__gemini-gemini-3.1-flash-lite

Zero-shot: labeling-guide rules and class definitions in the prompt. Model gemini/gemini-3.1-flash-lite (gemini-3.1-flash-lite), temperature 0, prompt v1, about 10.0 reports per request.

- Gold reports: 300; macro-F1 **0.811** (95% CI 0.728–0.859); accuracy 0.847
- Re-weighted to the test population: macro-F1 0.825, accuracy 0.932
- Prediction matches the primary or the secondary gold label: 0.857
- Invalid outputs: 0.0%
- Trained on: none (prompted)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.941 |    0.98  | 0.96  |        49 |          51 |
| physical_damage    |       0.869 |    1     | 0.93  |        53 |          61 |
| therapy_delivery   |       0.765 |    0.65  | 0.703 |        20 |          17 |
| sensing_readings   |       1     |    0.714 | 0.833 |        14 |          10 |
| electrical_lead    |       1     |    0.8   | 0.889 |        30 |          24 |
| wireless_comm      |       0.9   |    0.75  | 0.818 |        12 |          10 |
| software_interface |       1     |    0.739 | 0.85  |        23 |          17 |
| alarm              |       1     |    0.667 | 0.8   |         3 |           2 |
| migration_position |       0.875 |    0.875 | 0.875 |        24 |          24 |
| use_error          |       0.8   |    0.615 | 0.696 |        13 |          10 |
| patient_event      |       0.725 |    0.974 | 0.831 |        38 |          51 |
| other_unclear      |       0.522 |    0.571 | 0.545 |        21 |          23 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.753 |       0.84 |
| bsc_pacemaker | 100 |      0.798 |       0.85 |
| minimed600    | 100 |      0.753 |       0.85 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              48 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| physical_damage    |               0 |                53 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 13 |                  0 |                 0 |               0 |                    0 |       0 |                    2 |           0 |               5 |               0 |
| sensing_readings   |               0 |                 0 |                  0 |                 10 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               3 |               1 |
| electrical_lead    |               0 |                 3 |                  0 |                  0 |                24 |               0 |                    0 |       0 |                    1 |           0 |               0 |               2 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 0 |               9 |                    0 |       0 |                    0 |           1 |               0 |               2 |
| software_interface |               1 |                 1 |                  1 |                  0 |                 0 |               0 |                   17 |       0 |                    0 |           0 |               0 |               3 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       2 |                    0 |           0 |               0 |               1 |
| migration_position |               0 |                 0 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                   21 |           0 |               2 |               0 |
| use_error          |               1 |                 2 |                  0 |                  0 |                 0 |               1 |                    0 |       0 |                    0 |           8 |               0 |               1 |
| patient_event      |               0 |                 1 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              37 |               0 |
| other_unclear      |               1 |                 1 |                  2 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               4 |              12 |
