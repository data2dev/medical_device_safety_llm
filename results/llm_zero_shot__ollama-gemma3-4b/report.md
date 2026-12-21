# llm_zero_shot__ollama-gemma3-4b

Zero-shot: labeling-guide rules and class definitions in the prompt. Model ollama/gemma3:4b (gemma3:4b), temperature 0, prompt v1, about 8.8 reports per request.

- Gold reports: 300; macro-F1 **0.353** (95% CI 0.296–0.406); accuracy 0.437
- Re-weighted to the test population: macro-F1 0.345, accuracy 0.683
- Prediction matches the primary or the secondary gold label: 0.453
- Invalid outputs: 9.3%
- Trained on: none (prompted)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.786 |    0.449 | 0.571 |        49 |          28 |
| physical_damage    |       0.554 |    0.774 | 0.646 |        53 |          74 |
| therapy_delivery   |       0.212 |    0.55  | 0.306 |        20 |          52 |
| sensing_readings   |       1     |    0.357 | 0.526 |        14 |           5 |
| electrical_lead    |       0.444 |    0.4   | 0.421 |        30 |          27 |
| wireless_comm      |       0     |    0     | 0     |        12 |           0 |
| software_interface |       0.625 |    0.217 | 0.323 |        23 |           8 |
| alarm              |       0     |    0     | 0     |         3 |           2 |
| migration_position |       0.75  |    0.125 | 0.214 |        24 |           4 |
| use_error          |       0.429 |    0.231 | 0.3   |        13 |           7 |
| patient_event      |       0.8   |    0.526 | 0.635 |        38 |          25 |
| other_unclear      |       0.225 |    0.429 | 0.295 |        21 |          40 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.272 |       0.31 |
| bsc_pacemaker | 100 |      0.272 |       0.4  |
| minimed600    | 100 |      0.38  |       0.6  |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |   __invalid__ |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|--------------:|
| battery_power      |              22 |                 0 |                  8 |                  0 |                 3 |               0 |                    0 |       2 |                    0 |           0 |               0 |               8 |             6 |
| physical_damage    |               0 |                41 |                  3 |                  0 |                 2 |               0 |                    1 |       0 |                    0 |           0 |               0 |               2 |             4 |
| therapy_delivery   |               0 |                 1 |                 11 |                  0 |                 2 |               0 |                    0 |       0 |                    1 |           0 |               3 |               1 |             1 |
| sensing_readings   |               0 |                 1 |                  6 |                  5 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               1 |               1 |             0 |
| electrical_lead    |               0 |                 4 |                  6 |                  0 |                12 |               0 |                    0 |       0 |                    0 |           0 |               0 |               2 |             6 |
| wireless_comm      |               0 |                 1 |                  0 |                  0 |                 2 |               0 |                    1 |       0 |                    0 |           0 |               0 |               6 |             2 |
| software_interface |               2 |                 3 |                  5 |                  0 |                 0 |               0 |                    5 |       0 |                    0 |           1 |               1 |               4 |             2 |
| alarm              |               1 |                 0 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |             0 |
| migration_position |               0 |                11 |                  3 |                  0 |                 2 |               0 |                    0 |       0 |                    3 |           3 |               0 |               1 |             1 |
| use_error          |               2 |                 3 |                  2 |                  0 |                 2 |               0 |                    0 |       0 |                    0 |           3 |               0 |               1 |             0 |
| patient_event      |               1 |                 5 |                  2 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              20 |               4 |             6 |
| other_unclear      |               0 |                 4 |                  5 |                  0 |                 2 |               0 |                    1 |       0 |                    0 |           0 |               0 |               9 |             0 |
