# problem_codes

Reporter-assigned FDA problem codes mapped to the 12 classes with the weak-label rule (labels/problem_code_map.csv); ambiguous codes take the first class in scheme order, no codes = other_unclear. No text model.

- Gold reports: 300; macro-F1 **0.586** (95% CI 0.520–0.641); accuracy 0.633
- Re-weighted to the test population: macro-F1 0.578, accuracy 0.688
- Prediction matches the primary or the secondary gold label: 0.667
- Invalid outputs: 0.0%
- Trained on: none (code map)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.638 |    0.612 | 0.625 |        49 |          47 |
| physical_damage    |       0.868 |    0.623 | 0.725 |        53 |          38 |
| therapy_delivery   |       0.469 |    0.75  | 0.577 |        20 |          32 |
| sensing_readings   |       0.579 |    0.786 | 0.667 |        14 |          19 |
| electrical_lead    |       0.833 |    0.833 | 0.833 |        30 |          30 |
| wireless_comm      |       0.476 |    0.833 | 0.606 |        12 |          21 |
| software_interface |       0.571 |    0.348 | 0.432 |        23 |          14 |
| alarm              |       0.2   |    0.667 | 0.308 |         3 |          10 |
| migration_position |       0.778 |    0.583 | 0.667 |        24 |          18 |
| use_error          |       0.385 |    0.385 | 0.385 |        13 |          13 |
| patient_event      |       0.9   |    0.711 | 0.794 |        38 |          30 |
| other_unclear      |       0.357 |    0.476 | 0.408 |        21 |          28 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.679 |       0.73 |
| bsc_pacemaker | 100 |      0.585 |       0.62 |
| minimed600    | 100 |      0.541 |       0.55 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              30 |                 0 |                  1 |                  5 |                 1 |               2 |                    2 |       4 |                    0 |           0 |               0 |               4 |
| physical_damage    |              11 |                33 |                  0 |                  0 |                 1 |               0 |                    2 |       1 |                    1 |           0 |               0 |               4 |
| therapy_delivery   |               0 |                 0 |                 15 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               1 |               4 |
| sensing_readings   |               0 |                 0 |                  2 |                 11 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               1 |               0 |
| electrical_lead    |               0 |                 0 |                  4 |                  0 |                25 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              10 |                    1 |       0 |                    0 |           0 |               0 |               0 |
| software_interface |               2 |                 0 |                  0 |                  3 |                 0 |               4 |                    8 |       2 |                    0 |           4 |               0 |               0 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       2 |                    0 |           0 |               0 |               1 |
| migration_position |               1 |                 2 |                  3 |                  0 |                 0 |               1 |                    0 |       0 |                   14 |           1 |               1 |               1 |
| use_error          |               1 |                 2 |                  0 |                  0 |                 0 |               2 |                    0 |       1 |                    2 |           5 |               0 |               0 |
| patient_event      |               0 |                 0 |                  4 |                  0 |                 0 |               1 |                    1 |       0 |                    1 |           1 |              27 |               3 |
| other_unclear      |               2 |                 1 |                  3 |                  0 |                 2 |               1 |                    0 |       0 |                    0 |           2 |               0 |              10 |
