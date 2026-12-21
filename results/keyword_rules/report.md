# keyword_rules

Hand-written regex cues per class with negation handling, applied in a fixed priority order (first failure in the chain); no training data.

- Gold reports: 300; macro-F1 **0.721** (95% CI 0.643–0.775); accuracy 0.750
- Re-weighted to the test population: macro-F1 0.732, accuracy 0.881
- Prediction matches the primary or the secondary gold label: 0.780
- Invalid outputs: 0.0%
- Trained on: none (rules written from the labeling guide and train-split reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.886 |    0.796 | 0.839 |        49 |          44 |
| physical_damage    |       0.803 |    1     | 0.891 |        53 |          66 |
| therapy_delivery   |       0.765 |    0.65  | 0.703 |        20 |          17 |
| sensing_readings   |       1     |    0.786 | 0.88  |        14 |          11 |
| electrical_lead    |       0.714 |    0.667 | 0.69  |        30 |          28 |
| wireless_comm      |       0.55  |    0.917 | 0.687 |        12 |          20 |
| software_interface |       0.917 |    0.478 | 0.629 |        23 |          12 |
| alarm              |       0.667 |    0.667 | 0.667 |         3 |           3 |
| migration_position |       0.667 |    0.75  | 0.706 |        24 |          27 |
| use_error          |       1     |    0.538 | 0.7   |        13 |           7 |
| patient_event      |       0.839 |    0.684 | 0.754 |        38 |          31 |
| other_unclear      |       0.412 |    0.667 | 0.509 |        21 |          34 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.589 |       0.71 |
| bsc_pacemaker | 100 |      0.706 |       0.73 |
| minimed600    | 100 |      0.699 |       0.81 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              39 |                 1 |                  0 |                  0 |                 5 |               1 |                    0 |       0 |                    0 |           0 |               0 |               3 |
| physical_damage    |               0 |                53 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 2 |                 13 |                  0 |                 0 |               0 |                    0 |       0 |                    3 |           0 |               1 |               1 |
| sensing_readings   |               0 |                 1 |                  2 |                 11 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| electrical_lead    |               1 |                 4 |                  0 |                  0 |                20 |               0 |                    0 |       0 |                    3 |           0 |               0 |               2 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              11 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| software_interface |               1 |                 1 |                  1 |                  0 |                 1 |               3 |                   11 |       1 |                    0 |           0 |               1 |               3 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       2 |                    0 |           0 |               0 |               1 |
| migration_position |               0 |                 1 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   18 |           0 |               1 |               4 |
| use_error          |               2 |                 1 |                  0 |                  0 |                 1 |               2 |                    0 |       0 |                    0 |           7 |               0 |               0 |
| patient_event      |               0 |                 1 |                  0 |                  0 |                 0 |               2 |                    0 |       0 |                    3 |           0 |              26 |               6 |
| other_unclear      |               1 |                 1 |                  1 |                  0 |                 0 |               1 |                    1 |       0 |                    0 |           0 |               2 |              14 |
