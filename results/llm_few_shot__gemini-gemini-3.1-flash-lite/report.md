# llm_few_shot__gemini-gemini-3.1-flash-lite

Few-shot: the zero-shot prompt plus 16 fixed, hand-picked train-split examples. Model gemini/gemini-3.1-flash-lite (gemini-3.1-flash-lite), temperature 0, prompt v1, about 10.0 reports per request.

- Gold reports: 300; macro-F1 **0.862** (95% CI 0.816–0.897); accuracy 0.873
- Re-weighted to the test population: macro-F1 0.831, accuracy 0.917
- Prediction matches the primary or the secondary gold label: 0.900
- Invalid outputs: 0.0%
- Trained on: none (prompted)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.94  |    0.959 | 0.949 |        49 |          50 |
| physical_damage    |       0.881 |    0.981 | 0.929 |        53 |          59 |
| therapy_delivery   |       0.889 |    0.8   | 0.842 |        20 |          18 |
| sensing_readings   |       1     |    0.786 | 0.88  |        14 |          11 |
| electrical_lead    |       0.962 |    0.833 | 0.893 |        30 |          26 |
| wireless_comm      |       0.9   |    0.75  | 0.818 |        12 |          10 |
| software_interface |       0.9   |    0.783 | 0.837 |        23 |          20 |
| alarm              |       1     |    1     | 1     |         3 |           3 |
| migration_position |       0.84  |    0.875 | 0.857 |        24 |          25 |
| use_error          |       0.909 |    0.769 | 0.833 |        13 |          11 |
| patient_event      |       0.787 |    0.974 | 0.871 |        38 |          47 |
| other_unclear      |       0.65  |    0.619 | 0.634 |        21 |          20 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.819 |       0.86 |
| bsc_pacemaker | 100 |      0.906 |       0.92 |
| minimed600    | 100 |      0.758 |       0.84 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              47 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               2 |
| physical_damage    |               0 |                52 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 16 |                  0 |                 0 |               0 |                    0 |       0 |                    2 |           0 |               2 |               0 |
| sensing_readings   |               0 |                 0 |                  1 |                 11 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               2 |               0 |
| electrical_lead    |               0 |                 3 |                  0 |                  0 |                25 |               0 |                    0 |       0 |                    1 |           0 |               0 |               1 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |               9 |                    1 |       0 |                    0 |           0 |               0 |               1 |
| software_interface |               1 |                 1 |                  1 |                  0 |                 0 |               0 |                   18 |       0 |                    0 |           0 |               0 |               2 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   21 |           0 |               2 |               1 |
| use_error          |               1 |                 0 |                  0 |                  0 |                 0 |               1 |                    1 |       0 |                    0 |          10 |               0 |               0 |
| patient_event      |               0 |                 1 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              37 |               0 |
| other_unclear      |               1 |                 2 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               4 |              13 |
