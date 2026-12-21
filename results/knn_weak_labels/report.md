# knn_weak_labels

No LLM: majority weak label of the 4 nearest train-split reports (all-MiniLM-L6-v2 + FAISS, same device group); ties go to the nearest. What the RAG retrieval alone gives.

- Gold reports: 300; macro-F1 **0.566** (95% CI 0.497–0.624); accuracy 0.623
- Re-weighted to the test population: macro-F1 0.590, accuracy 0.691
- Prediction matches the primary or the secondary gold label: 0.650
- Invalid outputs: 0.0%
- Trained on: none (retrieves weak-labeled train reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.711 |    0.653 | 0.681 |        49 |          45 |
| physical_damage    |       0.846 |    0.623 | 0.717 |        53 |          39 |
| therapy_delivery   |       0.455 |    0.75  | 0.566 |        20 |          33 |
| sensing_readings   |       0.333 |    0.571 | 0.421 |        14 |          24 |
| electrical_lead    |       0.875 |    0.933 | 0.903 |        30 |          32 |
| wireless_comm      |       0.444 |    0.667 | 0.533 |        12 |          18 |
| software_interface |       0.5   |    0.217 | 0.303 |        23 |          10 |
| alarm              |       0.25  |    0.667 | 0.364 |         3 |           8 |
| migration_position |       0.812 |    0.542 | 0.65  |        24 |          16 |
| use_error          |       0.833 |    0.385 | 0.526 |        13 |           6 |
| patient_event      |       0.571 |    0.737 | 0.644 |        38 |          49 |
| other_unclear      |       0.5   |    0.476 | 0.488 |        21 |          20 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.625 |       0.72 |
| bsc_pacemaker | 100 |      0.409 |       0.54 |
| minimed600    | 100 |      0.55  |       0.61 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              32 |                 0 |                  0 |                  9 |                 0 |               1 |                    1 |       4 |                    0 |           1 |               0 |               1 |
| physical_damage    |               6 |                33 |                  0 |                  0 |                 0 |               0 |                    2 |       1 |                    1 |           0 |               8 |               2 |
| therapy_delivery   |               0 |                 1 |                 15 |                  0 |                 1 |               0 |                    0 |       0 |                    0 |           0 |               3 |               0 |
| sensing_readings   |               0 |                 0 |                  3 |                  8 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               2 |               1 |
| electrical_lead    |               0 |                 1 |                  0 |                  0 |                28 |               1 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| wireless_comm      |               1 |                 0 |                  0 |                  0 |                 1 |               8 |                    0 |       0 |                    0 |           0 |               2 |               0 |
| software_interface |               2 |                 1 |                  3 |                  5 |                 0 |               5 |                    5 |       1 |                    0 |           0 |               0 |               1 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       2 |                    0 |           0 |               0 |               1 |
| migration_position |               1 |                 2 |                  4 |                  1 |                 0 |               0 |                    0 |       0 |                   13 |           0 |               3 |               0 |
| use_error          |               0 |                 0 |                  1 |                  0 |                 0 |               2 |                    1 |       0 |                    1 |           5 |               1 |               2 |
| patient_event      |               0 |                 0 |                  5 |                  1 |                 1 |               0 |                    0 |       0 |                    1 |           0 |              28 |               2 |
| other_unclear      |               3 |                 1 |                  2 |                  0 |                 1 |               1 |                    1 |       0 |                    0 |           0 |               2 |              10 |
