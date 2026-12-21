# distilbert

DistilBERT (distilbert-base-uncased) fine-tuned on weak labels, first 256 tokens, 2 epochs, CPU

- Gold reports: 300; macro-F1 **0.577** (95% CI 0.513–0.633); accuracy 0.620
- Re-weighted to the test population: macro-F1 0.447, accuracy 0.477
- Prediction matches the primary or the secondary gold label: 0.647
- Invalid outputs: 0.0%
- Trained on: weak labels, train split, balanced sample (11,685 reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.636 |    0.571 | 0.602 |        49 |          44 |
| physical_damage    |       0.885 |    0.434 | 0.582 |        53 |          26 |
| therapy_delivery   |       0.567 |    0.85  | 0.68  |        20 |          30 |
| sensing_readings   |       0.458 |    0.786 | 0.579 |        14 |          24 |
| electrical_lead    |       0.718 |    0.933 | 0.812 |        30 |          39 |
| wireless_comm      |       0.423 |    0.917 | 0.579 |        12 |          26 |
| software_interface |       0.4   |    0.174 | 0.242 |        23 |          10 |
| alarm              |       0.273 |    1     | 0.429 |         3 |          11 |
| migration_position |       0.714 |    0.833 | 0.769 |        24 |          28 |
| use_error          |       0.545 |    0.462 | 0.5   |        13 |          11 |
| patient_event      |       0.737 |    0.737 | 0.737 |        38 |          38 |
| other_unclear      |       0.538 |    0.333 | 0.412 |        21 |          13 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.68  |       0.77 |
| bsc_pacemaker | 100 |      0.547 |       0.63 |
| minimed600    | 100 |      0.461 |       0.46 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              28 |                 0 |                  0 |                  8 |                 0 |               3 |                    2 |       4 |                    0 |           1 |               0 |               3 |
| physical_damage    |              10 |                23 |                  1 |                  0 |                 3 |               0 |                    3 |       2 |                    3 |           0 |               8 |               0 |
| therapy_delivery   |               0 |                 0 |                 17 |                  0 |                 1 |               0 |                    0 |       0 |                    1 |           0 |               1 |               0 |
| sensing_readings   |               0 |                 0 |                  1 |                 11 |                 0 |               2 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| electrical_lead    |               0 |                 0 |                  1 |                  0 |                28 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              11 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| software_interface |               4 |                 0 |                  0 |                  5 |                 2 |               4 |                    4 |       2 |                    0 |           1 |               0 |               1 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               0 |                 2 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                   20 |           0 |               1 |               0 |
| use_error          |               0 |                 1 |                  1 |                  0 |                 0 |               2 |                    1 |       0 |                    2 |           6 |               0 |               0 |
| patient_event      |               0 |                 0 |                  4 |                  0 |                 1 |               2 |                    0 |       0 |                    0 |           1 |              28 |               2 |
| other_unclear      |               2 |                 0 |                  4 |                  0 |                 3 |               2 |                    0 |       0 |                    1 |           2 |               0 |               7 |
