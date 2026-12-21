# tfidf_logreg

TF-IDF (word 1–2-grams, sublinear tf, 200k features) + multinomial logistic regression, class-balanced, C=10.0 chosen on dev months vs weak labels.

- Gold reports: 300; macro-F1 **0.604** (95% CI 0.544–0.656); accuracy 0.650
- Re-weighted to the test population: macro-F1 0.580, accuracy 0.645
- Prediction matches the primary or the secondary gold label: 0.673
- Invalid outputs: 0.0%
- Trained on: weak labels, train split, balanced sample (53,017 reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.721 |    0.633 | 0.674 |        49 |          43 |
| physical_damage    |       0.857 |    0.566 | 0.682 |        53 |          35 |
| therapy_delivery   |       0.545 |    0.9   | 0.679 |        20 |          33 |
| sensing_readings   |       0.4   |    0.571 | 0.471 |        14 |          20 |
| electrical_lead    |       0.848 |    0.933 | 0.889 |        30 |          33 |
| wireless_comm      |       0.435 |    0.833 | 0.571 |        12 |          23 |
| software_interface |       0.333 |    0.217 | 0.263 |        23 |          15 |
| alarm              |       0.333 |    1     | 0.5   |         3 |           9 |
| migration_position |       0.8   |    0.833 | 0.816 |        24 |          25 |
| use_error          |       0.833 |    0.385 | 0.526 |        13 |           6 |
| patient_event      |       0.824 |    0.737 | 0.778 |        38 |          34 |
| other_unclear      |       0.375 |    0.429 | 0.4   |        21 |          24 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.68  |       0.78 |
| bsc_pacemaker | 100 |      0.457 |       0.56 |
| minimed600    | 100 |      0.596 |       0.61 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              31 |                 0 |                  0 |                  8 |                 0 |               1 |                    3 |       3 |                    0 |           0 |               0 |               3 |
| physical_damage    |               4 |                30 |                  0 |                  0 |                 2 |               0 |                    6 |       1 |                    1 |           0 |               4 |               5 |
| therapy_delivery   |               0 |                 0 |                 18 |                  0 |                 1 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| sensing_readings   |               0 |                 1 |                  3 |                  8 |                 0 |               1 |                    0 |       0 |                    0 |           0 |               1 |               0 |
| electrical_lead    |               0 |                 0 |                  1 |                  0 |                28 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              10 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| software_interface |               4 |                 1 |                  0 |                  4 |                 0 |               7 |                    5 |       2 |                    0 |           0 |               0 |               0 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               1 |                 1 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                   20 |           0 |               1 |               0 |
| use_error          |               0 |                 0 |                  1 |                  0 |                 0 |               2 |                    1 |       0 |                    2 |           5 |               0 |               2 |
| patient_event      |               0 |                 1 |                  4 |                  0 |                 0 |               1 |                    0 |       0 |                    0 |           0 |              28 |               4 |
| other_unclear      |               3 |                 1 |                  5 |                  0 |                 1 |               1 |                    0 |       0 |                    0 |           1 |               0 |               9 |
