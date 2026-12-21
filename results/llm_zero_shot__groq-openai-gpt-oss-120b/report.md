# llm_zero_shot__groq-openai-gpt-oss-120b

Zero-shot: labeling-guide rules and class definitions in the prompt. Model groq/openai/gpt-oss-120b (openai/gpt-oss-120b), temperature 0, prompt v1, about 8.8 reports per request.

- Gold reports: 300; macro-F1 **0.732** (95% CI 0.658–0.803); accuracy 0.807
- Re-weighted to the test population: macro-F1 0.711, accuracy 0.888
- Prediction matches the primary or the secondary gold label: 0.823
- Invalid outputs: 0.0%
- Trained on: none (prompted)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.885 |    0.939 | 0.911 |        49 |          52 |
| physical_damage    |       0.8   |    0.981 | 0.881 |        53 |          65 |
| therapy_delivery   |       0.636 |    0.7   | 0.667 |        20 |          22 |
| sensing_readings   |       1     |    0.5   | 0.667 |        14 |           7 |
| electrical_lead    |       0.75  |    0.8   | 0.774 |        30 |          32 |
| wireless_comm      |       0.846 |    0.917 | 0.88  |        12 |          13 |
| software_interface |       0.882 |    0.652 | 0.75  |        23 |          17 |
| alarm              |       0.333 |    0.333 | 0.333 |         3 |           3 |
| migration_position |       0.826 |    0.792 | 0.809 |        24 |          23 |
| use_error          |       0.667 |    0.462 | 0.545 |        13 |           9 |
| patient_event      |       0.868 |    0.868 | 0.868 |        38 |          38 |
| other_unclear      |       0.737 |    0.667 | 0.7   |        21 |          19 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.75  |       0.84 |
| bsc_pacemaker | 100 |      0.665 |       0.74 |
| minimed600    | 100 |      0.727 |       0.84 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              46 |                 0 |                  0 |                  0 |                 1 |               0 |                    0 |       0 |                    0 |           1 |               0 |               1 |
| physical_damage    |               0 |                52 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 14 |                  0 |                 4 |               0 |                    0 |       0 |                    1 |           0 |               0 |               1 |
| sensing_readings   |               0 |                 1 |                  2 |                  7 |                 2 |               0 |                    0 |       0 |                    0 |           0 |               2 |               0 |
| electrical_lead    |               1 |                 3 |                  1 |                  0 |                24 |               0 |                    0 |       0 |                    1 |           0 |               0 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 0 |              11 |                    0 |       0 |                    0 |           1 |               0 |               0 |
| software_interface |               1 |                 2 |                  1 |                  0 |                 0 |               1 |                   15 |       2 |                    0 |           0 |               1 |               0 |
| alarm              |               0 |                 1 |                  0 |                  0 |                 0 |               0 |                    1 |       1 |                    0 |           0 |               0 |               0 |
| migration_position |               2 |                 1 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   19 |           1 |               0 |               1 |
| use_error          |               1 |                 2 |                  0 |                  0 |                 1 |               1 |                    1 |       0 |                    1 |           6 |               0 |               0 |
| patient_event      |               0 |                 3 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              33 |               2 |
| other_unclear      |               1 |                 0 |                  4 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               2 |              14 |
