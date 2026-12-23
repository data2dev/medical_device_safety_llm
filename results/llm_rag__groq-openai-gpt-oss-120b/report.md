# llm_rag__groq-openai-gpt-oss-120b

RAG: the zero-shot prompt plus, per report, the 4 most similar train-split reports (all-MiniLM-L6-v2 + FAISS, same device group) with their weak labels. Model groq/openai/gpt-oss-120b (openai/gpt-oss-120b), temperature 0, prompt v1, about 3.1 reports per request.

- Gold reports: 300; macro-F1 **0.807** (95% CI 0.749–0.857); accuracy 0.853
- Re-weighted to the test population: macro-F1 0.779, accuracy 0.900
- Prediction matches the primary or the secondary gold label: 0.870
- Invalid outputs: 0.0%
- Trained on: none (retrieves weak-labeled train reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.904 |    0.959 | 0.931 |        49 |          52 |
| physical_damage    |       0.828 |    1     | 0.906 |        53 |          64 |
| therapy_delivery   |       0.692 |    0.9   | 0.783 |        20 |          26 |
| sensing_readings   |       1     |    0.714 | 0.833 |        14 |          10 |
| electrical_lead    |       1     |    0.833 | 0.909 |        30 |          25 |
| wireless_comm      |       0.75  |    1     | 0.857 |        12 |          16 |
| software_interface |       0.882 |    0.652 | 0.75  |        23 |          17 |
| alarm              |       0.5   |    1     | 0.667 |         3 |           6 |
| migration_position |       0.909 |    0.833 | 0.87  |        24 |          22 |
| use_error          |       0.778 |    0.538 | 0.636 |        13 |           9 |
| patient_event      |       0.897 |    0.921 | 0.909 |        38 |          39 |
| other_unclear      |       0.786 |    0.524 | 0.629 |        21 |          14 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.771 |       0.86 |
| bsc_pacemaker | 100 |      0.787 |       0.85 |
| minimed600    | 100 |      0.738 |       0.85 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              47 |                 1 |                  0 |                  0 |                 0 |               0 |                    1 |       0 |                    0 |           0 |               0 |               0 |
| physical_damage    |               0 |                53 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 18 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               1 |               1 |
| sensing_readings   |               0 |                 1 |                  1 |                 10 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               1 |               0 |
| electrical_lead    |               1 |                 2 |                  1 |                  0 |                25 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 0 |              12 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| software_interface |               1 |                 1 |                  1 |                  0 |                 0 |               2 |                   15 |       3 |                    0 |           0 |               0 |               0 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               1 |                 2 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   20 |           0 |               0 |               1 |
| use_error          |               1 |                 2 |                  0 |                  0 |                 0 |               1 |                    0 |       0 |                    2 |           7 |               0 |               0 |
| patient_event      |               0 |                 1 |                  2 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              35 |               0 |
| other_unclear      |               1 |                 1 |                  3 |                  0 |                 0 |               1 |                    1 |       0 |                    0 |           1 |               2 |              11 |
