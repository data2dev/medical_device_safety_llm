# llm_rag__gemini-gemini-3.1-flash-lite

RAG: the zero-shot prompt plus, per report, the 4 most similar train-split reports (all-MiniLM-L6-v2 + FAISS, same device group) with their weak labels. Model gemini/gemini-3.1-flash-lite (gemini-3.1-flash-lite), temperature 0, prompt v1, about 10.0 reports per request.

- Gold reports: 300; macro-F1 **0.846** (95% CI 0.794–0.885); accuracy 0.857
- Re-weighted to the test population: macro-F1 0.865, accuracy 0.929
- Prediction matches the primary or the secondary gold label: 0.883
- Invalid outputs: 0.0%
- Trained on: none (retrieves weak-labeled train reports)

## Per class

| class              |   precision |   recall |    f1 |   support |   predicted |
|:-------------------|------------:|---------:|------:|----------:|------------:|
| battery_power      |       0.922 |    0.959 | 0.94  |        49 |          51 |
| physical_damage    |       0.788 |    0.981 | 0.874 |        53 |          66 |
| therapy_delivery   |       0.773 |    0.85  | 0.81  |        20 |          22 |
| sensing_readings   |       1     |    0.857 | 0.923 |        14 |          12 |
| electrical_lead    |       0.96  |    0.8   | 0.873 |        30 |          25 |
| wireless_comm      |       0.909 |    0.833 | 0.87  |        12 |          11 |
| software_interface |       0.947 |    0.783 | 0.857 |        23 |          19 |
| alarm              |       1     |    1     | 1     |         3 |           3 |
| migration_position |       0.905 |    0.792 | 0.844 |        24 |          21 |
| use_error          |       0.727 |    0.615 | 0.667 |        13 |          11 |
| patient_event      |       0.818 |    0.947 | 0.878 |        38 |          44 |
| other_unclear      |       0.733 |    0.524 | 0.611 |        21 |          15 |

## Per device group

|               |   n |   macro_f1 |   accuracy |
|:--------------|----:|-----------:|-----------:|
| abbott_scs    | 100 |      0.84  |       0.88 |
| bsc_pacemaker | 100 |      0.731 |       0.81 |
| minimed600    | 100 |      0.806 |       0.88 |

## Confusion matrix (rows = gold, columns = prediction)

| gold               |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              47 |                 1 |                  1 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| physical_damage    |               0 |                52 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 17 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           1 |               2 |               0 |
| sensing_readings   |               0 |                 1 |                  1 |                 12 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| electrical_lead    |               0 |                 4 |                  0 |                  0 |                24 |               0 |                    0 |       0 |                    1 |           0 |               1 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 1 |              10 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| software_interface |               2 |                 1 |                  0 |                  0 |                 0 |               0 |                   18 |       0 |                    0 |           0 |               0 |               2 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               0 |                 3 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   19 |           0 |               2 |               0 |
| use_error          |               1 |                 1 |                  0 |                  0 |                 0 |               1 |                    0 |       0 |                    1 |           8 |               0 |               1 |
| patient_event      |               0 |                 2 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              36 |               0 |
| other_unclear      |               1 |                 1 |                  3 |                  0 |                 0 |               0 |                    1 |       0 |                    0 |           1 |               3 |              11 |
