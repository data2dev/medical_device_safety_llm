# Results on the gold set

Gold set: 300 hand-labeled test reports (scheme v1). Macro-F1 averages the classes present in the gold set; the interval is a bootstrap over reports. Re-weighted = sampling weights applied, i.e. the score on the whole test period rather than on the stratified sample. Cost is what we paid (free tiers); list price is what the same tokens would cost on the paid tier. Seconds = API or compute time (LLM requests carry several reports each).

| Method                                      |   Macro-F1 | 95% CI    |   Accuracy |   Macro-F1 (re-weighted) | Invalid   | Cost / 1k reports   | List price / 1k   |   Seconds / 1k reports | Trained on                                                           |
|:--------------------------------------------|-----------:|:----------|-----------:|-------------------------:|:----------|:--------------------|:------------------|-----------------------:|:---------------------------------------------------------------------|
| llm_few_shot__gemini-gemini-3.1-flash-lite  |      0.862 | 0.82–0.90 |      0.873 |                    0.831 | 0%        | $0.00               | $0.26             |                  340.9 | none (prompted)                                                      |
| llm_zero_shot__gemini-gemini-3.1-flash-lite |      0.811 | 0.73–0.86 |      0.847 |                    0.825 | 0%        | $0.00               | $0.20             |                  374.7 | none (prompted)                                                      |
| keyword_rules                               |      0.721 | 0.64–0.78 |      0.75  |                    0.732 | 0%        | $0.00               | –                 |                    7.1 | none (rules written from the labeling guide and train-split reports) |
| tfidf_logreg                                |      0.604 | 0.54–0.66 |      0.65  |                    0.58  | 0%        | $0.00               | –                 |                    0.2 | weak labels, train split, balanced sample (53,017 reports)           |
| problem_codes                               |      0.586 | 0.52–0.64 |      0.633 |                    0.578 | 0%        | $0.00               | –                 |                    0   | none (code map)                                                      |
| distilbert                                  |      0.577 | 0.51–0.63 |      0.62  |                    0.447 | 0%        | $0.00               | –                 |                   57.3 | weak labels, train split, balanced sample (11,685 reports)           |
| knn_weak_labels                             |      0.566 | 0.50–0.62 |      0.623 |                    0.59  | 0%        | $0.00               | –                 |                        | none (retrieves weak-labeled train reports)                          |

Per-class F1:

|                    |   gold n |   llm_few_shot__gemini-gemini-3.1-flash-lite |   llm_zero_shot__gemini-gemini-3.1-flash-lite |   keyword_rules |   tfidf_logreg |   problem_codes |   distilbert |   knn_weak_labels |
|:-------------------|---------:|---------------------------------------------:|----------------------------------------------:|----------------:|---------------:|----------------:|-------------:|------------------:|
| battery_power      |       49 |                                         0.95 |                                          0.96 |            0.84 |           0.67 |            0.62 |         0.6  |              0.68 |
| physical_damage    |       53 |                                         0.93 |                                          0.93 |            0.89 |           0.68 |            0.73 |         0.58 |              0.72 |
| therapy_delivery   |       20 |                                         0.84 |                                          0.7  |            0.7  |           0.68 |            0.58 |         0.68 |              0.57 |
| sensing_readings   |       14 |                                         0.88 |                                          0.83 |            0.88 |           0.47 |            0.67 |         0.58 |              0.42 |
| electrical_lead    |       30 |                                         0.89 |                                          0.89 |            0.69 |           0.89 |            0.83 |         0.81 |              0.9  |
| wireless_comm      |       12 |                                         0.82 |                                          0.82 |            0.69 |           0.57 |            0.61 |         0.58 |              0.53 |
| software_interface |       23 |                                         0.84 |                                          0.85 |            0.63 |           0.26 |            0.43 |         0.24 |              0.3  |
| alarm              |        3 |                                         1    |                                          0.8  |            0.67 |           0.5  |            0.31 |         0.43 |              0.36 |
| migration_position |       24 |                                         0.86 |                                          0.88 |            0.71 |           0.82 |            0.67 |         0.77 |              0.65 |
| use_error          |       13 |                                         0.83 |                                          0.7  |            0.7  |           0.53 |            0.38 |         0.5  |              0.53 |
| patient_event      |       38 |                                         0.87 |                                          0.83 |            0.75 |           0.78 |            0.79 |         0.74 |              0.64 |
| other_unclear      |       21 |                                         0.63 |                                          0.55 |            0.51 |           0.4  |            0.41 |         0.41 |              0.49 |
