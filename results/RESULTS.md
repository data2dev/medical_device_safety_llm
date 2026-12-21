# Results on the gold set

Gold set: 300 hand-labeled test reports (scheme v1). Macro-F1 averages the classes present in the gold set; the interval is a bootstrap over reports. Re-weighted = sampling weights applied, i.e. the score on the whole test period rather than on the stratified sample.

| Method        |   Macro-F1 | 95% CI    |   Accuracy |   Macro-F1 (re-weighted) | Invalid   | Cost / 1k reports   |   Seconds / 1k reports | Trained on                                                           |
|:--------------|-----------:|:----------|-----------:|-------------------------:|:----------|:--------------------|-----------------------:|:---------------------------------------------------------------------|
| keyword_rules |      0.721 | 0.64–0.78 |      0.75  |                    0.732 | 0%        | $0.00               |                    7.1 | none (rules written from the labeling guide and train-split reports) |
| tfidf_logreg  |      0.604 | 0.54–0.66 |      0.65  |                    0.58  | 0%        | $0.00               |                    0.2 | weak labels, train split, balanced sample (53,017 reports)           |
| problem_codes |      0.586 | 0.52–0.64 |      0.633 |                    0.578 | 0%        | $0.00               |                    0   | none (code map)                                                      |
| distilbert    |      0.577 | 0.51–0.63 |      0.62  |                    0.447 | 0%        | $0.00               |                   57.3 | weak labels, train split, balanced sample (11,685 reports)           |

Per-class F1:

|                    |   gold n |   keyword_rules |   tfidf_logreg |   problem_codes |   distilbert |
|:-------------------|---------:|----------------:|---------------:|----------------:|-------------:|
| battery_power      |       49 |            0.84 |           0.67 |            0.62 |         0.6  |
| physical_damage    |       53 |            0.89 |           0.68 |            0.73 |         0.58 |
| therapy_delivery   |       20 |            0.7  |           0.68 |            0.58 |         0.68 |
| sensing_readings   |       14 |            0.88 |           0.47 |            0.67 |         0.58 |
| electrical_lead    |       30 |            0.69 |           0.89 |            0.83 |         0.81 |
| wireless_comm      |       12 |            0.69 |           0.57 |            0.61 |         0.58 |
| software_interface |       23 |            0.63 |           0.26 |            0.43 |         0.24 |
| alarm              |        3 |            0.67 |           0.5  |            0.31 |         0.43 |
| migration_position |       24 |            0.71 |           0.82 |            0.67 |         0.77 |
| use_error          |       13 |            0.7  |           0.53 |            0.38 |         0.5  |
| patient_event      |       38 |            0.75 |           0.78 |            0.79 |         0.74 |
| other_unclear      |       21 |            0.51 |           0.4  |            0.41 |         0.41 |
