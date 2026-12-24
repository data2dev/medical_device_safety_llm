# TF-IDF + logistic regression: time-ordered k-fold

Mean macro-F1 **0.781** (SD 0.112, range 0.583–0.843) over 5 folds, scored against the **weak labels** (reporters' problem codes), not the hand-labeled gold set. Do not compare it with the gold-set scores in `report.md`.

Each fold trains on the earlier months of every device group's train period and is scored on the next block of months, with one unused month between them. C is picked inside each fold. The balanced test sample caps each class and device group, like the training sample; "all" scores every weak-labeled report in the block, about as they arrive (identical narratives counted once).

|   Fold |   Train rows |   C |   Test rows (balanced) |   Macro-F1 |   Accuracy |   Test rows (all) |   Macro-F1 (all) |   Accuracy (all) |
|-------:|-------------:|----:|-----------------------:|-----------:|-----------:|------------------:|-----------------:|-----------------:|
|      1 |       16,187 |  10 |                 10,938 |      0.583 |      0.574 |            51,103 |            0.527 |            0.465 |
|      2 |       33,923 |  10 |                 10,381 |      0.808 |      0.807 |            52,280 |            0.742 |            0.687 |
|      3 |       45,233 |  10 |                 10,163 |      0.827 |      0.816 |            59,531 |            0.751 |            0.743 |
|      4 |       48,244 |  10 |                 10,061 |      0.843 |      0.851 |            65,298 |            0.771 |            0.817 |
|      5 |       50,621 |  10 |                 10,009 |      0.843 |      0.855 |            48,706 |            0.79  |            0.801 |

Macro-F1 per device group, balanced sample (test months):

|               | fold 1                    | fold 2                    | fold 3                    | fold 4                    | fold 5                    |
|:--------------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|
| abbott_scs    | 0.85 (2022-02 to 2022-08) | 0.78 (2022-09 to 2023-03) | 0.71 (2023-04 to 2023-10) | 0.72 (2023-11 to 2024-05) | 0.80 (2024-06 to 2024-12) |
| bsc_pacemaker | 0.59 (2020-01 to 2020-07) | 0.58 (2020-08 to 2021-02) | 0.60 (2021-03 to 2021-09) | 0.67 (2021-10 to 2022-04) | 0.71 (2022-05 to 2022-11) |
| minimed600    | 0.25 (2018-06 to 2018-12) | 0.67 (2019-01 to 2019-07) | 0.68 (2019-08 to 2020-02) | 0.71 (2020-03 to 2020-09) | 0.69 (2020-10 to 2021-04) |

F1 per class, balanced sample (test reports):

|                    | fold 1      | fold 2      | fold 3      | fold 4      | fold 5      |
|:-------------------|:------------|:------------|:------------|:------------|:------------|
| battery_power      | 0.62 (1500) | 0.85 (1500) | 0.81 (1500) | 0.86 (1500) | 0.91 (1500) |
| physical_damage    | 0.51 (820)  | 0.68 (840)  | 0.77 (826)  | 0.81 (825)  | 0.70 (749)  |
| therapy_delivery   | 0.73 (1227) | 0.86 (1170) | 0.84 (1139) | 0.88 (1198) | 0.89 (1165) |
| sensing_readings   | 0.78 (607)  | 0.90 (639)  | 0.94 (653)  | 0.94 (769)  | 0.96 (836)  |
| electrical_lead    | 0.66 (1218) | 0.89 (1195) | 0.90 (1152) | 0.91 (1218) | 0.90 (1217) |
| wireless_comm      | 0.58 (1033) | 0.72 (823)  | 0.72 (894)  | 0.76 (806)  | 0.78 (745)  |
| software_interface | 0.27 (607)  | 0.71 (503)  | 0.87 (506)  | 0.86 (511)  | 0.86 (507)  |
| alarm              | 0.19 (500)  | 0.92 (502)  | 0.93 (502)  | 0.92 (503)  | 0.94 (515)  |
| migration_position | 0.85 (675)  | 0.87 (613)  | 0.88 (576)  | 0.88 (596)  | 0.90 (583)  |
| use_error          | 0.79 (444)  | 0.81 (288)  | 0.82 (280)  | 0.86 (282)  | 0.83 (245)  |
| patient_event      | 0.72 (1500) | 0.78 (1500) | 0.75 (1324) | 0.84 (1404) | 0.80 (1446) |
| other_unclear      | 0.29 (807)  | 0.69 (808)  | 0.68 (811)  | 0.58 (449)  | 0.65 (501)  |
