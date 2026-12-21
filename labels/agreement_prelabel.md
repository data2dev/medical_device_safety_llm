# Label agreement: `claude_v1.csv` vs `amit_gold.csv`

- Reports labeled in both: **300**
- Raw agreement: **98.7%**
- Cohen's kappa: **0.985** (95% bootstrap interval 0.970 to 0.996)

## Per class

| class              |   first |   second |   both |   agreement |
|:-------------------|--------:|---------:|-------:|------------:|
| battery_power      |      50 |       49 |     49 |       0.99  |
| physical_damage    |      53 |       53 |     53 |       1     |
| therapy_delivery   |      21 |       20 |     20 |       0.976 |
| sensing_readings   |      14 |       14 |     14 |       1     |
| electrical_lead    |      30 |       30 |     30 |       1     |
| wireless_comm      |      13 |       12 |     12 |       0.96  |
| software_interface |      23 |       23 |     23 |       1     |
| alarm              |       3 |        3 |      3 |       1     |
| migration_position |      24 |       24 |     24 |       1     |
| use_error          |      12 |       13 |     12 |       0.96  |
| patient_event      |      39 |       38 |     38 |       0.987 |
| other_unclear      |      18 |       21 |     18 |       0.923 |

## Confusion (rows: first file, columns: second file)

| label_a            |   battery_power |   physical_damage |   therapy_delivery |   sensing_readings |   electrical_lead |   wireless_comm |   software_interface |   alarm |   migration_position |   use_error |   patient_event |   other_unclear |
|:-------------------|----------------:|------------------:|-------------------:|-------------------:|------------------:|----------------:|---------------------:|--------:|---------------------:|------------:|----------------:|----------------:|
| battery_power      |              49 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| physical_damage    |               0 |                53 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| therapy_delivery   |               0 |                 0 |                 20 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               1 |
| sensing_readings   |               0 |                 0 |                  0 |                 14 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| electrical_lead    |               0 |                 0 |                  0 |                  0 |                30 |               0 |                    0 |       0 |                    0 |           0 |               0 |               0 |
| wireless_comm      |               0 |                 0 |                  0 |                  0 |                 0 |              12 |                    0 |       0 |                    0 |           1 |               0 |               0 |
| software_interface |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                   23 |       0 |                    0 |           0 |               0 |               0 |
| alarm              |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       3 |                    0 |           0 |               0 |               0 |
| migration_position |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                   24 |           0 |               0 |               0 |
| use_error          |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |          12 |               0 |               0 |
| patient_event      |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |              38 |               1 |
| other_unclear      |               0 |                 0 |                  0 |                  0 |                 0 |               0 |                    0 |       0 |                    0 |           0 |               0 |              18 |

## Disagreements

|   mdr_report_key | label_a          | label_b       |
|-----------------:|:-----------------|:--------------|
|         21308717 | wireless_comm    | use_error     |
|         16565257 | therapy_delivery | other_unclear |
|         22379506 | battery_power    | other_unclear |
|         22188219 | patient_event    | other_unclear |
