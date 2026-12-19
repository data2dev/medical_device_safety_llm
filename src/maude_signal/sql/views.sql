-- Views over the cleaned reports (table `report_fields`). Rebuilt by `make data`.

-- Every cleaned report, plus `narrative`: event description, a blank line, then the
-- manufacturer narrative. Use this view rather than `report_fields`.
CREATE OR REPLACE VIEW reports AS
SELECT *, trim(event_text || chr(10) || chr(10) || mfr_text) AS narrative
FROM report_fields;

-- One row per (report, reporter-assigned product problem code).
CREATE OR REPLACE VIEW report_problems AS
SELECT mdr_report_key, "group", product_code, month, unnest(product_problems) AS problem
FROM reports;

-- Reports per device group per month of receipt, with months relative to the recall.
CREATE OR REPLACE VIEW monthly_counts AS
SELECT
    "group",
    month,
    count(*) AS reports,
    count(*) FILTER (WHERE in_recall_family) AS recall_family_reports,
    count(*) FILTER (WHERE event_type = 'Death') AS deaths,
    count(*) FILTER (WHERE event_type = 'Injury') AS injuries,
    count(*) FILTER (WHERE event_type = 'Malfunction') AS malfunctions,
    recall_date,
    datediff('month', date_trunc('month', recall_date), month) AS months_from_recall,
    -- first/last month of the window when it covers only part of the month
    (month < window_start OR last_day(month) > window_end) AS partial_month
FROM reports
GROUP BY "group", month, recall_date, window_start, window_end
ORDER BY "group", month;

-- Monthly counts of each reporter-assigned problem code (the weak labels for Phase 2).
CREATE OR REPLACE VIEW monthly_problem_counts AS
SELECT "group", month, problem, count(*) AS reports
FROM report_problems
GROUP BY ALL
ORDER BY "group", month, reports DESC;
