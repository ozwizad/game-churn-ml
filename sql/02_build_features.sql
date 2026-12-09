DROP TABLE IF EXISTS features.user_d3_signals;

CREATE TABLE features.user_d3_signals AS
WITH bounds AS (
    SELECT
        DATE_TRUNC('day', MIN(event_ts)) AS min_day,
        MAX(event_ts) AS max_ts
    FROM raw.game_events
),
user_cohort AS (
    SELECT
        e.user_pseudo_id,
        MIN(e.first_touch_ts) AS install_ts
    FROM raw.game_events e
    CROSS JOIN bounds b
    GROUP BY e.user_pseudo_id, b.min_day, b.max_ts
    HAVING MIN(e.first_touch_ts) >= b.min_day
       AND MIN(e.first_touch_ts) <= b.max_ts - INTERVAL '10 days'
),
d3_ordered AS (
    SELECT
        e.user_pseudo_id,
        c.install_ts,
        e.event_date,
        e.event_ts,
        e.event_name,
        e.country,
        e.os,
        e.device_category,
        e.engagement_time_msec,
        e.event_value,
        e.board,
        EXTRACT(EPOCH FROM (
            e.event_ts - LAG(e.event_ts) OVER (
                PARTITION BY e.user_pseudo_id ORDER BY e.event_ts
            )
        )) AS gap_sec,
        ROW_NUMBER() OVER (
            PARTITION BY e.user_pseudo_id ORDER BY e.event_ts ASC
        ) AS rn_first
    FROM raw.game_events e
    INNER JOIN user_cohort c
        ON e.user_pseudo_id = c.user_pseudo_id
    WHERE e.event_ts < c.install_ts + INTERVAL '3 days'
),
d3_agg AS (
    SELECT
        user_pseudo_id,
        install_ts,
        MAX(country) FILTER (WHERE rn_first = 1) AS country,
        MAX(os) FILTER (WHERE rn_first = 1) AS os,
        MAX(device_category) FILTER (WHERE rn_first = 1) AS device_category,
        COUNT(*) AS total_events_d3,
        COUNT(DISTINCT event_date) AS active_days_d3,
        1 + COUNT(*) FILTER (WHERE gap_sec > 1800) AS session_count_d3,
        COALESCE(AVG(gap_sec) FILTER (WHERE gap_sec > 1800), 0.0) / 3600.0 AS avg_inter_session_hours_d3,
        GREATEST(
            0.0,
            EXTRACT(EPOCH FROM ((install_ts + INTERVAL '3 days') - MAX(event_ts))) / 3600.0
        ) AS hours_since_last_event_d3,
        EXTRACT(EPOCH FROM (MAX(event_ts) - MIN(event_ts))) / 3600.0 AS active_span_hours_d3,
        COALESCE(SUM(engagement_time_msec), 0) / 1000.0 AS engagement_sec_d3,
        COUNT(*) FILTER (WHERE event_name IN ('level_start_quickplay', 'level_start')) AS levels_started_d3,
        COUNT(*) FILTER (WHERE event_name IN ('level_complete_quickplay', 'level_complete')) AS levels_completed_d3,
        COUNT(*) FILTER (WHERE event_name IN ('level_fail_quickplay', 'level_fail')) AS levels_failed_d3,
        COUNT(*) FILTER (WHERE event_name IN ('level_reset_quickplay', 'level_reset')) AS levels_reset_d3,
        COUNT(*) FILTER (WHERE event_name = 'post_score') AS score_events_d3,
        COALESCE(MAX(event_value) FILTER (WHERE event_name = 'post_score'), 0.0) AS max_score_d3,
        COUNT(DISTINCT board) FILTER (WHERE board IS NOT NULL) AS distinct_boards_d3,
        COUNT(*) FILTER (WHERE event_ts < install_ts + INTERVAL '1 day') AS events_day0,
        COUNT(*) FILTER (WHERE event_ts >= install_ts + INTERVAL '1 day') AS events_day1_2
    FROM d3_ordered
    GROUP BY user_pseudo_id, install_ts
),
label_window AS (
    SELECT
        e.user_pseudo_id,
        COUNT(*) AS future_events_d4_d10,
        COALESCE(SUM(e.engagement_time_msec), 0) / 1000.0 AS future_engagement_sec_d4_d10,
        COUNT(*) FILTER (WHERE e.event_name IN ('level_start_quickplay', 'level_start')) AS future_levels_d4_d10
    FROM raw.game_events e
    INNER JOIN user_cohort c
        ON e.user_pseudo_id = c.user_pseudo_id
    WHERE e.event_ts >= c.install_ts + INTERVAL '3 days'
      AND e.event_ts < c.install_ts + INTERVAL '10 days'
    GROUP BY e.user_pseudo_id
)
SELECT
    d.user_pseudo_id,
    d.install_ts,
    d.country,
    d.os,
    d.device_category,
    d.total_events_d3,
    d.active_days_d3,
    d.session_count_d3,
    ROUND(d.avg_inter_session_hours_d3::NUMERIC, 2)::DOUBLE PRECISION AS avg_inter_session_hours_d3,
    ROUND(d.hours_since_last_event_d3::NUMERIC, 2)::DOUBLE PRECISION AS hours_since_last_event_d3,
    ROUND(d.active_span_hours_d3::NUMERIC, 2)::DOUBLE PRECISION AS active_span_hours_d3,
    ROUND(d.engagement_sec_d3::NUMERIC, 2)::DOUBLE PRECISION AS engagement_sec_d3,
    d.levels_started_d3,
    d.levels_completed_d3,
    d.levels_failed_d3,
    d.levels_reset_d3,
    COALESCE(d.levels_failed_d3::DOUBLE PRECISION / NULLIF(d.levels_started_d3, 0), 0.0) AS fail_rate_d3,
    COALESCE(d.levels_completed_d3::DOUBLE PRECISION / NULLIF(d.levels_started_d3, 0), 0.0) AS complete_rate_d3,
    COALESCE(d.levels_reset_d3::DOUBLE PRECISION / NULLIF(d.levels_started_d3, 0), 0.0) AS reset_rate_d3,
    d.score_events_d3,
    d.max_score_d3,
    d.distinct_boards_d3,
    d.events_day0,
    d.events_day1_2,
    COALESCE(d.events_day1_2::DOUBLE PRECISION / NULLIF(d.events_day0, 0), 0.0) AS activity_decay_ratio,
    CASE WHEN COALESCE(l.future_events_d4_d10, 0) = 0 THEN 1 ELSE 0 END AS is_churned,
    COALESCE(l.future_engagement_sec_d4_d10, 0.0) AS future_engagement_sec,
    COALESCE(l.future_levels_d4_d10, 0) AS future_levels_d4_d10
FROM d3_agg d
LEFT JOIN label_window l
    ON d.user_pseudo_id = l.user_pseudo_id;

ALTER TABLE features.user_d3_signals ADD PRIMARY KEY (user_pseudo_id);