CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS features;

CREATE TABLE IF NOT EXISTS raw.game_events (
    event_date DATE,
    event_ts TIMESTAMPTZ,
    first_touch_ts TIMESTAMPTZ,
    event_name TEXT,
    user_pseudo_id TEXT,
    country TEXT,
    os TEXT,
    device_category TEXT,
    engagement_time_msec BIGINT,
    event_value DOUBLE PRECISION,
    board TEXT
);