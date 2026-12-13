-- 002: Global app settings (default ON for VLM, page render cache, auto summary) + document source path & stage timings

CREATE TABLE IF NOT EXISTS app_settings (
    key         VARCHAR(64) PRIMARY KEY,
    value_json  JSONB NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO app_settings (key, value_json)
VALUES (
    'ingestion',
    '{
        "auto_vlm_enabled": true,
        "auto_render_pages": true,
        "auto_generate_summary": true,
        "vlm_budget_limit": 10
    }'::jsonb
)
ON CONFLICT (key) DO NOTHING;

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS source_abs_path TEXT,
    ADD COLUMN IF NOT EXISTS ingest_metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb;
