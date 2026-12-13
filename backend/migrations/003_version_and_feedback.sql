-- 003: Document logical versioning & Online Badcase Feedback Flywheel
-- 1) Document logical versioning & soft archiving (doc_key, version, is_active, supersedes_doc_id)
-- 2) Online Badcase Feedback Flywheel (message_feedback)

-- 1. Document versioning & incremental update columns
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS doc_key TEXT,
    ADD COLUMN IF NOT EXISTS version INT NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE,
    ADD COLUMN IF NOT EXISTS supersedes_doc_id UUID REFERENCES documents(id) ON DELETE SET NULL;

-- Backfill doc_key idempotently for existing documents
UPDATE documents
SET doc_key = LOWER(TRIM(BOTH '/' FROM REPLACE(COALESCE(NULLIF(rel_path, ''), file_name), '\', '/')))
WHERE doc_key IS NULL OR doc_key = '';

CREATE INDEX IF NOT EXISTS idx_documents_doc_key_active ON documents (doc_key, is_active);
CREATE INDEX IF NOT EXISTS idx_documents_is_active ON documents (is_active);

-- 2. Online Badcase Feedback Flywheel table
CREATE TABLE IF NOT EXISTS message_feedback (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id          UUID REFERENCES messages(id) ON DELETE CASCADE,
    conversation_id     UUID REFERENCES conversations(id) ON DELETE CASCADE,
    rating              SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    reason_tag          VARCHAR(64) NOT NULL DEFAULT '',
    comment             TEXT NOT NULL DEFAULT '',
    question            TEXT NOT NULL DEFAULT '',
    rewritten_query     TEXT,
    answer_snapshot     TEXT NOT NULL DEFAULT '',
    citations_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    diagnostics_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_message_feedback_msg_unique
    ON message_feedback (message_id)
    WHERE message_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_message_feedback_rating_created
    ON message_feedback (rating, created_at DESC);
