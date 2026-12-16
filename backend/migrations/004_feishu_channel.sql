-- 004: Feishu P2P channel metadata on conversations & source tracking on message_feedback
-- Strictly idempotent so scripts/init_db.py can re-run safely.

-- 1. Conversations: channel source and Feishu user/chat identifiers
ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS source VARCHAR(16) NOT NULL DEFAULT 'web',
    ADD COLUMN IF NOT EXISTS external_user_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS external_chat_id VARCHAR(128);

CREATE INDEX IF NOT EXISTS idx_conversations_source_ext_user_updated
    ON conversations (source, external_user_id, updated_at DESC);

-- 2. Message feedback: channel source (web | feishu)
ALTER TABLE message_feedback
    ADD COLUMN IF NOT EXISTS source VARCHAR(16) NOT NULL DEFAULT 'web';

CREATE INDEX IF NOT EXISTS idx_message_feedback_source_rating_created
    ON message_feedback (source, rating, created_at DESC);
