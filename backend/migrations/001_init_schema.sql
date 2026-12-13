-- MES-RAG Initial Schema for ParadeDB (PostgreSQL 16 + pgvector + pg_search)
-- Vector dimension matches config/models.yaml -> models.embedding.dimensions (1024 for baai/bge-m3)

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

-- 1. Notebooks
CREATE TABLE IF NOT EXISTS notebooks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            VARCHAR(128) NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. Documents
CREATE TABLE IF NOT EXISTS documents (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sha256              CHAR(64) NOT NULL UNIQUE,
    file_name           VARCHAR(255) NOT NULL,
    rel_path            TEXT NOT NULL,
    category            VARCHAR(128) NOT NULL DEFAULT '未分类',
    file_ext            VARCHAR(16) NOT NULL,
    file_size_bytes     BIGINT NOT NULL DEFAULT 0,
    page_count          INT NOT NULL DEFAULT 0,
    status              VARCHAR(32) NOT NULL DEFAULT 'queued',
    error_message       TEXT,
    vlm_enabled         BOOLEAN NOT NULL DEFAULT TRUE,
    vlm_budget_limit    INT NOT NULL DEFAULT 40,
    vlm_pages_used      INT NOT NULL DEFAULT 0,
    parser_provider     VARCHAR(64) NOT NULL DEFAULT 'local_docling',
    preview_json        JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_category ON documents (category);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);

CREATE TABLE IF NOT EXISTS notebook_documents (
    notebook_id     UUID NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    added_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (notebook_id, doc_id)
);

-- 3. Document Pages & Visual Assets
CREATE TABLE IF NOT EXISTS document_pages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id              UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no             INT NOT NULL,
    page_title          VARCHAR(255) NOT NULL DEFAULT '',
    group_id            VARCHAR(128),
    page_type           VARCHAR(32) NOT NULL DEFAULT 'text',
    raw_char_count      INT NOT NULL DEFAULT 0,
    is_vlm_candidate    BOOLEAN NOT NULL DEFAULT FALSE,
    vlm_triage_keep     BOOLEAN,
    vlm_triage_reason   VARCHAR(128),
    vlm_parsed          BOOLEAN NOT NULL DEFAULT FALSE,
    thumb_rel_path      TEXT,
    image_rel_path      TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, page_no)
);

CREATE INDEX IF NOT EXISTS idx_doc_pages_doc_group ON document_pages (doc_id, group_id);

-- 4. Chunks (Vector + BM25 Hybrid Search Core)
CREATE TABLE IF NOT EXISTS chunks (
    id                  BIGSERIAL PRIMARY KEY,
    doc_id              UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index         INT NOT NULL,
    chunk_type          VARCHAR(16) NOT NULL DEFAULT 'text',
    content             TEXT NOT NULL,
    code_tokens         TEXT NOT NULL DEFAULT '',
    section_path        TEXT NOT NULL DEFAULT '',
    locator_type        VARCHAR(16) NOT NULL DEFAULT 'page',
    locator_label       VARCHAR(128) NOT NULL DEFAULT '',
    page_numbers        INT[] NOT NULL DEFAULT '{}',
    primary_page_no     INT,
    group_id            VARCHAR(128),
    image_rel_path      TEXT,
    category            VARCHAR(128) NOT NULL DEFAULT '未分类',
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding           VECTOR(1024),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks (category);
CREATE INDEX IF NOT EXISTS idx_chunks_group_id ON chunks (doc_id, group_id);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Verified on ParadeDB pg_search 0.27.1: jieba (Chinese + preserved codes) + whitespace (exact code_tokens)
CREATE INDEX IF NOT EXISTS idx_chunks_bm25 ON chunks
    USING bm25 (
        id,
        (content::pdb.jieba),
        (code_tokens::pdb.whitespace),
        doc_id,
        category,
        chunk_type
    )
    WITH (key_field = 'id');

-- 5. Conversations & Messages
CREATE TABLE IF NOT EXISTS conversations (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    notebook_id         UUID REFERENCES notebooks(id) ON DELETE SET NULL,
    title               VARCHAR(255) NOT NULL DEFAULT '新对话',
    scope_filter        JSONB NOT NULL DEFAULT '{"mode":"all"}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id     UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role                VARCHAR(16) NOT NULL,
    content             TEXT NOT NULL,
    rewritten_query     TEXT,
    rejected            BOOLEAN NOT NULL DEFAULT FALSE,
    reject_stage        VARCHAR(32),
    citations_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    diagnostics_json    JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages (conversation_id, created_at);

-- 6. Notes (Chat Clips / Templates / Mermaid / Quiz)
CREATE TABLE IF NOT EXISTS notes (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    notebook_id         UUID REFERENCES notebooks(id) ON DELETE SET NULL,
    title               VARCHAR(255) NOT NULL,
    note_type           VARCHAR(32) NOT NULL,
    content_md          TEXT NOT NULL DEFAULT '',
    structured_json     JSONB,
    mermaid_code        TEXT,
    source_doc_ids      UUID[] NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 7. Async Jobs (ARQ + SSE progress)
CREATE TABLE IF NOT EXISTS async_jobs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    arq_job_id          VARCHAR(128),
    queue_name          VARCHAR(32) NOT NULL,
    job_type            VARCHAR(32) NOT NULL,
    target_id           UUID,
    status              VARCHAR(32) NOT NULL DEFAULT 'queued',
    stage               VARCHAR(64) NOT NULL DEFAULT '',
    progress_pct        INT NOT NULL DEFAULT 0,
    detail_json         JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_async_jobs_target ON async_jobs (target_id, created_at DESC);

-- 9. LLM Usage Logs (Cost & Latency Observability)
CREATE TABLE IF NOT EXISTS llm_usage_logs (
    id                  BIGSERIAL PRIMARY KEY,
    trace_id            VARCHAR(64),
    scene               VARCHAR(64) NOT NULL,
    model_role          VARCHAR(32) NOT NULL,
    provider            VARCHAR(64) NOT NULL,
    model_name          VARCHAR(128) NOT NULL,
    prompt_tokens       INT NOT NULL DEFAULT 0,
    completion_tokens   INT NOT NULL DEFAULT 0,
    latency_ms          INT NOT NULL DEFAULT 0,
    estimated_cost_cny  NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_usage_logs_created ON llm_usage_logs (created_at DESC);
