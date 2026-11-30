
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    filename TEXT NOT NULL,

    file_hash TEXT NOT NULL UNIQUE,

    total_pages INTEGER NOT NULL
        CHECK (total_pages > 0),

    chunk_size INTEGER NOT NULL
        CHECK (chunk_size > 0),

    chunk_overlap INTEGER NOT NULL
        CHECK (
            chunk_overlap >= 0
            AND chunk_overlap < chunk_size
        ),

    embedding_model TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id UUID NOT NULL
        REFERENCES documents(id)
        ON DELETE CASCADE,

    page_number INTEGER NOT NULL
        CHECK (page_number > 0),

    chunk_index INTEGER NOT NULL
        CHECK (chunk_index >= 0),

    content TEXT NOT NULL
        CHECK (length(trim(content)) > 0),

    embedding VECTOR(768) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (document_id, page_number, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON chunks
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 64
);

ALTER TABLE chunks
ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
GENERATED ALWAYS AS (
    to_tsvector('english', content)
) STORED;


CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
ON chunks
USING GIN (search_vector);