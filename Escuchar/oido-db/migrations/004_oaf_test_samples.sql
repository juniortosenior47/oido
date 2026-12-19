CREATE TABLE IF NOT EXISTS oaf_test_samples (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    feature_version VARCHAR(32) NOT NULL,
    feature_path TEXT NOT NULL,
    frame_count INTEGER NOT NULL,
    feature_count INTEGER NOT NULL,
    notes TEXT
);
