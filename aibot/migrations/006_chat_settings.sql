CREATE TABLE chat_settings (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
  enabled INTEGER NOT NULL DEFAULT 0 CHECK (enabled IN (0, 1)),
  fallback_reply TEXT NOT NULL DEFAULT 'zzz',
  base_url TEXT,
  model TEXT,
  api_key_ciphertext TEXT,
  updated_at TEXT NOT NULL
);
INSERT INTO chat_settings (
  id,
  revision,
  enabled,
  fallback_reply,
  base_url,
  model,
  api_key_ciphertext,
  updated_at
)
VALUES (
  1,
  0,
  0,
  'zzz',
  NULL,
  NULL,
  NULL,
  '1970-01-01T00:00:00+00:00'
);
