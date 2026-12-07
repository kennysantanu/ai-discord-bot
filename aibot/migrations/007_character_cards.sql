CREATE TABLE character_cards (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  source_spec TEXT NOT NULL,
  normalizer_version INTEGER NOT NULL CHECK (normalizer_version >= 1),
  definition_json TEXT NOT NULL,
  import_hash TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL
);
