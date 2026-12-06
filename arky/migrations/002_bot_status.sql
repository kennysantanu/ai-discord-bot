CREATE TABLE bot_status (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  started_at TEXT NOT NULL,
  last_beat_at TEXT,
  guild_id TEXT,
  command_count INTEGER NOT NULL DEFAULT 0,
  version TEXT NOT NULL,
  gateway_connected INTEGER NOT NULL DEFAULT 0 CHECK (gateway_connected IN (0, 1)),
  last_reconcile_at TEXT
);
