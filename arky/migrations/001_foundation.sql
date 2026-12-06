CREATE TABLE config (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE features (
  key TEXT PRIMARY KEY,
  desired INTEGER NOT NULL CHECK (desired IN (0,1)),
  revision INTEGER NOT NULL DEFAULT 0,
  applied_revision INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','applied','failed','disabled')),
  reason TEXT
);
CREATE TABLE persona (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  name TEXT NOT NULL,
  system_prompt TEXT NOT NULL,
  examples_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE guild_settings (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  discord_id TEXT NOT NULL UNIQUE,
  ambient INTEGER NOT NULL DEFAULT 0 CHECK (ambient IN (0,1))
);
CREATE TABLE audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  target TEXT NOT NULL,
  change_json TEXT NOT NULL
);
CREATE INDEX idx_audit_log_at ON audit_log(at);
