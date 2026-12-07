CREATE TABLE guild_channels (
  guild_id TEXT NOT NULL,
  channel_id TEXT NOT NULL,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,
  category_id TEXT,
  category_name TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (guild_id, channel_id)
);
CREATE TABLE channel_allowlist (
  guild_id TEXT NOT NULL,
  channel_id TEXT NOT NULL,
  added_at TEXT NOT NULL,
  added_by TEXT NOT NULL,
  PRIMARY KEY (guild_id, channel_id)
);
