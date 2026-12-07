ALTER TABLE chat_settings
  ADD COLUMN default_character_id INTEGER REFERENCES character_cards(id) ON DELETE RESTRICT;

ALTER TABLE chat_settings
  ADD COLUMN context_tokens INTEGER NOT NULL DEFAULT 4096 CHECK (context_tokens BETWEEN 2048 AND 32768);

CREATE TABLE channel_chat_overrides (
  guild_id TEXT NOT NULL,
  channel_id TEXT NOT NULL,
  character_id INTEGER REFERENCES character_cards(id) ON DELETE RESTRICT,
  PRIMARY KEY (guild_id, channel_id),
  FOREIGN KEY (guild_id, channel_id) REFERENCES channel_allowlist(guild_id, channel_id) ON DELETE CASCADE
);
