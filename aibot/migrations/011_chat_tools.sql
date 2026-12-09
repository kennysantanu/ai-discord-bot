ALTER TABLE chat_settings
  ADD COLUMN tools_enabled INTEGER NOT NULL DEFAULT 0 CHECK (tools_enabled IN (0, 1));

ALTER TABLE chat_settings
  ADD COLUMN tool_turn_timeout_s INTEGER NOT NULL DEFAULT 30 CHECK (tool_turn_timeout_s BETWEEN 17 AND 30);

ALTER TABLE chat_settings
  ADD COLUMN web_search_timeout_s INTEGER NOT NULL DEFAULT 4 CHECK (web_search_timeout_s IN (3, 4));

ALTER TABLE chat_settings
  ADD COLUMN tool_output_bytes INTEGER NOT NULL DEFAULT 2048 CHECK (tool_output_bytes BETWEEN 512 AND 3072);

ALTER TABLE chat_settings
  ADD COLUMN web_search_max_results INTEGER NOT NULL DEFAULT 4 CHECK (web_search_max_results BETWEEN 1 AND 6);

ALTER TABLE chat_settings
  ADD COLUMN web_search_requests_per_minute INTEGER NOT NULL DEFAULT 12 CHECK (web_search_requests_per_minute BETWEEN 1 AND 30);

CREATE TABLE channel_chat_tools (
  guild_id TEXT NOT NULL,
  channel_id TEXT NOT NULL,
  tool_name TEXT NOT NULL CHECK (length(trim(tool_name)) > 0),
  PRIMARY KEY (guild_id, channel_id, tool_name),
  FOREIGN KEY (guild_id, channel_id) REFERENCES channel_allowlist(guild_id, channel_id) ON DELETE CASCADE
);
