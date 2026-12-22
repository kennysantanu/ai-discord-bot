CREATE TABLE reaction_role_boards (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL,
  channel_id TEXT NOT NULL,
  message_id TEXT,
  title TEXT NOT NULL,
  description TEXT NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
  revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 0),
  applied_revision INTEGER NOT NULL DEFAULT 0 CHECK (applied_revision >= 0),
  staged_edit_json TEXT,
  delete_requested INTEGER NOT NULL DEFAULT 0 CHECK (delete_requested IN (0, 1)),
  state TEXT NOT NULL DEFAULT 'posting' CHECK (
    state IN ('posting', 'syncing', 'active', 'paused', 'deleting', 'invalid', 'error')
  ),
  warning_code TEXT,
  warning_detail TEXT,
  create_key TEXT NOT NULL UNIQUE,
  post_history_after TEXT,
  post_nonce TEXT,
  post_attempt_state TEXT CHECK (
    post_attempt_state IS NULL OR post_attempt_state IN ('uncertain', 'lookup_empty', 'confirmed')
  ),
  retry_request_id INTEGER NOT NULL DEFAULT 0 CHECK (retry_request_id >= 0),
  retry_acked_id INTEGER NOT NULL DEFAULT 0 CHECK (retry_acked_id >= 0),
  obsolete_seeds_json TEXT NOT NULL DEFAULT '[]',
  needs_seed_repair INTEGER NOT NULL DEFAULT 0 CHECK (needs_seed_repair IN (0, 1)),
  needs_catchup INTEGER NOT NULL DEFAULT 0 CHECK (needs_catchup IN (0, 1)),
  catchup_revision INTEGER NOT NULL DEFAULT 0 CHECK (catchup_revision >= 0),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (guild_id, channel_id, message_id)
);

CREATE INDEX idx_reaction_role_boards_guild_enabled
  ON reaction_role_boards (guild_id, enabled);

CREATE TABLE reaction_role_bindings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  board_id INTEGER NOT NULL REFERENCES reaction_role_boards(id) ON DELETE CASCADE,
  position INTEGER NOT NULL CHECK (position BETWEEN 0 AND 19),
  emoji_key TEXT NOT NULL,
  emoji_value TEXT NOT NULL,
  role_id TEXT NOT NULL,
  require_fresh_add INTEGER NOT NULL DEFAULT 0 CHECK (require_fresh_add IN (0, 1)),
  warning_code TEXT,
  warning_detail TEXT,
  updated_at TEXT NOT NULL,
  UNIQUE (board_id, emoji_key)
);

CREATE INDEX idx_reaction_role_bindings_board_position
  ON reaction_role_bindings (board_id, position);

CREATE TABLE reaction_role_member_roles (
  guild_id TEXT NOT NULL,
  member_id TEXT NOT NULL,
  role_id TEXT NOT NULL,
  ownership TEXT NOT NULL CHECK (ownership IN ('preexisting', 'module')),
  confirmed INTEGER NOT NULL DEFAULT 0 CHECK (confirmed IN (0, 1)),
  joined_at TEXT,
  pending_action TEXT CHECK (pending_action IS NULL OR pending_action IN ('add', 'remove')),
  pending_joined_at TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (member_id, role_id)
);

CREATE INDEX idx_reaction_role_member_roles_pending
  ON reaction_role_member_roles (guild_id, pending_action)
  WHERE pending_action IS NOT NULL;

CREATE INDEX idx_reaction_role_member_roles_guild_member
  ON reaction_role_member_roles (guild_id, member_id);

CREATE TABLE reaction_role_sources (
  binding_id INTEGER NOT NULL REFERENCES reaction_role_bindings(id) ON DELETE CASCADE,
  member_id TEXT NOT NULL,
  role_id TEXT NOT NULL,
  kinds INTEGER NOT NULL CHECK (kinds IN (1, 2, 3)),
  created_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  PRIMARY KEY (binding_id, member_id),
  FOREIGN KEY (member_id, role_id)
    REFERENCES reaction_role_member_roles(member_id, role_id)
    ON DELETE CASCADE
);

CREATE INDEX idx_reaction_role_sources_member_role
  ON reaction_role_sources (member_id, role_id);

CREATE TABLE guild_roles (
  guild_id TEXT NOT NULL,
  role_id TEXT NOT NULL,
  name TEXT NOT NULL,
  color INTEGER NOT NULL DEFAULT 0,
  position INTEGER NOT NULL DEFAULT 0,
  eligible INTEGER NOT NULL DEFAULT 0 CHECK (eligible IN (0, 1)),
  eligibility_reason TEXT,
  unlocked_channels_json TEXT NOT NULL DEFAULT '[]',
  updated_at TEXT NOT NULL,
  PRIMARY KEY (guild_id, role_id)
);

CREATE TABLE guild_emojis (
  guild_id TEXT NOT NULL,
  emoji_id TEXT NOT NULL,
  name TEXT NOT NULL,
  animated INTEGER NOT NULL DEFAULT 0 CHECK (animated IN (0, 1)),
  available INTEGER NOT NULL DEFAULT 1 CHECK (available IN (0, 1)),
  usable INTEGER NOT NULL DEFAULT 1 CHECK (usable IN (0, 1)),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (guild_id, emoji_id)
);

ALTER TABLE bot_status ADD COLUMN reaction_roles_catalog_updated_at TEXT;

ALTER TABLE bot_status ADD COLUMN reaction_roles_catalog_ready
  INTEGER NOT NULL DEFAULT 0 CHECK (reaction_roles_catalog_ready IN (0, 1));

ALTER TABLE bot_status ADD COLUMN members_intent_status
  TEXT NOT NULL DEFAULT 'off' CHECK (members_intent_status IN ('enabled', 'off', 'dropped'));
