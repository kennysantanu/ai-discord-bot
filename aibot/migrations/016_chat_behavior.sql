ALTER TABLE chat_settings ADD COLUMN reply_trigger_enabled
    INTEGER NOT NULL DEFAULT 1 CHECK (reply_trigger_enabled IN (0, 1));

ALTER TABLE chat_settings ADD COLUMN ack_reaction_enabled
    INTEGER NOT NULL DEFAULT 1 CHECK (ack_reaction_enabled IN (0, 1));

ALTER TABLE chat_settings ADD COLUMN typing_indicator_enabled
    INTEGER NOT NULL DEFAULT 1 CHECK (typing_indicator_enabled IN (0, 1));

ALTER TABLE chat_settings ADD COLUMN ack_emoji
    TEXT NOT NULL DEFAULT '👀' CHECK (
        typeof(ack_emoji) = 'text' AND length(ack_emoji) BETWEEN 1 AND 64
    );
