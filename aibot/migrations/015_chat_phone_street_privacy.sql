ALTER TABLE chat_settings ADD COLUMN privacy_phone
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_phone IN (0, 1));

ALTER TABLE chat_settings ADD COLUMN privacy_street_address
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_street_address IN (0, 1));
