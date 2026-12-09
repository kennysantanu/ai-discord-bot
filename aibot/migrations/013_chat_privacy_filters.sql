ALTER TABLE chat_settings ADD COLUMN privacy_host_location
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_host_location IN (0, 1));
ALTER TABLE chat_settings ADD COLUMN privacy_email
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_email IN (0, 1));
ALTER TABLE chat_settings ADD COLUMN privacy_government_id
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_government_id IN (0, 1));
ALTER TABLE chat_settings ADD COLUMN privacy_secrets
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_secrets IN (0, 1));
ALTER TABLE chat_settings ADD COLUMN privacy_crypto_wallet
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_crypto_wallet IN (0, 1));
ALTER TABLE chat_settings ADD COLUMN privacy_discord_identity
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_discord_identity IN (0, 1));
