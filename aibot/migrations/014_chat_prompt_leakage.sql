ALTER TABLE chat_settings ADD COLUMN privacy_prompt_leakage
    INTEGER NOT NULL DEFAULT 1 CHECK (privacy_prompt_leakage IN (0, 1));
