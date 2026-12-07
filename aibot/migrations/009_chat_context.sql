ALTER TABLE chat_settings
  ADD COLUMN context_messages INTEGER NOT NULL DEFAULT 0 CHECK (context_messages BETWEEN 0 AND 25);
