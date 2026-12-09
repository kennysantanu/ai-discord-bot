UPDATE chat_settings
SET context_messages = 10
WHERE context_messages = 0
  AND updated_at = '1970-01-01T00:00:00+00:00'
  AND revision = 0;
