INSERT INTO character_cards (
  name,
  source_spec,
  normalizer_version,
  definition_json,
  import_hash,
  created_at
) VALUES (
  'Assistant',
  'builtin',
  1,
  '{"creator_metadata":{"character_version":"","creator":"","creator_notes":"","nickname":"","tags":[]},"description":"","examples":[],"greetings":{"alternate_greetings":[],"first_mes":""},"lore_entries":[],"personality":"","post_history_instructions":"","scenario":"","system_prompt":"","unrecognized_examples":[],"warnings":[]}',
  'builtin:default',
  strftime('%Y-%m-%dT%H:%M:%S+00:00', 'now')
);

UPDATE chat_settings
SET default_character_id = (
  SELECT id FROM character_cards WHERE import_hash = 'builtin:default'
)
WHERE id = 1 AND default_character_id IS NULL;
