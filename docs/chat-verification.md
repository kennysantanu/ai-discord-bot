# Verify chat

Use temporary databases, fixture-only secrets, and controlled fake upstreams.
Do not probe real services with defensive test cases. Do not use a live bot,
guild, data volume, or provider key for automated tests.

## Local checks

Install `requirements.txt` in an isolated environment. Run these checks:

```sh
python -m unittest tests.test_chat_provider tests.test_chat_prompt tests.test_chat_listener tests.test_chat_tools tests.test_searxng tests.test_chat_settings tests.test_chat_panel tests.test_channels tests.test_character_cards tests.test_migrate -v
python -m unittest discover -s tests -v
```

The settings tests cover migration 005 to 006, singleton constraints, encrypted
persistence, origin binding, and revision conflicts. Panel tests use authenticated
ASGI requests and a fake provider with no network access. Listener tests use fake
Discord messages and disposable databases. Provider tests include controlled DNS
answers, the real aiohttp connector, and local fake HTTP and TLS servers.

The review regressions check authenticated GET and POST with only migrations
001 through 005, unavailable error-page reads, and fixed-category diagnostics
with generic public errors. Settings fixtures distinguish disabling from editing
an already-disabled configuration, retain the origin-change rule, reject HTTP
replacement keys before encryption, and reject Unicode hosts without remapping.
The different-mount fixture verifies that a panel-readable key cannot authorize
a bot with a missing or different key file to send a request.

The combined panel/bot test uses the real provider code with a mocked upstream
response. It checks zero requests while off, one verification request, one mention
request, retained other-user/role/channel tokens in outbound text, the Discord
reply arguments, and cooldown drops. It does not open a socket
or deliver a real Discord message.

If a sandbox forbids local listening sockets, server tests skip only on
`PermissionError`. Those skips are verification gaps. Socket-free tests still
exercise the connector's resolver, validated connection addresses, TLS settings,
and SNI without connecting to real hosts. They do not prove a real TLS handshake.

## Separate Discord application and provider checks

Use a separate Discord test application, test guild, and temporary database.
Enable the **Message Content** privileged intent in the test app's Developer
Portal, enable guild message events, allow one test channel, and grant **Read
Message History** in that channel. Run an isolated panel and bot with a fake
upstream whose request counter and payloads you can inspect. Use synthetic text
and allow cooldowns to expire between steps.

Check these behaviors in the test guild:

1. With chat off, send a bare direct mention. Expect `zzz` and zero upstream calls.
2. Send a reply ping, role mention, bot-authored message, or message in a denied
   channel. Expect no chat reply and no upstream calls.
3. Enable chat through the panel with **Recent channel context** at `0`. Expect
   one fixed verification request. Send a direct mention with text in an allowed
   channel or thread and verify the legacy two-message request with no ambient
   text, one bounded reply, and zero pings.
4. Explicitly save **Recent channel context** as `10` (expect zero provider
   probes). Have a second account post a unique plain-text line without
   mentioning the bot. Mention the bot from the first account and inspect the
   upstream request: verify the line appears as a quoted JSON record in the
   system message (`source: "member"`) and that the current user message carries
   the first account's prefix. Mention from the second account and verify the
   same recent channel history is available.
5. Deny **Read Message History** for the bot while keeping view and send
   permissions. Repeat the mention. Verify the unavailable context instruction,
   no transcript section, the fixed `history_permission_denied` diagnostic, and
   one ordinary no-ping channel message instead of a referenced reply. Restore
   the permission and verify history resumes.
6. Put distinct lines in the parent channel, an allowed thread, and a sibling
   thread. Mention in the allowed thread and verify only the thread's line is
   present (parent and sibling lines absent). Mention in the sibling thread and
   verify matching isolation.
7. Disable **Message Content** in the isolated test app's Developer Portal and
   restart the bot. Verify the `channel_context_unavailable` diagnostic with
   reason `message_content_denied`, a direct-mention response with context
   unavailable, and absence of ambient text. Restore **Message Content** and
   restart the test app to confirm history resumes.
8. Repeat within each cooldown, overlap a mention from the same user in the same
   channel while a delayed request is in flight, and fill the configured test
   capacity. Expect silent drops and no additional history fetches or inference
   requests.
9. Delay a fake response and change settings, context count, or channel
   eligibility. Release the response. Expect no Discord reply from that turn.
10. Remove the encryption file while off and mention the bot. Expect the local
    fallback. Verify key replacement and clearing in the panel with fixture keys.

Use ordinary short prompts to smoke-test keyless LM Studio, OpenAI, and a Chat
Completions-capable OpenCode Go model only when dedicated test endpoints and
credentials are available. Confirm base path, authentication, response parsing,
and the output limit separately for each provider and model. Record the tested
versions, model identifier, and outcome without credentials or message contents.

No real Discord, LM Studio, OpenAI, or OpenCode Go compatibility is claimed by
the local fixture suite. Do not deploy as part of verification.

## Tool calling and SearXNG checks

1. **Automated tool and search checks**: `tests.test_chat_tools` and
   `tests.test_searxng` cover the two-request loop, all `finish_reason` paths,
   strict JSON-schema validation, freshness suppression on mid-turn mutations,
   operator filtering, equal-share hit packing, 24 KiB wire measurement, inflight
   and rolling rate limits, destination/redirect/size/encoding/media-type
   rejection, and a full fake-provider → fake-SearXNG → fake-provider canary round
   trip verifying query/title/snippet log redaction.
2. **Isolated Compose verification**: use a dedicated project (`-p aibot-verify`)
   with a disposable env file (`AIBOT_PANEL_PUBLISH_PORT=18080`,
   `AIBOT_SEARXNG_PUBLISH_PORT=18888`, dummy Discord settings) without touching
   production data or volumes. Validate `docker compose config --format json` for
   base and `docker-compose.chat.yml`, verify `searxng` publishes only
   `127.0.0.1:<port>:8080` and joins only the non-internal bridge `search`
   network, confirm `bot` receives `AIBOT_SEARXNG_ORIGIN`, and run a one-shot
   `bot` probe (`--no-deps`) testing `/healthz`, the real `aibot.core.searxng`
   client, and a raw `timeout_limit=10` JSON query completing under `3.5` seconds.
   Confirm `127.0.0.1:18888/healthz` answers on loopback and fails from a LAN peer,
   repeat after `docker compose restart searxng`, and clean up with `down -v`.
3. **Gateway timing and Discord smoke test**: before opting in any live channel,
   measure repeated max-length (`max_tokens: 512`) round-one direct answers with
   tools advertised and verify p95 is at or below the derived first-round cap
   (`20` s at default `30/4` budgets), and verify a forced search continuation fits
   within the turn deadline and `6`-second reserve. Opt in one authorized test
   channel, verify one direct answer and one public search question (single final
   message, no edits/citations), and verify turning the global tools switch off
   returns the next mention to the legacy single request.
