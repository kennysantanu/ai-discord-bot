# Verify chat

Use temporary databases, fixture-only secrets, and controlled fake upstreams.
Do not probe real services with defensive test cases. Do not use a live bot,
guild, data volume, or provider key for automated tests.

## Local checks

Install `requirements.txt` in an isolated environment. Run these checks:

```sh
python -m unittest tests.test_chat_feature tests.test_chat_provider tests.test_chat_prompt tests.test_chat_listener tests.test_chat_tools tests.test_searxng tests.test_chat_settings tests.test_chat_panel tests.test_channels tests.test_character_cards tests.test_migrate -v
python -m unittest discover -s tests -v
```

The settings tests cover migrations 005 to 006 and 015 to 016, singleton
constraints, encrypted persistence, origin binding, and revision conflicts. Panel tests use authenticated
ASGI requests and a fake provider with no network access. Listener tests use fake
Discord messages and disposable databases. Provider tests include controlled DNS
answers, the real aiohttp connector, and local fake HTTP and TLS servers.

The focused feature suite (`tests.test_chat_feature`) exercises a real `AIBot`,
the real extension loader, registry toggles, `reconcile_once`, and
`bot.dispatch` with controlled transports and synchronization events. It covers
off → on → off → on toggles, restart loading from an applied row, zero guild
command syncs for Chat-only changes, degraded Message Content mode, client reuse
across toggles, queued callback cancellation, a held provider turn cancelled on
disable with typing cleanup and zero replies, a held Discord reply send
cancelled locally without duplicate or fallback sends, and `AIBot.close()`
waiting for Chat unload and turn cleanup before closing shared provider and
search clients (with no generic failure reply).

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

1. With the **Chat** feature off on **Features**, send a direct mention in an
   allowed channel. Expect silence and zero upstream calls.
2. Enable **Chat** on **Features** and wait for the enabled revision to show
   `applied`, leaving **Enable model replies** clear on **Features → Chat →
   Model replies**. Send a bare direct mention. Expect one `zzz` fallback and
   zero upstream calls.
3. Reply to another person's message with the reply ping on. Send a role
   mention, a bot-authored message, and a message in a denied channel. Expect
   silence and zero upstream calls.
4. Set **Recent channel context** to `0` on **Features → Chat → Assistants &
   context**, then enable **Enable model replies** and save on **Features → Chat
   → Model replies**. Expect one fixed verification request.
   Send a direct mention with text in an allowed channel or thread and verify
   the legacy two-message request with no ambient text, one bounded fake-provider
   reply, and zero pings.
5. Hold a fake upstream response, request disabling **Chat** on **Features**,
   wait for the disabled revision to show `disabled`, and release the response.
   Expect zero reply from the held provider turn and silence for a fresh mention.
   Re-enable **Chat** on **Features**, wait for `applied`, and verify one
   response without restarting the bot.
6. Explicitly save **Recent channel context** as `10` on **Features → Chat →
   Assistants & context** (expect zero provider
   probes). Have a second account post a unique plain-text line without
   mentioning the bot. Mention the bot from the first account and inspect the
   upstream request: verify the line appears as a quoted JSON record in the
   system message (`source: "member"`) and that the current user message carries
   the first account's prefix. Mention from the second account and verify the
   same recent channel history is available.
7. Deny **Read Message History** for the bot while keeping view and send
   permissions. Repeat the mention. Verify the unavailable context instruction,
   no transcript section, the fixed `history_permission_denied` diagnostic, and
   one ordinary no-ping channel message instead of a referenced reply. Restore
   the permission and verify history resumes.
8. Put distinct lines in the parent channel, an allowed thread, and a sibling
   thread. Mention in the allowed thread and verify only the thread's line is
   present (parent and sibling lines absent). Mention in the sibling thread and
   verify matching isolation.
9. Disable **Message Content** in the isolated test app's Developer Portal and
   restart the bot. Verify the `channel_context_unavailable` diagnostic with
   reason `message_content_denied`, a direct-mention response with context
   unavailable, and absence of ambient text. Send a no-ping reply to the bot.
   With **Reply to replies** on and a resolved reference, expect silence.
   Discord withholds the text, and the listener treats the reply as having no
   text. Send a reply containing only a literal bot mention. For a resolved
   reference, expect the local request for text and zero upstream calls. With
   generated replies off, expect the configured **Reply when off** text for the
   literal mention. Restore **Message Content** and restart the test app to
   confirm history resumes.
10. Repeat within each cooldown, overlap a mention from the same user in the same
    channel while a delayed request is in flight, and fill the configured test
    capacity. Expect silent drops and no additional history fetches or inference
    requests.
11. Delay a fake response and change settings, context count, or channel
    eligibility. Release the response. Expect no Discord reply from that turn.
12. Remove the encryption file while off and mention the bot. Expect the local
    fallback while the Chat feature is enabled. Verify key replacement and
    clearing in the panel with fixture keys.
13. Turn on all three **Discord reply behavior** switches on **Features → Chat →
    Discord behavior**. In an allowed thread,
    reply to the bot with the reply ping off and text such as `What happens next?`.
    Hold the fake upstream response for more than five seconds. Expect typing in
    the thread through the request, one upstream call, one reply, and one
    acknowledgement reaction that stays after the reply.
14. Deny **Add Reactions** for an unused emoji in the test thread's parent.
    Repeat the reply and verify that it still sends. Threads use the parent
    channel's permissions. For a typing failure, use the controlled Discord
    response fixture to return a forbidden response to the typing call and
    verify that the bot still replies.
15. Repeat with each switch off individually. With **Reply to replies** off,
    a no-ping reply stays silent and a literal mention still qualifies. With
    **Acknowledgement reaction** off, expect typing and a reply. With **Typing
    indicator** off, expect the reaction and a reply.

Use short prompts to smoke-test a Chat Completions provider when a dedicated
test endpoint and credentials are available. Confirm the base path,
authentication, response parsing, and output limit. Record the tested
configuration and outcome without credentials or message contents.

Use the test guild and dedicated endpoints for live delivery checks. The local
fixture suite exercises simulated responses. Do not deploy as part of verification.

## Tool calling and SearXNG checks

1. **Automated tool and search checks**: `tests.test_chat_tools` and
   `tests.test_searxng` cover the two-request loop, all `finish_reason` paths,
   strict JSON-schema validation, freshness suppression on mid-turn mutations,
   operator filtering, equal-share hit packing, 24 KiB wire measurement, inflight
   and rolling rate limits, destination/redirect/size/encoding/media-type
   rejection, and a full fake-provider → fake-SearXNG → fake-provider canary round
   trip verifying query/title/snippet log redaction.
2. **Isolated Compose verification**: use a dedicated project (`-p aibot-verify`)
   with a disposable env file (`AIBOT_PANEL_PORT=18080`, dummy Discord
   settings) without touching production data or volumes. Validate
   `docker compose config --format json` for the base file and again with the
   `docker-compose.chat.yml` overlay. Confirm `searxng`
   publishes no host port, joins only the non-internal `search` bridge, and
   `bot` receives `AIBOT_SEARXNG_ORIGIN=http://searxng:8080`.
   Run the [in-container health probe](operations.md#local-searxng-search-service)
   in the verification project with its env file. From a one-shot `bot`
   container (`--no-deps`), check `/healthz` at the internal origin, exercise the
   real `aibot.core.searxng` client, and confirm a raw `timeout_limit=10` JSON
   query completes under `3.5` seconds. Repeat the probes after restarting
   `searxng`, then run `down -v` for the verification project.
3. **Gateway timing and Discord smoke test**: before opting in any live channel,
   measure repeated max-length (`max_tokens: 512`) round-one direct answers with
   tools advertised and verify p95 is at or below the derived first-round cap
   (`20` s at default `30/4` budgets), and verify a forced search continuation fits
   within the turn deadline and `6`-second reserve. Opt in one authorized test
   channel, verify one direct answer and one public search question (single final
   message, no edits/citations), and verify turning the global tools switch off
   returns the next mention to the legacy single request.
