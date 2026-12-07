# Verify Arky chat

Use temporary databases, fixture-only secrets, and controlled fake upstreams.
Do not probe real services with defensive test cases. Do not use a live bot,
guild, data volume, or provider key for automated tests.

## Local checks

Install `requirements.txt` in an isolated environment. Run these checks:

```sh
python -m unittest tests.test_chat_provider tests.test_chat_panel tests.test_chat_listener -v
python -m unittest tests.test_chat_settings tests.test_config -v
python -m unittest discover -v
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
Leave privileged Message Content disabled. Enable guild message events and allow
one test channel. Run an isolated panel and bot with a fake upstream whose request
counter and payloads you can inspect.

Check these behaviors in the test guild:

1. With chat off, send a bare direct mention. Expect `zzz` and zero upstream calls.
2. Send a reply ping, role mention, bot-authored message, or message in a denied
   channel. Expect no chat reply and no upstream calls.
3. Enable chat through the panel. Expect one fixed verification request.
4. Send a direct mention with text in an allowed thread. Expect one inference
   request with only the current text and static instruction, then one bounded
   Discord reply. Check that nobody is pinged, including the reply author.
5. Repeat within each cooldown and fill the configured test capacity. Expect
   silent drops and no additional inference requests.
6. Delay a fake response and change settings or remove channel eligibility.
   Release the response. Expect no Discord reply from that turn.
7. Remove the encryption file while off and mention the bot. Expect the local
   fallback. Verify key replacement and clearing in the panel with fixture keys.

Use ordinary short prompts to smoke-test keyless LM Studio, OpenAI, and a Chat
Completions-capable OpenCode Go model only when dedicated test endpoints and
credentials are available. Confirm base path, authentication, response parsing,
and the output limit separately for each provider and model. Record the tested
versions, model identifier, and outcome without credentials or message contents.

No real Discord, LM Studio, OpenAI, or OpenCode Go compatibility is claimed by
the local fixture suite. Do not deploy as part of verification.
