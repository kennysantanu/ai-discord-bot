# Configure chat

Apply the packaged migrations before using the authenticated Chat pages under
**Features → Chat** in the panel. Migration 006 adds a singleton row with
revision `0`, generated replies off, fallback `zzz`, and no provider or API key.
It leaves Discord credentials alone. Never point a test checkout at a live
database.

Both the bot startup and the standard panel CLI (`python -m aibot run panel`)
apply pending migrations and seed features before serving. If you run the panel
app directly against an unmigrated database, `/healthz` and authenticated Chat
page reads and saves return `503` until migrations finish. You can also apply
migrations and seed features explicitly with `python -m aibot migrate` before
starting the services. Follow the backup and rollback steps below before
upgrading.

## Store an API key

When `AIBOT_CHAT_KEY_FILE` is unset, the panel creates `<db directory>/chat.key`
with mode `0600` on first startup when no encrypted API key is stored yet. No
environment variable or extra mount is required. By default, the key file and
SQLite database share the data volume (`aibot-data`), so back them up together.
If an encrypted API key is already stored and the default key file is missing,
the panel does not generate a replacement and shows the key as `unreadable` so
the existing ciphertext is not silently orphaned.

1. Open **Features → Chat → Model replies** in the panel.
   Under **Provider**, enter the base URL and model. Under **API key**, enter a
   replacement API key. Use a base path such as `https://provider.example/v1`.
   The bot appends `/chat/completions`. Hostnames must use ASCII. For an
   internationalized domain, supply its verified ASCII punycode spelling. The bot
   does not convert Unicode hosts.

2. Under **Reply behavior**, select **Enable model replies**, then select **Save**.
   Provider changes and enabling send the fixed prompt `Reply with OK.` before a
   revision-checked save. A failed verification or a concurrent save preserves
   the current settings. The page explains these conditions above **Save**.

### Optional: separate read-only key mount

The standard Compose stack stores `chat.key` beside SQLite. To keep the key on
a separate read-only mount, use `docker-compose.chat.yml` with the existing
Fernet file. When `AIBOT_CHAT_KEY_FILE` is set explicitly, a missing file is
never auto-created and fails closed.

1. Generate a dedicated Fernet key in a file outside the SQLite data volume.

   ```sh
   umask 077
   python -c 'from cryptography.fernet import Fernet; import sys; sys.stdout.buffer.write(Fernet.generate_key())' > /secure/path/chat.key
   ```

2. Make the file readable by the bot and panel service user, UID `10001` in the
   image. On a Linux Docker host with ordinary UID mapping, set its ownership
   and permissions after generation:

   ```sh
   sudo chown 10001:10001 /secure/path/chat.key
   sudo chmod 0400 /secure/path/chat.key
   ```

   `umask 077` alone leaves the file owned by the generating host user. UID
   `10001` cannot read that file unless ownership or a restricted ACL permits it.
   Rootless Docker and Docker Desktop can map ownership differently. Verify
   readability as the service user on the target host. Mount the same file
   read-only into both services and set `AIBOT_CHAT_KEY_FILE` to its container path.

   For Compose, set `AIBOT_CHAT_KEY_HOST_FILE` to the host file and include
   `docker-compose.chat.yml` alongside `docker-compose.yml`. The overlay mounts
   the file at `/run/secrets/aibot_chat_key` as a Docker secret in both services.
   File-backed Compose secrets retain host file permissions. The overlay does
   not change the file's owner or mode. Before starting services, check both
   mounts without printing the secret:

   ```sh
   for service in bot panel; do
     docker compose --env-file stack.env -f docker-compose.yml -f docker-compose.chat.yml \
       run --rm --no-deps --entrypoint python "$service" \
       -c 'from pathlib import Path; Path("/run/secrets/aibot_chat_key").open("rb").read(1)'
   done
   ```

   These commands must exit successfully as the image's default UID `10001`.
   The overlay requires an existing host source file. A missing source can stop
   Docker before the application starts. The default Compose file needs no extra
   chat secret mount.

A save on **Model replies** that clears **Enable model replies** to turn enabled
generated replies off skips verification and retained-key decryption, including
same-origin path or model changes. If the saved **Base URL** is invalid, blank
it in that same save. If you enter a valid URL in its place, clear or replace
the stored key in that save. Changing the origin with a stored key still
requires replacement or explicit clearing. A replacement key still needs a
readable Fernet file for encryption.

Editing provider settings while generated replies are already off is a different
operation. A changed complete provider tuple is verified. While generated
replies stay off, an unreadable retained key blocks any base URL or model
change, even when the resulting tuple is incomplete. Replace or clear the key in
the same save. Clearing a stored key changes the provider tuple. If the URL and
model remain set while generated replies are off, saving the clear sends a
keyless verification request. If that request fails, the stored key and all
other settings remain unchanged.

To remove a stored key without contacting the provider or requiring a readable
Fernet file on **Model replies**:

1. If model replies are on, clear **Enable model replies**, blank both **Base
   URL** and **Model**, select **Clear stored key**, and save in a single save.
2. If model replies are already off, keep **Enable model replies** clear, blank
   both **Base URL** and **Model**, select **Clear stored key**, and save.
3. Confirm that the key status is `none` and generated replies are off.

This procedure removes the active stored ciphertext. It does not revoke the key
at the provider or remove copies from backups. Restoring a complete provider
tuple triggers verification again, even while generated replies remain off.

The API key field is write-only. GET shows `none`, `configured`, or `unreadable`.
Blank retains a stored key only for the same canonical origin, defined by scheme,
hostname, and effective port. Changing that origin requires a replacement key or
**Clear stored key**. A path change on the same origin can retain the key.
Clearing explicitly allows keyless requests. An unreadable retained key blocks a
save that turns replies on or changes the base URL or model. Replace or clear the
key in that same save. The exception is the same-origin disable transition
described above: clearing **Enable model replies** and saving can change the
path or model on the same origin and keep the unreadable key. If the saved
**Base URL** is invalid, blank it in that same save; if you enter a valid URL in
its place, clear or replace the stored key in that save. Saves that change only
the reply-when-off text never read the key when the saved provider fields are
valid. The status reflects the panel's mount only. If the bot has a missing or
different Fernet file, the panel can show `configured` while the bot returns the
generic failure without contacting the provider. Keep both mounts and paths in
sync.

## Configure OpenCode Go

To use OpenCode Go from **Model replies**, set **Base URL** to
`https://opencode.ai/inference/go/openai/v1`, set **Model** to
`deepseek-v4.1-flash`, and enter your API key in the **API key** field.

For requests to `opencode.ai` or its subdomains, the chat transport
automatically sends `User-Agent: ai-discord-bot/1.0` and the required
`x-opencode-session` header. Settings verification probes send
`aibot-probe`. Mention replies send a stable `aibot-` prefixed SHA-256 hash
derived only from the guild, channel or thread, and author IDs (without
message text, usernames, or tokens), and requests without a session ID fall
back to `aibot-default`. Requests to other hosts do not send these headers.

## Configure keyless LM Studio HTTP

Set `AIBOT_CHAT_LOCAL_ORIGIN` and `AIBOT_CHAT_LOCAL_IP` in both services; base
Compose passes both stack variables through to `bot` and `panel`. For example,
use `http://lmstudio.test:1234` and the one expected address reachable from the
containers. Set the panel base URL to that origin plus its API base path, such as
`http://lmstudio.test:1234/v1`. Clear the stored API key.

Both variables must be set together and valid, or both left empty. A partial or
malformed local policy stops both services and any CLI command that loads config,
even when chat is off. This startup validation is separate from Fernet file
handling. Local origin hostnames also require ASCII.

Only that exact HTTP origin is permitted. Every resolved address must match the
configured IP. Saving a replacement API key for HTTP is rejected even while off
or with incomplete provider settings. HTTP requests with an API key are also
rejected before sending. Public
providers require HTTPS and entirely global DNS answers. Private, mapped, mixed,
and other forbidden addresses are rejected at connection time. Redirects,
environment proxies, automatic retries, and cookies are disabled. TLS hostname
verification stays enabled.

## Turn model replies off or recover a key

On **Model replies**, clear **Enable model replies** and select **Save** to
disable model replies without contacting the provider or reading the Fernet
file. If the saved **Base URL** is invalid, blank it in that same save (or, if
entering a valid URL in its place, clear or replace the stored key in that
save). You can also edit the fallback without decrypting a retained key when the
saved provider fields are valid. A missing or invalid encryption file does not
block application startup or off replies. Operations that need the key fail
closed.

By default, `<db directory>/chat.key` and the SQLite database share the data
volume; back them up together. When using a separate read-only mount via
`AIBOT_CHAT_KEY_FILE`, back up SQLite and the Fernet key separately. SQLite
contains authenticated ciphertext bound to the provider origin. It never
contains the Fernet key. Restore the matching key file to recover stored API
keys. If that key is lost, generate a new Fernet file (or clear the stored key
first and restart the panel to create a new default key) and replace each
provider API key through the panel, or clear the key for a keyless provider.
Generating a new Fernet file cannot decrypt an old backup. Panel session secrets
and Discord bot tokens use their existing mechanisms and are not migrated.

## Back up and roll back migration 006

Before applying 006, stop both services and make a consistent SQLite backup with
SQLite's backup API. Back up the Fernet file separately and record the previous
image version. Keep the pre-006 database backup for rollback.

There is no automatic down migration. The previous image refuses a database at
version 6 because it is ahead of its migrations. Its bot fails startup and its
panel health check returns `503`. Switching images alone does not roll back.

To roll back, stop both services, restore the pre-006 SQLite backup, and use the
previous image. Restore the corresponding secret backup separately when needed.
Changes made after the database backup are lost on restore. Do not remove
migration records or edit the schema to bypass the version check.

## Upgrade and roll back migration 010

Migration 010 seeds an editable **Assistant** character card and assigns it as
**Default assistant** only when no default card is currently selected. Because
the seeded card becomes a numeric assignment on upgrade, a pre-010 bot running
against a migrated database reads its latest saved definition but lacks the
factory match, so it uses the regular card prompt instead of the stock
context-free payload. Use a coordinated restart of both services:

1. Stop both the bot and panel services before either upgraded image starts.
2. Take a consistent SQLite backup (using SQLite's backup API) and back up the
   matching Fernet key file.
3. Record the previous bot and panel image versions so you can restore them if
   needed.
4. Start the upgraded bot service first so it applies pending migrations. Then
   start the upgraded panel service.
5. Verify that both services start cleanly and that startup logs report
   `version=12`. The `python -m aibot migrate` command applies pending migrations.

To roll back migration 010, stop both services, restore the pre-010 SQLite
backup and its matching Fernet key file, and start both previous images.
Changes saved after the backup are lost on restore. Do not delete rows from
`schema_migrations` or manually alter the database to bypass the version check.

After migration 012, an older image refuses to start because the database
version is ahead of the migrations in that image.

## Manage and edit characters

Open **Features → Chat → Manage characters** (`/characters`) to manage every
character card in one catalog:
the seeded **Assistant** card, imported V1/V2/V3 PNG or JSON cards, and custom cards
created with **New character** (`/characters/new`). Each row shows the card name,
provenance (`source_spec`), creation time, and direct assignment count.
Character cards remain editable even while the Chat feature is off.

All cards use the same server-rendered editor at `/characters/new` and
`/characters/{card_id}`:

- **Name**: required, single line, trimmed of surrounding whitespace, rejecting
  control and format characters, up to 64 Unicode code points.
- **Description, Personality, Scenario, System prompt, Post-history instructions**:
  optional multiline plain text. New or changed text validates Unicode scalar
  values, normalizes line endings to LF, and enforces a 16 KiB UTF-8 limit per
  field.
- **Example dialogue**: optional textarea. New or changed text enforces a 16 KiB
  UTF-8 limit and at most 16 nonblank blocks. Start turns at column zero with
  `{{user}}:`, `{{char}}:`, `<USER>:`, `<BOT>:` (ASCII case-insensitive), or the
  exact card name followed immediately by `:` (explicit speaker prefixes take
  precedence over a conflicting card name), put continuation lines on following
  lines, and separate blocks with `<START>` in any ASCII case on its own line.
  When editing existing examples, untouched blocks matching their stored
  serialized form are reused verbatim so earlier continuation lines are not
  re-split. Blank input clears editable examples only; recovered legacy example
  blocks appear read-only outside the textarea. Recovery matches the current
  card name, so renaming a card changes which stored blocks become active.
- **Read-only metadata and lore**: stored lorebook entries, imported greetings,
  creator metadata, recovered legacy example blocks, still-unrecognized example
  blocks, current macro compatibility diagnostics, and historical import
  warnings are displayed read-only below the editor and preserved across edits.
  New custom cards start unassigned with empty lore, greetings, and metadata.

On an edit with a current revision, untouched fields are compared against their
rendered form text after line-ending normalization and reused verbatim before any
16 KiB measurement or example parsing. Combined canonical card JSON is limited to
64 KiB of UTF-8, and HTTP form bodies are limited to 512 KiB before parsing.
Invalid fields return `422` with a linked error summary and inline field errors
while retaining the submitted draft.

Edits update the card in place and preserve its catalog key, original upload
digest (if imported), and active assignments. Reuploading an equivalent PNG or
JSON import whose normalized definition produces the same digest redirects to
the existing card and preserves saved edits. Normalizer version `1` widens
accepted syntax for portable example blocks and name-template lore keys without
bumping the version globally, so only cards whose normalized definition changes
receive a new digest and card ID on re-import. Uploading a file that matches the
seeded **Assistant** creates and deduplicates its own digest-backed row while
leaving the seeded card, its catalog key, and its assignments unchanged.

Creating a card, saving a changed edit, or deleting a card runs under a
compare-and-swap check on `chat_settings.revision` and records an audit entry
containing metadata only (never card names, prompt text, or examples). A
normalized no-op edit with a current revision succeeds without bumping the
revision or writing a mutation audit entry. A stale submission returns `409` and
preserves the submitted draft for copying alongside a link to open the latest
form with a fresh revision. Character routes use SQLite and rendering only; they
never probe the provider or read the encryption key file.

Deletion uses the same confirmation and revision check for every card, including
the seeded **Assistant**. Direct references (the global default or an explicit
channel override) block deletion with `409` until cleared on **Assistants &
context**. Inherited channels and threads add no direct references.

A prompt-relevant edit that moves a card away from the factory **Assistant**
definition (name `Assistant`, blank prompt fields after trimming, no active
examples (neither stored recognized nor recovered legacy blocks), and empty lore)
activates bounded card assembly. Restoring those factory inputs restores stock
prompt output. An imported card whose prompt inputs match the factory definition
also uses stock prompt output.

A mention may use only part of a card's saved guidance and examples because the
current user message, recent channel context, and active lore share the request
budget (`24,576` UTF-8 bytes aggregate cap and `context_tokens - 1024` estimated
input tokens for bounded assembly).

Saved character changes reach the next eligible mention without restarting the
bot. Because creates, changed edits, and deletes bump `chat_settings.revision`,
any in-flight turn started before the save stops at its next revision gate
(before history fetch, before provider dispatch, or before sending the reply). A
provider request already sent can still finish, and the bot discards its reply if
the save committed before the final send check. A reply already being sent to
Discord may still post. The shared revision also invalidates unrelated in-flight
turns, including a chat-off fallback reply.

## Assistant profiles and context

After migrations 007 through 010, **Features → Chat → Assistants & context**
includes the **Assistant profiles and context** form (`POST /chat/profiles`)
with four controls:

- **Default assistant**: choose **No card selected** (uses the stock prompt) or
  a character card from **Features → Chat → Manage characters**, including the
  seeded **Assistant** card. Cards assigned as the default or as a channel
  override cannot be deleted until unassigned on **Features → Chat → Assistants
  & context**.
- **Model context size**: an integer from `2048` to `32768` tokens, defaulting
  to `4096`. The help text shows an approximate usable request size estimate
  after subtracting the mandatory fixed system text. Actual capacity varies with
  non-ASCII text, emoji, and active card fields.
- **Recent channel context**: an integer from `0` to `25`, defaulting to `10` on
  fresh installs. Migration 012 moves untouched installs to `10` once and
  preserves saved values, including `0`. Setting `0` turns off recent channel
  context and skips history fetches. With a count above `0`, accepted mentions
  and replies can send up to that many recent messages from the same allowed
  channel or thread to the configured provider. This can include people who
  have never interacted with the bot. The bot keeps no transcript, and the provider's
  retention policy applies. The Discord app needs **Message Content** access in
  the Developer Portal and the bot needs **Read Message History** in that channel.
- **Allowed channel assignments**: set each catalogued allowed channel to
  **Inherit** (uses **Default assistant**), **Stock assistant** (explicitly
  overrides a card default with the stock prompt), or a specific character card.
  Threads inherit their parent channel's override, or **Default assistant** when
  the parent is set to **Inherit**. Removing a channel from the allowlist
  deletes its override and bumps the settings revision; re-adding the channel
  starts on **Inherit**.

Select **Save assistant settings** to store these controls. Saving assistant
profiles, model context size, recent channel context, or per-channel overrides
never probes or contacts the provider and never reads the encryption file, even
when model replies are on or provider settings are blank. Saves use the same
revision compare-and-swap check as other chat settings, bump
`chat_settings.revision`, and record a `chat.profiles.update` audit entry
containing IDs and counts only.

When **No card selected**, an explicit **Stock assistant** override, or a card
whose prompt inputs match the factory **Assistant** definition (name
`Assistant`, blank prompt fields after trimming, no active examples including
recovered legacy blocks, and empty lore) is active and **Recent channel context**
is `0`, the bot sends the
unchanged two-message legacy payload (the static instruction plus up to 4,000
characters of current user text), retaining the 4,000-code-point limit and
bypassing the configured token estimate at every context setting. If a selected
character card is missing, corrupt, or invalid when the bot handles a message, it
falls back to **Stock assistant** for that turn, skips history reads,
and logs `profile_unavailable` without card or prompt content (using the legacy
path at `0`, or the bounded stock path with context unavailable when positive).

Every request without tools sends exactly two messages (`system` and `user`) bounded
by both a `24,576`-byte (`24 KiB`) aggregate UTF-8 content cap and an estimated
input-token limit of `context_tokens - 1024` (reserving `512` output tokens and
`512` variance tokens). Input tokens are estimated as
`8 + sum(8 + ceil(utf8_bytes / 2))` per message (`24` framing tokens across two
messages, leaving `context_tokens - 1048` estimated content tokens across both
messages). For bounded requests, the bot reserves the mandatory fixed system
text (application instruction, context state guidance, and sanitized assistant
name, up to `512` UTF-8 bytes), the optional private marker, and the current user
text (first capped at 4,000 Unicode code points, prefixed with `DisplayName: `
when **Recent channel context** is above `0`, and trimmed if needed to fit).
For a character card, it expands supported card macros inside active card
fields, active lore content, and example turn content only (never in Discord
text, names, or mandatory instructions): `{{char}}` and `{{user}}` (sanitized
names), six pre-fit field references (`{{description}}`, `{{personality}}`,
`{{scenario}}`, `{{charPrompt}}`, `{{charJailbreak}}`, and `{{char_version}}` /
`{{charVersion}}`), and scoped `{{original}}`. All supported tokens match ASCII
case-insensitively with no interior whitespace; spaced forms, non-ASCII
look-alikes such as `{{uſer}}`, unsupported placeholders such as
`{{charInstruction}}`, and legacy `<USER>` / `<BOT>` aliases inside body text
stay literal. Field references read the pre-fit raw field once per request,
expand only `{{char}}` and `{{user}}` inside the base (capped at
`24,576 - user_bytes`), and insert the result as an opaque span without
re-scanning; direct self-references and cycles stay literal, and missing or
blank bases yield empty text. Direct `{{original}}` resolves to empty text in
`system_prompt` and `post_history_instructions` (the mandatory application
instruction remains independent) and stays literal elsewhere or inside copied
bases. Lore keys permit only `{{char}}` and `{{user}}` templates at import and
render only the keys the matcher consults at runtime (none for constant entries,
primary keys only for non-selective entries, primary and secondary for selective
entries, and none when `scan_depth <= 0` or primary keys are empty), each capped
at `128` UTF-8 bytes; any overflowing or blank consulted key rejects the whole
entry, so name-keyed entries are request-dependent and can switch on and off
with the author's display-name length. It drops or prefix-trims optional static
fields in fixed order (`scenario`, `personality`, `description`,
`reply_guidance`, `main_guidance`) when needed, fits whole recent channel
transcript records newest first inside the system message (emitted oldest first
as one-line compact JSON objects with `source`, `speaker`, and `text` between a
fixed header and closing delimiter before `Reply guidance`), and admits whole
active example dialogue blocks (stored recognized blocks first, followed by
recovered legacy blocks within the 16-block cap) in order until the first
overflow. When **Recent channel context** is above `0` and no
record is admitted (blocked, failed, timed out, empty/all-skipped window, or
newest record exceeds budget), the system message explicitly states that recent
channel context is unavailable and omits the transcript section.

## Reply behavior

Chat is a default-off feature managed on **Features**. The Chat cog registers
its Discord message listener only while the Chat feature is enabled. Toggling
the switch on **Features** requests a new desired state; the bot's reconcile
loop normally checks about every two seconds, though an earlier stalled guild
command sync can extend the wait. While a disable request is still pending, the
bot may still answer messages. Once reconcile unloads the Chat cog and marks the
current revision `disabled`, Chat starts no new message handling and cancels
active in-flight turns. Reactions or messages already handed to Discord cannot
be recalled because cancelling the local coroutine cannot undo an HTTP request
already on the wire. Clearing **Enable model replies** and saving on
**Features → Chat → Model replies** disables generated model replies while
leaving the local fallback available whenever the Chat feature is enabled. All
five Chat settings forms (**Discord behavior**, **Model replies**, **Assistants
& context**, **Tools**, and **Privacy**) and **Manage characters** remain
editable while the Chat feature is disabled.

When enabled, the listener accepts human messages in the configured guild and
existing channel allowlist, including threads whose parent is allowed. A literal `<@BOT_ID>` or
`<@!BOT_ID>` triggers the listener regardless of whom the message replies to.
When **Reply to replies** is on, a native reply to the bot's message in the same
channel or thread also qualifies. The gateway message cache is disabled, so
the listener treats a reply reference that Discord leaves unresolved as a
non-match. An unresolved reply triggers only if it contains a literal bot
mention. A mention and a qualifying reply in the same message start one turn.
The listener ignores reply pings without a qualifying target, forwarded
messages, system messages such as pin notices, and role mentions alone.

Without **Message Content** access, Discord withholds the text of a reply-only
guild message, so the bot stays silent. A literal bot mention can make the text
available. With **Message Content** access, a qualifying reply that contains an
attachment and no text gets a request for text. A qualifying reply containing
only a literal bot mention also gets a request for text. When generated replies
are off, both cases use **Reply when off**. An ordinary bare mention stays silent
when generated replies are on and uses **Reply when off** otherwise. [Discord Message Content intent](https://docs.discord.com/developers/events/gateway#message-content-intent)

Migration 016 turns on **Reply to replies**, **Acknowledgement reaction**, and
**Typing indicator** for fresh and existing installations. Change these
independently under **Features → Chat → Discord behavior**. The bot
tries one acknowledgement reaction on each accepted message, including messages
that get a local reply. The default is 👀. Use one Unicode emoji or a custom
emoji such as `wave:123`. The panel also accepts pasted `<:wave:123>` and
`<a:wave:123>`. The bot leaves successful reactions on the message.

The first typing event and the reaction share a one-second deadline. After
typing starts, the bot refreshes it every five seconds with a one-second limit
per call and stops on failure or when the turn ends. Discord access determines
whether these actions succeed. The bot continues with the reply if either
action fails.

The bot removes its own direct mention tokens and sends the
remaining current text, bounded to 4,000 characters (and further bounded to the
configured context budget when a character card or recent channel context is
active), together with either the built-in static instruction or the assembled
system message. Other users' mention tokens, role mentions, and channel tokens
remain in the current message text, including their Discord IDs. For opt-in
recent channel context (`context_messages > 0`), the bot makes one bounded
on-demand history read (`limit=N`, `before=message`, 5-second total timeout, no
retries or pagination) in the triggering channel or thread only, filters out
webhooks, system events, thread-starter parent references, other bots, blank
text, the configured fallback as posted, and `FAILURE_REPLY`, cleans other
mentions using local metadata where available, keeps no transcript after
inference, and treats quoted lines as untrusted background (`source: "bot"` for
this bot's prior messages and `source: "member"` for people). The bot does not
anonymize text or redact secrets typed into messages. Inform guild users that
accepted mentions and replies (and recent messages from the same channel or thread when
recent channel context is above `0`) forward text to the configured provider and
are subject to that provider's data handling. Attachments, embeds, reply
reference bodies, and saved persona are not sent. Tools are off by default unless
enabled globally and opted in per channel below.

Both modes accept at most one turn per user per 10 seconds and per channel or
thread per 3 seconds. Cooldowns use monotonic time and at most 4,096 expiring
entries per bot process. Cooldown and capacity drops are silent. When chat is on
with a positive **Recent channel context** setting, the bot also tracks an
in-flight `(channel_id, author_id)` guard checked before cooldown admission so
an overlapping turn from the same author in the same channel drops without
consuming cooldown or starting a second history fetch or provider call.
Restarting the bot or turning the Chat feature off and on clears this in-memory state.

Each transport instance accepts at most four in-flight calls and rejects excess
calls without a queue. Calls have a 20-second deadline, a 64 KiB response-body
limit, and a request output budget of 512 tokens. Model replies and the configured
fallback are limited to 2,000 characters. All chat replies disable user, role,
everyone, and reply-author pings. Failures use a fixed generic reply. Chat logs
contain fixed diagnostic categories without prompts, provider responses, headers,
API keys, or exception dumps.

Bot request failures and panel verification failures log the provider's fixed
category, such as `destination_rejected`, `deadline`, `upstream_status`, or
`local_credentials_rejected`. Unknown categories become `transport_error`.
Public errors remain generic. Unexpected bot failures use `request_failed`.

The bot reads settings only after a literal mention or a same-channel reply to
the bot qualifies. It checks the settings revision and channel eligibility
before and after starting the reaction and typing, and before history fetch,
provider dispatch, and reply delivery. Requests already sent cannot be recalled. Any revision change, including
a fallback-only edit or context count change, suppresses stale work at the next
gate. That deliberate tradeoff uses one revision for all settings. Eligibility
changes after the final check or replies already posted cannot be recalled.

The client enables guild message events, disables DM message events, sets
`max_messages=None` (no rolling gateway message cache), and requests the
privileged **Message Content** intent. Enable **Message Content** in the Discord
Developer Portal and grant **Read Message History** in allowed channels for
recent channel context. If Discord rejects Message Content at Gateway Identify
(`4014` / `PrivilegedIntentsRequired`), the bot logs
`channel_context_unavailable` with reason `message_content_denied`, cleans up
the failed client and its background tasks, and makes one fresh startup attempt
with Message Content cleared and channel context disabled. Direct mentions keep
working through Discord's content exception; restart the bot after restoring
Message Content in the Developer Portal. Runtime history access failures log
`channel_context_unavailable` with fixed reasons (`message_content_denied`,
`history_permission_denied`, `history_timeout`, `history_fetch_failed`; debug
`empty_window` or `history_budget`) without message content and continue with
current-message inference. When the bot knows it lacks **Read Message History**,
it posts one ordinary no-ping message to the channel. If Discord rejects a
referenced reply for missing permissions, the bot rechecks eligibility and
freshness and tries one ordinary no-ping message. Real gateway delivery and content
visibility still require verification in a separate test application and test
guild. See [verification](chat-verification.md).

Turn off the three **Discord reply behavior** switches to disable the new
behaviors. Keep `016_chat_behavior.sql` byte-for-byte when rolling back code
against a migrated database. The exact pre-upgrade build requires a matching
pre-upgrade database.

## Chat tools and local web search

After migration `011_chat_tools.sql`, **Features → Chat → Tools**
(`POST /chat/tools`) ships with **Enable chat tools globally** off and **Web
search** off in every channel (including existing allowed channels).

- **Enablement**: turn on **Enable chat tools globally** and opt in individual
  catalogued allowed channels without restarting the bot. Both **Enable model
  replies** and the global tools switch must be on for any channel opt-in to take
  effect. Threads inherit tool opt-ins only from an allowed parent channel; a
  directly allowlisted thread without an allowed parent keeps existing chat
  eligibility with zero tools.
- **Budgets and timeouts**:
  - `tool_turn_timeout_s`: default `30` seconds (accepted `17 to 30` s with a `3` s
    search timeout, or `18 to 30` s with a `4` s search timeout).
  - `web_search_timeout_s`: `3` or `4` seconds (default `4` s). The derived
    first-round cap is `turn − search − 6` seconds (minimum `8` s, default `20` s)
    to preserve a `6`-second round-two reserve.
  - `tool_output_bytes`: `512 to 3,072` UTF-8 bytes (default `2,048`). Titles are
    capped at `160` characters and snippets at `300`, using equal-share shortening
    before dropping hits below an `80`-character snippet floor.
  - `web_search_max_results`: `1 to 6` hits (default `4`).
  - `web_search_requests_per_minute`: `1 to 30` starts per rolling minute per bot
    process (default `12`), with a process-wide in-flight ceiling of `2`.
- **Context budget and history room**: reserving context for the tool schema and
  serialized tool result leaves less room for conversation history (and optional
  character card fields) when tools are offered. Both **Assistants & context**
  (`POST /chat/profiles`) and **Tools** (`POST /chat/tools`) reject saves
  while tools are enabled if `context_tokens - 1048 - ceil(tool_output_bytes / 2) - 256 < 1024`.
  Saving with tools off keeps the `2,048`-token minimum, and turning tools off is
  always allowed. If a tool-enabled prompt plus its reserve cannot fit within
  `context_tokens` (or the 24 KiB wire cap) at runtime, the turn falls back to
  the legacy single request with no tools offered.
- **Turn behavior and privacy**: at most one tool call and two provider requests
  run per turn (`max_tokens: 512` on both requests; no third request). Discord
  receives one final plain-text reply with no progress message, edits, citations,
  or sources footer. Search queries can contain Discord text and are forwarded by
  SearXNG to external search engines; results are returned as untrusted reference
  text (`title` and `snippet` only, no URLs).
- **Search before generating a reply**: when web search is enabled, the bot
  searches explicit requests such as `search for Python releases` and
  `look up Tokyo`, including polite forms such as `please search for` and
  `can you look up`.
  With the core privacy filters on, it also searches current-information
  questions that contain a freshness word such as `today` or `latest`, a query
  phrase such as `weather in` or `release date`, and a specific subject.
  These questions must avoid recent speaker names, extra mentions, and
  capitalization that suggests a person's name. The bot allows capitals at the
  start of the question and in names in certain query phrases, such as `weather
  in Tokyo`. A lowercase name that the bot does not recognize from recent
  channel messages can still be searched. A capitalized name outside those
  phrases goes through ordinary reply generation.
- **Search query and status**: the bot builds the query from the current request
  and applies the enabled privacy checks before sending it. It posts one short
  status line if the search service reports that search is disabled, the query
  is blocked, the search times out, returns no usable results, is rate limited,
  or fails. It gives no invented answer. If the search succeeds but reply
  generation fails or returns an empty reply, the bot posts
  “The web search succeeded, but I couldn't provide an answer.” If the reply
  claims the assistant cannot search and gives no usable answer, the bot
  replaces it with a status line.
- **Other requests and follow-ups**: if an explicit request has no subject, the
  bot asks “What would you like me to search for?” A follow-up like `cats` is
  treated as a new message. For other messages, the model can still request an
  optional search when web search is enabled. If that search fails, the bot
  silently retries reply generation without search. Turning web search off in
  settings leaves ordinary replies available.
- **Channel removal and uncatalogued channels**: removing a channel on `/channels`
  explicitly clears its tool rows and records a sorted `tools_cleared` array in the
  `channel.remove` audit entry; re-allowing starts with search off. If an allowed
  channel with saved tool rows drops out of the catalog, `/chat/tools` displays it by ID
  as **Not in catalog** so its saved rows can be turned off while rejecting new
  opt-ins.

## Upgrade and roll back migration 011

1. Back up the SQLite database and matching Fernet key file together before
   deploying migration `011_chat_tools.sql`.
2. Start the upgraded bot so it applies migration `011_chat_tools.sql` (additive on
   a v10 database; creates zero opt-ins and leaves tools off globally), then start
   the upgraded panel and `searxng` service.
3. For a quick operational rollback, turn **Features → Chat → Tools → Enable
   chat tools globally** off in the panel; the
   revision bump blocks subsequent tool-loop dispatches and suppresses stale
   replies while leaving ordinary chat available. Stop `searxng` separately if
   needed.
4. For an application/Compose code rollback after migration `011_chat_tools.sql`
   has run, retain the byte-identical `aibot/migrations/011_chat_tools.sql` file in
   both rebuilt bot and panel images so the bot migration runner and panel
   `/healthz` schema check remain aligned at version 11. Restoring a pre-011
   database backup discards writes committed after the backup.

## Privacy filters

Migration 013 turns on six global filters for existing and new installations.
They cover host IP and location, email addresses, government IDs, secrets and
tokens, crypto wallet addresses, and Discord IDs and mentions. To disable a
filter, open **Features → Chat → Privacy**, select **Off** under **Privacy
filters**, and save. The next eligible turn uses the saved settings.

Migration 014 turns on **Prompt leakage** for existing and new installations.
It blocks matching Web search queries, drops matching search results, and
replaces matching generated replies with a fixed message. To disable it, select
**Off** for **Prompt leakage** under **Privacy filters** on **Features → Chat →
Privacy** and save.

Migration 015 turns on **Phone numbers** and **Street addresses** for existing
and new installations. These filters remove recognized numbers and addresses
from incidental search queries and block lookups that depend on them. Results
and generated replies keep bare street addresses. A unit, locality, ZIP code,
or address label qualifies an address for redaction. The filter misses
lowercase street names. Capitalize the street name and include a unit, city,
or ZIP code to help the filter recognize the address.

When any filter other than **Prompt leakage** is on, search cleanup strips
recognized selectors, including `!g`, before the privacy check. When all of
those filters are off, query cleanup runs in the search client and the follow-up
request keeps the original tool call arguments.

Use card field macros such as `{{description}}`, `{{personality}}`, or
`{{scenario}}` to reference lore in `system_prompt` or
`post_history_instructions`. Pasting lore directly into either field makes it
protected guidance. A verbatim catchphrase triggers the fallback by design when
it repeats an eight-token span of guidance with at least five distinct
non-stopwords.

The filter can miss words broken by separators, paraphrases or translations,
matches split into chunks of seven tokens or fewer, matches split across a
search result's title and snippet, and canaries written with Cyrillic
lookalikes. Stateful gateway sessions retain canaries from earlier turns. The
filter checks the current turn's canary and still checks protected text in
those sessions.

Search engines can still infer the host's approximate location from its
connection. To protect known host or search egress addresses, set
`AIBOT_PRIVACY_HOST_IPS` to a comma-separated list of IP literals; base Compose
passes this stack variable through to `bot`.

Chat always suppresses reply embeds and mention notifications. The bundled
search service omits the plugin that reports the requesting client's IP.
