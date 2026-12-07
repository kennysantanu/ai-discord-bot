# Configure chat

Apply migration 006 to your development database before using the **Chat** page in
the authenticated panel. The migration adds a singleton row with revision `0`, chat
off, fallback `zzz`, and no provider or API key. It leaves Discord credentials
alone. Never point a test checkout at a live database.

The bot applies migrations during startup. The panel does not. Until migration
006 finishes, `/healthz` and authenticated `/chat` reads and saves return `503`.
You can apply migrations explicitly with `python -m aibot migrate` before starting
the services. Follow the backup and rollback steps below before upgrading.

## Store an API key

1. Generate a dedicated Fernet key in a file outside the SQLite data volume.

   ```sh
   umask 077
   python -c 'from cryptography.fernet import Fernet; import sys; sys.stdout.buffer.write(Fernet.generate_key())' > /secure/path/arky-chat.key
   ```

2. Make the file readable by the bot and panel service user, UID `10001` in the
   image. On a Linux Docker host with ordinary UID mapping, set its ownership
   and permissions after generation:

   ```sh
   sudo chown 10001:10001 /secure/path/arky-chat.key
   sudo chmod 0400 /secure/path/arky-chat.key
   ```

   `umask 077` alone leaves the file owned by the generating host user. UID
   `10001` cannot read that file unless ownership or a restricted ACL permits it.
   Rootless Docker and Docker Desktop can map ownership differently. Verify
   readability as the service user on the target host. Mount the same file
   read-only into both services and set `AIBOT_CHAT_KEY_FILE` to its container path.

   For Compose, set `AIBOT_CHAT_KEY_HOST_FILE` to the host file and include
   `docker-compose.chat.yml` alongside `docker-compose.yml`. The overlay mounts
   the file at `/run/secrets/arky_chat_key` as a Docker secret in both services.
   File-backed Compose secrets retain host file permissions. The overlay does
   not change the file's owner or mode. Before starting services, check both
   mounts without printing the secret:

   ```sh
   for service in bot panel; do
     docker compose --env-file stack.env -f docker-compose.yml -f docker-compose.chat.yml \
       run --rm --no-deps --entrypoint python "$service" \
       -c 'from pathlib import Path; Path("/run/secrets/arky_chat_key").open("rb").read(1)'
   done
   ```

   These commands must exit successfully as the image's default UID `10001`.
   The overlay requires an existing host source file. A missing source can stop
   Docker before the application starts. The default Compose file needs no chat
   secret to start in off or keyless mode.

3. Open **Chat** in the panel navigation. The page is titled **Chat settings**.
   Under **Provider**, enter the base URL and model. Under **API key**, enter a
   replacement API key. Use a base path such as `https://provider.example/v1`.
   The bot appends `/chat/completions`. Hostnames must use ASCII. For an
   internationalized domain, supply its verified ASCII punycode spelling. The bot
   does not convert Unicode hosts.

4. Under **Reply behavior**, select **Enable model replies**, then select **Save**.
   Provider changes and enabling send the fixed prompt `Reply with OK.` before a
   revision-checked save. A failed verification or a concurrent save preserves
   the current settings. The page explains these conditions above **Save**.

A save that changes enabled chat to off skips verification and retained-key
decryption, including same-origin path or model changes. Changing the origin with
a stored key still requires replacement or explicit clearing. A replacement key
still needs a readable Fernet file for encryption. **Turn chat off** changes only
the enabled flag and needs neither the provider nor the Fernet file.

Editing provider settings while chat is already off is a different operation.
A changed complete provider tuple is verified. While chat stays off, an unreadable
retained key blocks any base URL or model change, even when the resulting tuple
is incomplete. Replace or clear the key in the same save.
Clearing a stored key changes the provider tuple. If the URL and model remain
set while chat is off, saving the clear sends a keyless verification request.
If that request fails, the stored key and all other settings remain unchanged.

To remove a stored key without contacting the provider or requiring a readable
Fernet file:

1. Select **Turn chat off** and confirm that chat is off.
2. Keep **Enable model replies** unchecked. Blank both the base URL and model,
   select **Clear stored key**, and save.
3. Confirm that the key status is `none` and chat is still off.

This procedure removes the active stored ciphertext. It does not revoke the key
at the provider or remove copies from backups. Restoring a complete provider
tuple triggers verification again, even while chat remains off.

The API key field is write-only. GET shows `none`, `configured`, or `unreadable`.
Blank retains a stored key only for the same canonical origin, defined by scheme,
hostname, and effective port. Changing that origin requires a replacement key or
**Clear stored key**. A path change on the same origin can retain the key.
Clearing explicitly allows keyless requests. An unreadable retained key blocks a
save that turns replies on or changes the base URL or model. Replace or clear the
key in that same save. The exception is the same-origin disable transition
described above: a save that turns enabled chat off can change the path or model
and keep the unreadable key. Saves that change only the reply-when-off text, and
**Turn chat off**, never read the key. The status reflects the panel's
mount only. If the bot has a missing or different Fernet file, the panel can show
`configured` while the bot returns the generic failure without contacting the
provider. Keep both mounts and paths in sync.

## Configure keyless LM Studio HTTP

Set `AIBOT_CHAT_LOCAL_ORIGIN` and `AIBOT_CHAT_LOCAL_IP` in both services. For example,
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

## Turn chat off or recover a key

Use **Turn chat off** to disable model replies without contacting the provider or
reading the Fernet file. You can also edit the fallback without decrypting a
retained key. A missing or invalid encryption file does not block application
startup or off replies. Operations that need the key fail closed.

Back up SQLite and the Fernet key separately. SQLite contains authenticated
ciphertext bound to the provider origin. It never contains the Fernet key.
Restore the matching key through the read-only secret mount to recover stored API
keys. If that key is lost, generate a new Fernet file and replace each provider API
key through the panel, or clear the key for a keyless provider. Generating a new
Fernet file cannot decrypt an old backup. Panel session secrets and Discord bot
tokens use their existing mechanisms and are not migrated.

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

## Assistant profiles and context

After migrations 007 and 008, **Chat settings** includes an **Assistant profiles
and context** form (`POST /chat/profiles`) with three controls:

- **Default assistant**: choose **Built-in assistant** (initial default) or an
  imported character card from the **Characters** page. Cards assigned as the
  default or as a channel override cannot be deleted until unassigned.
- **Model context size**: an integer from `2048` to `32768` tokens, defaulting
  to `4096`. The help text shows an approximate usable request size estimate
  after subtracting the mandatory fixed system text. Actual capacity varies with
  non-ASCII text, emoji, and active card fields.
- **Allowed channel assignments**: set each catalogued allowed channel to
  **Inherit** (uses **Default assistant**), **Built-in assistant** (explicitly
  overrides a card default), or a specific character card. Threads inherit their
  parent channel's override, or **Default assistant** when the parent is set to
  **Inherit**. Removing a channel from the allowlist deletes its override and
  bumps the settings revision; re-adding the channel starts on **Inherit**.

Select **Save assistant settings** to store these controls. Saving assistant
profiles, model context size, or per-channel overrides never probes or contacts
the provider and never reads the encryption file, even when model replies are on
or provider settings are blank. Saves use the same revision compare-and-swap
check as other chat settings, bump `chat_settings.revision`, and record a
`chat.profiles.update` audit entry containing IDs and counts only.

When **Built-in assistant** is active, the bot sends the unchanged two-message
legacy payload (the static instruction plus up to 4,000 characters of current
user text) at every context setting. If a selected character card is missing,
corrupt, or invalid when a mention is handled, the bot falls back to **Built-in
assistant** for that mention and logs `profile_unavailable` without card or
prompt content.

Every mention request sends exactly two messages (`system` and `user`) bounded
by both a `24,576`-byte (`24 KiB`) aggregate UTF-8 content cap and an estimated
input-token limit of `context_tokens - 1024` (reserving `512` output tokens and
`512` variance tokens). Input tokens are estimated as
`8 + sum(8 + ceil(utf8_bytes / 2))` per message (`24` framing tokens across two
messages, leaving `context_tokens - 1048` estimated content tokens across both
messages). For a character card, the bot reserves the mandatory fixed system
text (application instruction and sanitized assistant name, up to `512` UTF-8
bytes) and the current user text (first capped at 4,000 Unicode code points,
then trimmed if needed to fit), expands `{{char}}` and `{{user}}` once inside
card fields and examples only (never in Discord user text), drops or
prefix-trims optional static fields in fixed order (`scenario`, `personality`,
`description`, `reply_guidance`, `main_guidance`) when needed, and admits
recognized example dialogue blocks whole in order until the first overflow.

## Reply behavior

The permanent listener runs independently of the slash-command feature registry.
It accepts human messages in the configured guild and existing channel allowlist,
including threads whose parent is allowed. It requires a literal `<@BOT_ID>` or
`<@!BOT_ID>` in the message text. A reply ping or role mention alone does not count.

When off, a bare mention replies with the configured fallback. When on, a bare
mention is silent. The bot removes its own direct mention tokens and sends the
remaining current text, bounded to 4,000 characters (and further bounded to the
configured context budget when a character card is active), together with either
the built-in static instruction or the resolved character card's system message.
Other users' mention tokens, role mentions, and channel tokens remain in that
text, including their Discord IDs. The bot does not anonymize text or redact secrets
typed into the message. Inform guild users that enabled mentions forward this
text to the configured provider and are subject to that provider's data handling.
Attachments, reply references, saved
persona, and conversation history are not sent. No tools are available.

Both modes accept at most one mention per user per 10 seconds and per channel or
thread per 3 seconds. Cooldowns use monotonic time and at most 4,096 expiring
entries per bot process. Cooldown and capacity drops are silent. Restarting the
bot clears this in-memory state.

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

Settings are read for every event. Before posting any reply, the bot checks the
settings revision and channel eligibility again. Requests already sent cannot be
recalled. Any revision change, including a fallback-only edit, suppresses an
in-flight reply. That deliberate tradeoff uses one revision for all settings.
Eligibility changes after the final check or replies already posted cannot be
recalled.

The listener enables guild message events and leaves privileged Message Content
disabled. Real gateway delivery and content visibility still require verification
in a separate test application and test guild. See [verification](chat-verification.md).
