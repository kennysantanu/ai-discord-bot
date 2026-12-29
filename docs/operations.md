# Operations

How to deploy and run the bot. Local compose commands assume the repository
root and a `stack.env` file created from `stack.env.example`.

## Environment

Set `DISCORD_TOKEN` and `AIBOT_GUILD_ID`, plus `DEADLOCK_API_KEY` if `/dl`
should use an API key. No admin password or hash goes in the environment; the
panel stores its own scrypt credential in SQLite and, in production, loads or
generates its session secret in SQLite.

When upgrading an existing stack that used the retired variables, copy the old
`AIBOT_PANEL_PUBLISH_PORT` value into `AIBOT_PANEL_PORT` (if the old
`AIBOT_PANEL_PUBLISH_PORT` and `AIBOT_PANEL_PORT` values differed, the publish
port determined the host URL). Production ignores `AIBOT_SESSION_SECRET` and
uses the SQLite signing secret with stack-scoped cookie names, so users sign in
once after the upgrade.

## Storage

The default is the `aibot-data` named volume, which inherits `appuser`
(`10001:10001`) ownership from `/app/data` in the image.

If you replace `aibot-data:/app/data` with a host bind mount, chown the host
directory to UID/GID `10001` before starting the container, otherwise `appuser`
cannot create or write the SQLite database:

```sh
chown -R 10001:10001 /path/to/host/data
```

## Commands and startup purge

The bot owns only the single configured guild. On every start it reads the
global application command scope and clears it when anything is registered
there, because slash commands left in that scope by an older bot show up in the
guild even when their feature is off. The log line is
`global command purge action=purged count=N` or `action=skipped count=0`.

If a start cannot clear the scope, it logs a warning and continues. Run the
same step by hand when you need it:

```sh
docker compose -f docker-compose.yml --env-file stack.env run --rm bot \
  python -m aibot commands clear-global --yes
```

Without `--yes` the command only reports what it would remove and exits 1. Wait
for `remaining_commands=0` in the log.

## Channels

Slash commands are gated by a per-channel allowlist managed at `/channels` in
the admin panel. An empty allowlist denies every channel, so after upgrading to
this release the bot will not respond anywhere in the server until you allow at
least one channel (and removing the last channel silences it again). Threads
and forum posts inherit access from their parent channel, and blocked slash
commands reply ephemerally to the invoker with no channel-visible output.

The bot publishes visible channels from its gateway cache on ready and on each
heartbeat tick so the panel stays token-free. Panel startup applies pending
migrations automatically, and `/healthz` checks database availability and schema
compatibility independently of bot readiness, returning `503` if the database is
behind or ahead of the packaged migrations.

### Channel ordering and migration 019

Four admin panel lists share Discord channel ordering: the **Channels** page
(`/channels`), **Allowed channel assignments** on `/chat/profiles`,
**Per-channel tool opt-ins** on `/chat/tools`, and the **Discord channel**
dropdown when creating a reaction-role board (`/reaction-roles/new`). The
Reaction roles **unlocks** summary remains alphabetical because it comes from
the role catalog rather than the channel catalog and is scanned by channel name.

Migration `019_channel_positions.sql` adds nullable `position` and
`category_position` columns to `guild_channels`. The first successful catalog
publication by the upgraded bot (on ready, heartbeat tick, or reaction-roles
catalog refresh) fills those columns from the gateway cache.

Once any row in a guild's `guild_channels` catalog has `position` or
`category_position` populated, all four lists use Discord ordering:
uncategorized channels first (including visible channels whose category is
hidden from the bot), then categories with known positions before categories
with missing positions. Within each group, text, announcement, forum, and media
channels appear before voice and stage channels, and known channel positions
appear before missing positions within each bucket (position `0` is valid).
Tied positioned categories and channels break ties numerically by Discord ID
before falling back to case-insensitive name and stored ID; missing-position
rows sort by case-insensitive name and stored ID. When both position columns are
`NULL` across the entire guild catalog, each list preserves its alphabetical
fallback order with uncategorized channels last (and the board channel dropdown
sorts channels in same-named categories together by channel name and ID).

**Rollout.** Back up the shared SQLite database before upgrading and deploy the
bot and panel in the same window. Both services apply pending migrations at
startup, so either can start first. Once either service applies migration 019,
an already-running schema-18 bot can continue writing to `guild_channels`, while
an already-running schema-18 panel returns `503` on `/healthz` because the
database is ahead of its packaged migrations. Restarting either untouched
schema-18 service against schema 19 fails until it is upgraded. The upgraded
panel stays on the alphabetical fallback until the upgraded bot publishes
positions.

**Rollback.** For a coordinated code rollback against a schema-19 database,
revert the bot and panel together and package the byte-identical
`aibot/migrations/019_channel_positions.sql` under the same filename in both
rollback images. For a bot-only code revert, stop the upgraded bot, clear both
`position` and `category_position` to `NULL` across `guild_channels` for each
affected guild, and then start the reverted bot (with `019_channel_positions.sql`
still packaged) so the upgraded panel returns to its alphabetical fallback
instead of reading stale positions. Running untouched schema-18 images requires
restoring the pre-019 database backup and accounting for writes made after the
backup.

## Chat

All three registered features (**Deadlock stats**, **Reaction roles**, and
**Chat**) seed as `disabled` (`desired=0`, `revision=0`, `applied_revision=0`)
on a fresh database. Upgrades insert the missing `chat` row as `disabled` via
`INSERT OR IGNORE` and preserve existing feature rows and saved Chat settings.

**Release order and enablement.** Run `python -m aibot migrate` from the new
build against the shared database before opening the new panel, or wait for the
new bot or standard panel CLI (`python -m aibot run panel`) startup to seed the
`chat` row. The **Features** page renders cards from database rows, and all
five Chat links (**Discord behavior**, **Model replies**, **Assistants &
context**, **Tools**, and **Privacy**) plus **Manage characters** stay available
and editable regardless of toggle state. On deployments that used
Chat, enable **Chat** on **Features** after the new bot starts, wait for the
enabled revision to show `applied`, and verify a response in an allowed channel.

Once the Chat feature is enabled, generated replies start off with a local `zzz`
reply to direct mentions in allowed channels.

**Rollback.** Builds from before Chat became a feature ignore the `chat` feature
row for message handling and keep running the legacy listener, so they can still
reply with `zzz` even when generated replies are off and the `chat` row is
`disabled`. If a rollback must keep Chat silent on a build from before Chat
became a feature, clear the configured guild's channel allowlist on
**Channels**; note that clearing the allowlist also blocks slash commands in
those channels.

When `AIBOT_CHAT_KEY_FILE` is unset, the panel creates `<db directory>/chat.key`
(mode `0600`) on first run when no encrypted API key is stored yet, so no
environment variable or extra mount is required. By default the key and database
share the data volume (`aibot-data`); back them up together. A separate read-only
mount via `AIBOT_CHAT_KEY_FILE` is still available for stronger separation. See
[chat setup](chat.md) for explicit key overrides, UID `10001` readability checks,
and key recovery. The panel's key status checks only its own path, and the bot
needs the same readable key file.

Back up SQLite before migration 006. An older image cannot use a version 6
database. [Rollback requires the pre-006 backup](chat.md#back-up-and-roll-back-migration-006).
Both the bot and panel startup entry points (as well as `python -m aibot migrate`)
apply pending migrations on startup. The panel returns `503` on `/healthz` when
the database schema does not match the packaged migrations.

Invalid or half-set `AIBOT_CHAT_LOCAL_ORIGIN` and `AIBOT_CHAT_LOCAL_IP` values stop
services and config-loading CLI commands, even while chat is off. A missing or
invalid Fernet file does not block application startup. File-backed Compose
secret sources must still exist for Docker to mount them.

Enabled mentions send the current text to the provider. Other users' mention
tokens and channel IDs remain in that text. **Recent channel context** starts
at `0` on fresh installs and upgrades. Setting a positive value (`1–25`) sends
recent messages from the same allowed channel or thread to the configured
provider on accepted mentions, which can include people who never mentioned the
bot. The bot stores no transcript; the configured provider's retention policy
applies. Review the [outbound text and context behavior](chat.md#reply-behavior)
before enabling chat or recent channel context for a guild.

For recent channel context, enable the **Message Content** privileged intent in
the Discord Developer Portal and grant the bot **Read Message History** in each
allowed channel (threads inherit channel access). The bot sets
`max_messages=None` so enabling Message Content does not keep a rolling gateway
message cache. If Discord rejects Message Content at Gateway Identify (`4014`),
the bot logs `channel_context_unavailable` with reason `message_content_denied`,
cleans up the failed attempt, and makes one fresh connection attempt without
Message Content and with channel context disabled. Direct mentions continue to
work through Discord's mention content exception; restart the bot after
restoring Message Content access in the Developer Portal to resume channel
context. If **Read Message History** is denied in a channel while context is
positive, the bot logs `history_permission_denied`, answers from the current
message with context unavailable, and posts one ordinary no-ping channel message
instead of a referenced reply.

## Local SearXNG search service

`docker-compose.yml` defines a dedicated `searxng` service built from a pinned
official SearXNG image (`docker/searxng/Dockerfile` and `docker/searxng/settings.yml`)
on a separate non-internal `search` bridge network:

- `bot` joins `default` and `search` and receives `AIBOT_SEARXNG_ORIGIN` (default
  `http://searxng:8080`). Bot and panel startup remain independent of `searxng`
  health; a missing or invalid `AIBOT_SEARXNG_ORIGIN` disables web search while
  leaving chat available.
- `panel` stays on `default` only. `searxng` joins `search` only and receives no
  application volume, Discord token, or provider API key.
- `searxng` publishes no host port. Check its health from inside the container.
  The command prints `200` when healthy.

  ```sh
  docker compose --env-file stack.env exec -T searxng \
    /usr/local/searxng/.venv/bin/python -c \
    "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=1.5); print(r.status); raise SystemExit(r.status != 200)"
  ```

  For a stack running under a different project name, such as a Portainer stack,
  pass `-p <stack>` to target its container, or run the Python command in the
  container console.
- Container logs use Docker's `local` driver (`max-size: "5m"`, `max-file: "2"`)
  with Granian HTTP access logs disabled (`GRANIAN_LOG_ACCESS_ENABLED=false`) so
  search queries are not retained in request logs.
- Settings are baked into `/opt/aibot-searxng/settings.yml` via
  `SEARXNG_SETTINGS_PATH` (outside `/etc/searxng`) and a fresh `SEARXNG_SECRET` is
  generated in memory on every container start without printing or persisting it.

To disable search immediately without restarting containers, turn **Enable chat
tools globally** off under **Features → Chat → Tools**. For a full application
rollback after migration `011_chat_tools.sql`, retain byte-identical
`aibot/migrations/011_chat_tools.sql` in both rebuilt images; see
[chat rollback](chat.md#upgrade-and-roll-back-migration-011).

## Reaction roles

Reaction roles is seeded as `disabled` by default. Enable it from **Features**
in the admin panel and manage boards via **Features → Reaction roles → Manage
reaction role boards** (`/reaction-roles`).

### Migration 017

`aibot/migrations/017_reaction_roles.sql` adds the `reaction_role_boards`,
`reaction_role_bindings`, `reaction_role_member_roles`, `reaction_role_sources`,
`guild_roles`, and `guild_emojis` tables, and adds catalog freshness and Members
intent status columns to `bot_status`.

Before upgrading, take a consistent pre-017 SQLite backup and retain its
matching chat key file where applicable. Deploy the bot and panel together with
the same migration file. After startup, confirm `GET /healthz` returns `200`,
verify schema version `17` with no foreign-key violations (`PRAGMA foreign_key_check`),
and confirm `reaction_roles` is seeded `disabled` before enabling it.

### Server Members Intent and fallback

Immediate role restoration on `on_member_join` is opt-in via the bot-only
environment variable `AIBOT_SERVER_MEMBERS_INTENT=1` (off by default; the
deprecated alias `AIBOT_REACTION_ROLES_MEMBER_INTENT` is still accepted when
`AIBOT_SERVER_MEMBERS_INTENT` is unset or blank).
To use it, enable **Server Members Intent** under **Bot → Privileged Gateway Intents**
in the Discord Developer Portal, obtain Discord approval if required, and restart
the bot.

When `AIBOT_SERVER_MEMBERS_INTENT=1` is set and Discord rejects privileged
intents at Gateway Identify (`4014`), the bot retries up to three attempts:
both privileged intents, then Message Content alone, then neither. When the
option is off, it tries Message Content and then neither. When Members intent is
off or dropped during fallback, the panel displays **Rejoin restore delayed** and
normal reaction handling continues; eligible rejoin restorations run on the next
READY or enable sweep.

### Rollback

For operational rollback, disable `reaction_roles` in the panel and verify its
status is `disabled` with `revision = applied_revision`. Disabling stops the
module while preserving boards, Discord messages, reactions, roles, and
assignments.

Migration `017_reaction_roles.sql` is forward-only. To roll back application
code against an already-migrated database, include the byte-identical
`017_reaction_roles.sql` under the same filename in both rollback images because
the migrator rejects databases ahead of packaged migrations and checks filenames
and SHA-256 checksums. Running an untouched pre-017 image requires restoring the
pre-017 SQLite backup and its matching chat key, while accounting separately for
writes after the backup and for Discord messages and role changes that a
database restore cannot undo.

## Panel password

On a fresh database the panel redirects to `/setup`, where you set the initial
password once. The first visitor while no credential exists becomes the admin,
so finish `/setup` immediately after the first deploy while the panel stays on
loopback.

Use `python -m aibot admin set-password` against the stack's database for
rotation, headless setup, and initialization before LAN exposure. It works on a
fresh database, revokes active sessions on rotation, and completes setup without
reopening `/setup`. Run it inside the panel container console or with
`docker compose exec`:

```sh
docker compose --env-file stack.env exec panel python -m aibot admin set-password
```

`set-password` prompts twice and accepts `--stdin` to read one password line
from standard input for non-interactive sources. `--stdin` disables `getpass`,
so a password typed at a terminal echoes.

For recovery when you must return a stack to first-run mode, `reset-password --force`
deletes the stored credential, revokes every session, and reopens `/setup`
immediately, including on a LAN-bound stack. Without `--force` it refuses and
exits 1. Before running it, restrict the panel publish to `127.0.0.1` and close
any Tailscale Serve or reverse-proxy route to that port, then finish setup
before restoring access:

```sh
docker compose --env-file stack.env exec panel python -m aibot admin reset-password --force
```

## Panel port

Compose publishes the panel using `AIBOT_PANEL_ADDRESS` and `AIBOT_PANEL_PORT`,
forwarding to container port `8080`:

```yaml
ports:
  - "${AIBOT_PANEL_ADDRESS:-127.0.0.1}:${AIBOT_PANEL_PORT:-8080}:8080"
```

In Compose, `AIBOT_PANEL_PORT` sets the published host port while Uvicorn always
listens on port `8080` inside the container. In native Python runs
(`python -m aibot run panel`), `AIBOT_PANEL_PORT` sets Uvicorn's listening port
directly. To publish Compose on a different host port:

```sh
AIBOT_PANEL_PORT=9080 docker compose -f docker-compose.yml \
  --env-file stack.env up -d
```

Keep `AIBOT_PANEL_ADDRESS=127.0.0.1` for first-run setup. Open
`http://localhost:8080` on the Docker host and finish `/setup`, or run
`python -m aibot admin set-password` against the same database. Check that no
existing Tailscale Serve or reverse-proxy rule exposes `/setup` before
initializing a fresh stack. If Safari opens `http://localhost` and does not keep
the `Secure` setup cookie, use another browser for loopback setup or run
`python -m aibot admin set-password` followed by LAN HTTPS rather than weakening
the cookie.

Once the admin password is set, set `AIBOT_PANEL_ADDRESS=0.0.0.0`, redeploy, and
open `https://<docker-host-lan-ip>:8080` (accepting the self-signed certificate
warning). Prefer `0.0.0.0` for hosts with changing addresses because binding a
stale LAN IP can prevent Docker from starting the container. If a deployment
needs a specific bind address, use a reserved address. After switching to
`AIBOT_PANEL_ADDRESS=0.0.0.0`, an existing Tailscale Serve or reverse-proxy
upstream pointing at `http://127.0.0.1:<port>` will fail. For Tailscale Serve,
change the upstream to `https+insecure://127.0.0.1:<port>`; for other proxies,
use `https://` with upstream certificate verification disabled for this hop.
Or remove the rule.

For any non-loopback `AIBOT_PANEL_ADDRESS`, the panel serves HTTPS on container
port `8080` using a self-signed ECDSA P-256 certificate and private key stored
together at `<db directory>/panel-tls.pem` (mode `0600`). Certificates are
issued for 365 days and reused on restart while valid with at least 30 days
remaining and the required SANs. Renewal runs at HTTPS startup, so a process
that stays up through expiry needs a restart to pick up a replacement
certificate. Loopback binds serve HTTP and leave any existing bundle untouched.

Verify health according to the active mode:

```sh
# Loopback HTTP
curl --fail http://127.0.0.1:8080/healthz

# LAN HTTPS (self-signed certificate)
curl --fail --insecure https://<docker-host-lan-ip>:8080/healthz
```

## Portainer stack

1. Open **Stacks -> Add stack** and choose **Repository**.
2. Repository `kennysantanu/ai-discord-bot`, branch `develop`, compose path
   `docker-compose.yml`. A private repository needs Git credentials.
3. In **Environment variables**, use **Load variables from .env file** with
   `stack.env.example`, then fill in `DISCORD_TOKEN` and `AIBOT_GUILD_ID`.
   Optional values: `AIBOT_PANEL_ADDRESS`, `AIBOT_PANEL_PORT`,
   `DEADLOCK_API_KEY`, `AIBOT_SERVER_MEMBERS_INTENT`.
4. Deploy on loopback first, then finish setup. Portainer names the data volume
   `<stack>_aibot-data`.
5. If Portainer targets a remote Docker host, `127.0.0.1:8080` binds on that
   remote host's loopback interface, not your laptop. For headless setup on a
   remote host, run `python -m aibot admin set-password` in the panel container
   console before setting `AIBOT_PANEL_ADDRESS=0.0.0.0` (or placing Tailscale
   Serve on that host).
6. After pushing to Git, redeploy with **Re-pull image and redeploy** or a
   forced rebuild, because `pull_policy: build` can reuse a cached image.
   Repository polling or a configured webhook can also redeploy a `develop`
   stack automatically when a PR merges.
