# ai-discord-bot

A single-guild Discord bot with a SQLite-backed feature registry and a small admin panel. Features are modules you can switch on and off while the bot runs, and the bot's persona lives in the database, editable from the panel.

## What it does

- One Discord guild, configured by `AIBOT_GUILD_ID`. Interactions from any other guild are rejected.
- Slash commands are synced only to that guild, and any command left in the global scope is cleared on startup.
- Features are rows in SQLite. Toggling one loads or unloads its module and re-syncs the guild command tree, without a restart.
- The panel covers a live dashboard, feature switches, reaction-role board management, persona editing with history and restore, an audit log of every change, and settings for password rotation and session revocation.
- The persona, tone and behaviour text lives in the database and is edited in the panel, with history and restore. It is never committed.
- In allowed channels and threads, the bot responds to direct mentions and replies to its messages. Generated replies start off and eligible messages receive the local reply `zzz`. The **Chat** page configures the reply trigger, acknowledgement reaction, typing indicator, provider, and recent channel context. See [chat setup and behavior](docs/chat.md).

## Layout

```
aibot/
  bot/          Discord client, feature reconciliation, heartbeat
  core/         config, SQLite access, migrations, feature registry, logging
  panel/        FastAPI admin panel, auth, templates, static assets
  migrations/   numbered SQL migrations
modules/        feature modules, each with a manifest and a cog
docker/         container image
docs/           operations guide
tests/          unittest suite
```

## Quick start

Python 3.11 and a Discord application with a bot token. To use recent channel context, which defaults to 10 messages, enable the **Message Content** privileged intent in the Discord Developer Portal and grant **Read Message History** in allowed channels. If Discord rejects Message Content at startup (`4014`), the bot logs `channel_context_unavailable` (`message_content_denied`) and reconnects once in degraded mode without Message Content so direct mentions keep working without channel history.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export DISCORD_TOKEN=your-bot-token
export AIBOT_GUILD_ID=your-guild-id
python -m aibot migrate
python -m aibot run bot
```

Configuration is read from the environment. `stack.env.example` exists for
compose deployments, and nothing in the Python process loads that file, so a
local run needs the variables exported in your shell. `AIBOT_DB_PATH` defaults
to `data/aibot.db` when unset; the example file points it at `/app/data/aibot.db`,
which is a container path.

The panel runs as its own process and needs the same database:

```sh
python -m aibot run panel
```

It listens on `127.0.0.1:8080` by default. On a fresh database the first visitor is sent to `/setup` to create the admin password, so finish that straight away and keep the port on loopback.

## Configuration

| Variable | Purpose |
| --- | --- |
| `DISCORD_TOKEN` | Bot token. Required. |
| `AIBOT_GUILD_ID` | The single guild the bot serves. Required. |
| `AIBOT_DB_PATH` | SQLite file, default `/app/data/aibot.db` in the image. |
| `AIBOT_SESSION_SECRET` | Panel cookie signing secret. Generated and stored if blank. |
| `AIBOT_PANEL_PORT` | Container listening port, default `8080`. |
| `AIBOT_PANEL_PUBLISH_PORT` | Host loopback port, default `8080`. |
| `DEADLOCK_API_KEY` | Optional key for the Deadlock stats module. |
| `AIBOT_REACTION_ROLES_MEMBER_INTENT` | Optional bot-only flag (`1` or `0`, default `0`) to request the privileged Server Members Intent for immediate rejoin role restoration. |
| `AIBOT_CHAT_KEY_FILE` | Optional Fernet key file path. When unset, the panel creates `<db directory>/chat.key` on first run only when no encrypted provider key is stored, so no env or extra mount is required. By default the key and database share the data volume and should be backed up together. A separate read-only mount is still available for stronger separation. |
| `AIBOT_CHAT_LOCAL_ORIGIN`, `AIBOT_CHAT_LOCAL_IP` | Exact HTTP origin and expected IP for one keyless local provider. Both must be set together. |
| `AIBOT_ENV`, `AIBOT_LOG_LEVEL` | `dev`, `test` or `prod`, defaulting to `dev`; and a log level. |

No admin password or password hash belongs in the environment.

## Deploy

Both services build from `docker/Dockerfile` and share the `aibot-data` volume:

```sh
docker compose --env-file stack.env up -d --build
```

The panel is published on loopback only, so put a tunnel or reverse proxy in front of it if you need remote access. See `docs/operations.md` for the Portainer stack steps, volume ownership, and the password CLI.

## CLI

```sh
python -m aibot migrate                          # apply migrations and seed features
python -m aibot run bot|panel                    # run one service
python -m aibot commands clear-global --yes      # manually clear global app commands
python -m aibot admin set-password               # rotate the panel password
python -m aibot admin reset-password --force     # return the panel to setup mode
```

## Tests

```sh
python3 -m unittest discover -s tests
```

The host run skips panel tests when the panel dependencies are absent. To run everything:

```sh
uv run --python 3.11 --with-requirements requirements.txt python -m unittest discover -s tests
```

Chat-specific verification and unverified provider compatibility are documented in
[the chat verification guide](docs/chat-verification.md).
