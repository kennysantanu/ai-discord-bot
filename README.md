# ai-discord-bot

A single-guild Discord bot with a SQLite-backed feature registry and a small admin panel. Features are modules you can switch on and off while the bot runs, and the bot's persona lives in the database, editable from the panel.

## What it does

- One Discord guild, configured by `AIBOT_GUILD_ID`. Interactions from any other guild are rejected.
- Slash commands are synced only to that guild, and any command left in the global scope is cleared on startup.
- Features are rows in SQLite. All three features (Deadlock stats, Reaction roles, and Chat) start off on a fresh database, and saved feature choices survive upgrades. Toggling a feature loads or unloads its module without a restart, and re-syncs the guild command tree for command-bearing features.
- The panel covers a live dashboard, feature switches (with links to Discord behavior, Model replies, Assistants & context, Tools, Privacy, Manage characters, and Reaction role boards), channel allowlisting, an audit log of every change, and settings for password rotation and session revocation.
- The persona, tone and behaviour text lives in the database and is edited in the panel, with history and restore. It is never committed.
- Enable **Chat** on the **Features** page to respond to direct mentions and replies in allowed channels and threads. While the Chat feature is enabled, generated replies start off and eligible messages receive the local reply `zzz`. Under **Features → Chat**, use **Discord behavior** for reply triggers, acknowledgement reactions, and typing indicators, **Model replies** for provider settings, **Assistants & context** for assistant selection and recent channel context, **Tools** for tool calling and web search, **Privacy** for privacy filters, and **Manage characters** for character cards. See [chat setup and behavior](docs/chat.md).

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

Python 3.11 and a Discord application with a bot token. To use recent channel context, which defaults to 10 messages, enable the **Message Content** privileged intent in the Discord Developer Portal and grant **Read Message History** in allowed channels. If Discord rejects Message Content at startup (`4014`), the bot logs `channel_context_unavailable` (`message_content_denied`) and reconnects once in degraded mode without Message Content so direct mentions keep working without channel history when the Chat feature is enabled.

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
local run needs the variables exported in your shell. Native runs use
`data/aibot.db` by default. Compose defaults to `/app/data/aibot.db`.

The panel runs as its own process and needs the same database:

```sh
python -m aibot run panel
```

It listens on `127.0.0.1:8080` by default. To bind a different local port in a
native run, set `AIBOT_PANEL_PORT` (for example,
`AIBOT_PANEL_PORT=9080 python -m aibot run panel`). On a fresh database the
first visitor is sent to `/setup` to create the admin password, so finish that
straight away and keep the port on loopback.

## Configuration

| Variable | Purpose |
| --- | --- |
| `DISCORD_TOKEN` | Bot token. Required. |
| `AIBOT_GUILD_ID` | The single guild the bot serves. Required. |
| `AIBOT_PANEL_ADDRESS` | Host bind address for the panel, default `127.0.0.1` (loopback HTTP). Set to `0.0.0.0` for LAN HTTPS after setting an admin password. |
| `AIBOT_PANEL_PORT` | Published host port for Compose (and listener port for native runs), default `8080`. |
| `DEADLOCK_API_KEY` | Optional key for the Deadlock stats module. |
| `AIBOT_SERVER_MEMBERS_INTENT` | Optional bot-only flag (`1` or `0`, default off) to request the privileged Server Members Intent for immediate rejoin role restoration. |

No admin password or password hash belongs in the environment.

## Deploy

The bot and panel build from `docker/Dockerfile` and share the `aibot-data` volume:

```sh
docker compose --env-file stack.env up -d --build
```

Open `http://localhost:8080` on the Docker host and finish `/setup`, or use `python -m aibot admin set-password` against the same database. An existing Tailscale Serve or reverse-proxy rule can expose `/setup` even while Docker publishes on loopback. Check those routes before exposing a fresh stack. Once the admin password is set, set `AIBOT_PANEL_ADDRESS=0.0.0.0`, redeploy, and open `https://<docker-host-lan-ip>:8080`. Accept the self-signed certificate warning. Prefer `0.0.0.0` over a specific LAN IP because an address change can cause Docker to fail to bind. After switching to `AIBOT_PANEL_ADDRESS=0.0.0.0`, an existing Tailscale Serve or reverse-proxy upstream pointing at `http://127.0.0.1:<port>` will fail. For Tailscale Serve, change the upstream to `https+insecure://127.0.0.1:<port>`; for other proxies, use `https://` with upstream certificate verification disabled for this hop. Or remove the rule. If Safari does not keep the `Secure` setup cookie over `http://localhost`, use another browser for loopback setup or run `python -m aibot admin set-password` followed by LAN HTTPS. See `docs/operations.md` for the Portainer stack steps, volume ownership, upgrade notes, and the password CLI.

## CLI

```sh
python -m aibot migrate                          # apply migrations and seed features
python -m aibot run bot|panel                    # run one service
python -m aibot commands clear-global --yes      # manually clear global app commands
python -m aibot admin set-password               # initialize or rotate the panel password
python -m aibot admin reset-password --force     # reopen /setup (including on an exposed stack)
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
