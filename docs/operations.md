# Operations

How to deploy and run the bot. Local compose commands assume the repository
root and a `stack.env.v2` file created from `stack.env.v2.example`.

## Environment

Set `DISCORD_TOKEN` and `AIBOT_GUILD_ID`, plus `DEADLOCK_API_KEY` if `/dl`
should use an API key. No admin password or hash goes in the environment; the
panel stores its own scrypt credential in SQLite and generates its own session
secret when `AIBOT_SESSION_SECRET` is left blank.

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
docker compose -f docker-compose.v2.yml --env-file stack.env.v2 run --rm bot \
  python -m aibot commands clear-global --yes
```

Without `--yes` the command only reports what it would remove and exits 1. Wait
for `remaining_commands=0` in the log.

## Panel password

On a fresh database the panel redirects to `/setup`, where you set the initial
password once. The first visitor while no credential exists becomes the admin,
so finish `/setup` immediately after the first deploy, and keep the panel port
on loopback.

Rotate or reset later inside the panel container console, or with
`docker compose exec`:

```sh
python -m aibot admin set-password
python -m aibot admin reset-password --force
```

`set-password` prompts twice, revokes all active sessions, and accepts
`--stdin` to read one password line from standard input. `--stdin` disables
`getpass`, so a password typed at a terminal echoes.

`reset-password` deletes the stored credential, revokes every session, and
returns the panel to first-run mode. Without `--force` it refuses and exits 1.

## Panel port

The panel is published on loopback only:

```yaml
ports:
  - "127.0.0.1:${AIBOT_PANEL_PUBLISH_PORT:-8080}:${AIBOT_PANEL_PORT:-8080}"
```

`AIBOT_PANEL_PUBLISH_PORT` changes the host loopback port.
`AIBOT_PANEL_PORT` changes the container listening port, and the healthcheck
reads it too. Keep `127.0.0.1` as the host bind address so the panel stays
private.

```sh
AIBOT_PANEL_PUBLISH_PORT=9080 docker compose -f docker-compose.v2.yml \
  --env-file stack.env.v2 up -d
```

## Portainer stack

1. Open **Stacks -> Add stack** and choose **Repository**.
2. Repository `kennysantanu/ai-discord-bot`, branch `develop`, compose path
   `docker-compose.v2.yml`. A private repository needs Git credentials.
3. In **Environment variables**, use **Load variables from .env file** with
   `stack.env.v2.example`, then fill in `DISCORD_TOKEN` and `AIBOT_GUILD_ID`.
   Optional values: `DEADLOCK_API_KEY`, `AIBOT_SESSION_SECRET`,
   `AIBOT_PANEL_PORT`, `AIBOT_PANEL_PUBLISH_PORT`.
4. Deploy, then open the panel and finish first-run setup at `/setup`. Portainer
   names the data volume `<stack>_aibot-data`.
5. After pushing to Git, redeploy with **Re-pull image and redeploy** or a
   forced rebuild, because `pull_policy: build` can reuse a cached image. GitOps
   polling or a webhook can automate it.
6. If Portainer targets a remote Docker host, `127.0.0.1:8080` binds on that
   remote host, so Tailscale Serve belongs there, not on your laptop.
