# v1 to v2 cutover

The v1 bot synced slash commands globally (`guild=None`). v2 syncs
commands only to the single configured guild (`AIBOT_GUILD_ID`). If global
commands from v1 remain registered when v2 starts, Discord displays duplicate
copies of commands such as `/dl`.

## Cutover steps

1. **Stop v1**

   Stop the v1 bot container so it cannot re-register global commands:

   ```sh
   docker compose down
   ```

2. **Prepare v2 environment and storage**

   Create `stack.env.v2` from `stack.env.v2.example` and set `DISCORD_TOKEN`,
   `AIBOT_GUILD_ID`, `AIBOT_ADMIN_PASSWORD_HASH`, and `AIBOT_SESSION_SECRET`
   (plus `DEADLOCK_API_KEY` if you use an API key for `/dl`). Generate
   `AIBOT_ADMIN_PASSWORD_HASH` with `python -m aibot admin hash-password`,
   which outputs colon-separated `scrypt:<n>:<r>:<p>:<salt_b64>:<hash_b64>`
   hashes.

   - **Named volume (default in `docker-compose.v2.yml`)**: The `aibot-data`
     named volume inherits `appuser` (`10001:10001`) ownership automatically
     from `/app/data` in the container image.
   - **Bind mount**: If you replace `aibot-data:/app/data` with a host bind
     mount, you must `chown` the host directory to UID/GID `10001` before
     starting the container so `appuser` can create and write the SQLite
     database:

     ```sh
     chown -R 10001:10001 /path/to/host/data
     ```

3. **Clear leftover global commands once**

   Run the one-time admin command (dry-run without `--yes` exits 1 and explains
   what it would do; pass `--yes` to execute):

   ```sh
   docker compose -f docker-compose.v2.yml --env-file stack.env.v2 run --rm bot \
     python -m aibot commands clear-global --yes
   ```

   Wait until the log shows `remaining_commands=0`.

4. **Start v2**

   ```sh
   docker compose -f docker-compose.v2.yml --env-file stack.env.v2 up -d --build
   ```

5. **Verify in Discord**

   In the configured server, open the slash-command picker and verify that
   exactly one copy of `/dl` (and its subcommands) appears.

## Admin panel port

`docker-compose.v2.yml` publishes the admin panel on loopback only:

```yaml
ports:
  - "127.0.0.1:${AIBOT_PANEL_PUBLISH_PORT:-8080}:${AIBOT_PANEL_PORT:-8080}"
```

- **Host publish port**: Set `AIBOT_PANEL_PUBLISH_PORT` (in `stack.env.v2`,
  your shell, or Portainer's environment variables) to change the host loopback
  port without modifying `docker-compose.v2.yml`. For example:

  ```sh
  AIBOT_PANEL_PUBLISH_PORT=9080 docker compose -f docker-compose.v2.yml --env-file stack.env.v2 up -d
  ```

- **Container port**: Set `AIBOT_PANEL_PORT` (in `stack.env.v2`, your shell, or
  Portainer's environment variables) to change the container listening port
  without modifying `docker-compose.v2.yml`; the panel container mapping and
  healthcheck both read `AIBOT_PANEL_PORT`. Keep `127.0.0.1` as the host bind
  address so the panel stays on loopback.

## Portainer stack

To deploy v2 as a Portainer Git stack instead of running Docker Compose locally:

1. Open **Stacks -> Add stack** and choose **Repository**.
2. Set the repository to `kennysantanu/ai-discord-bot`, branch to `develop`,
   and compose path to `docker-compose.v2.yml`. If the repository is private,
   enable authentication and provide Git credentials (and registry credentials
   if pulling from a private registry).
3. In the **Environment variables** editor, click **Load variables from .env
   file** with `stack.env.v2.example` and fill in the values in Portainer
   (`DISCORD_TOKEN`, `AIBOT_GUILD_ID`, `AIBOT_ADMIN_PASSWORD_HASH` in
   `scrypt:<n>:<r>:<p>:<salt_b64>:<hash_b64>` format from
   `python -m aibot admin hash-password`, and `AIBOT_SESSION_SECRET`, plus
   optional `DEADLOCK_API_KEY` and any default overrides such as
   `AIBOT_PANEL_PORT` or `AIBOT_PANEL_PUBLISH_PORT`).
4. Deploy the stack. Portainer names the persistent data volume
   `<stack>_aibot-data`. After pushing updates to Git, redeploy with **Re-pull
   image and redeploy** (or a forced rebuild), because `pull_policy: build` can
   otherwise reuse a cached image; you can also enable optional GitOps polling
   or a webhook for automatic updates.
5. Start the stack first; when reusing the v1 Discord application, open the
   running `bot` container console and run the one-time clear:

   ```sh
   python -m aibot commands clear-global --yes
   ```

   A brief window with duplicate slash commands before the clear completes is
   expected. Wait until the log shows `remaining_commands=0`.
6. If Portainer targets a remote Docker host, `127.0.0.1:8080` binds on that
   remote host, so Tailscale Serve belongs on that Docker host.
