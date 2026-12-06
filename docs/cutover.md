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

   Create `stack.env.v2` from `stack.env.v2.example` with `DISCORD_TOKEN` and
   `AIBOT_GUILD_ID`.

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
   docker compose -f docker-compose.v2.yml run --rm bot \
     python -m aibot commands clear-global --yes
   ```

   Wait until the log shows `remaining_commands=0`.

4. **Start v2**

   ```sh
   docker compose -f docker-compose.v2.yml up -d --build
   ```

5. **Verify in Discord**

   In the configured server, open the slash-command picker and verify that
   exactly one copy of `/dl` (and its subcommands) appears.

## Admin panel port

`docker-compose.v2.yml` publishes the admin panel on loopback only:

```yaml
ports:
  - "127.0.0.1:${AIBOT_PANEL_PUBLISH_PORT:-8080}:8080"
```

- **Host publish port**: Set the Compose variable `AIBOT_PANEL_PUBLISH_PORT`
  (in your shell or `.env` file) to change the host loopback port without
  modifying `docker-compose.v2.yml`. For example:

  ```sh
  AIBOT_PANEL_PUBLISH_PORT=9080 docker compose -f docker-compose.v2.yml up -d
  ```

- **Container port**: Changing `AIBOT_PANEL_PORT` inside the container requires
  updating and rebuilding the port mapping in `docker-compose.v2.yml` so the
  container side (`:8080`) matches the new listening port. Keep `127.0.0.1` as
  the host bind address so the panel stays on loopback.
