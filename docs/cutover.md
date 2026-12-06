# Arky v1 to v2 Cutover

Arky v1 synced slash commands globally (`guild=None`), whereas Arky v2 syncs
commands only to the single configured guild (`ARKY_GUILD_ID`). If global
commands from v1 remain registered when v2 starts, Discord displays duplicate
copies of commands such as `/dl`.

## Cutover Steps

1. **Stop v1**

   Stop the v1 bot container so it cannot re-register global commands:

   ```sh
   docker compose down
   ```

2. **Prepare v2 environment and storage**

   Create `stack.env.v2` from `stack.env.v2.example` with `DISCORD_TOKEN` and
   `ARKY_GUILD_ID`.

   - **Named volume (default in `docker-compose.v2.yml`)**: The `arky-data`
     named volume inherits `appuser` (`10001:10001`) ownership automatically
     from `/app/data` in the container image.
   - **Bind mount**: If you replace `arky-data:/app/data` with a host bind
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
     python -m arky commands clear-global --yes
   ```

   Wait for the log confirming global commands were cleared with
   `remaining_commands=0`.

4. **Start v2**

   ```sh
   docker compose -f docker-compose.v2.yml up -d --build
   ```

5. **Verify in Discord**

   In the configured server, open the slash-command picker and verify that
   exactly one copy of `/dl` (and its subcommands) appears.
