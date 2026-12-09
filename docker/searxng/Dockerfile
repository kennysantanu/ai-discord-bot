# syntax=docker/dockerfile:1
# Pinned official SearXNG multi-arch manifest digest (searxng/searxng:2026.12.6-410179429).
# Re-verify aibot/core/_searxng_selectors.py and upstream paths when updating this pin.
FROM searxng/searxng:2026.12.6-410179429@sha256:649ac027b32c7175cd21f7dfb52d2aac208a4366d8fdb5df9861320b8c377581

RUN install -dm0555 -o 977 -g 977 /opt/aibot-searxng

COPY --chown=977:977 --chmod=0444 settings.yml /opt/aibot-searxng/settings.yml
COPY --chown=977:977 --chmod=0555 entrypoint.sh /opt/aibot-searxng/entrypoint.sh

ENV SEARXNG_SETTINGS_PATH="/opt/aibot-searxng/settings.yml" \
    GRANIAN_HOST="0.0.0.0" \
    GRANIAN_LOG_ACCESS_ENABLED="false"

ENTRYPOINT ["/opt/aibot-searxng/entrypoint.sh"]
