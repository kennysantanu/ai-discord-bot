(function () {
  "use strict";

  var toggle = document.querySelector(".menu-toggle");
  var sidebar = document.getElementById("sidebar");
  var backdrop = document.getElementById("nav-backdrop");

  if (!toggle || !sidebar || !backdrop) {
    return;
  }

  document.documentElement.classList.remove("no-js");
  document.documentElement.classList.add("js");

  var closeBtn = sidebar.querySelector(".sidebar-close");
  var mainEl = document.getElementById("main") || document.querySelector("main");
  var mobileHeader = document.querySelector(".mobile-header");

  var FOCUSABLE_SELECTOR =
    'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), ' +
    'select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

  var desktopQuery = window.matchMedia("(min-width: 900px)");

  function isOpen() {
    return document.body.classList.contains("nav-open");
  }

  function setBackgroundInert(isInert) {
    if (mainEl) {
      mainEl.inert = isInert;
      if (isInert) {
        mainEl.setAttribute("inert", "");
      } else {
        mainEl.removeAttribute("inert");
      }
    }
    if (mobileHeader) {
      mobileHeader.inert = isInert;
      if (isInert) {
        mobileHeader.setAttribute("inert", "");
      } else {
        mobileHeader.removeAttribute("inert");
      }
    }
  }

  function getFocusableElements() {
    var nodes = sidebar.querySelectorAll(FOCUSABLE_SELECTOR);
    var visible = [];
    for (var i = 0; i < nodes.length; i += 1) {
      var el = nodes[i];
      if (el.getClientRects().length > 0) {
        visible.push(el);
      }
    }
    return visible;
  }

  function openNav() {
    if (desktopQuery.matches) {
      return;
    }
    document.body.classList.add("nav-open");
    toggle.setAttribute("aria-expanded", "true");
    toggle.setAttribute("aria-label", "Close navigation");
    setBackgroundInert(true);

    // Ensure visibility style has applied before moving focus.
    void sidebar.offsetWidth;

    var firstLink =
      sidebar.querySelector(".sidebar-nav a[href]") ||
      sidebar.querySelector("a[href]") ||
      getFocusableElements()[0];
    if (firstLink) {
      firstLink.focus();
    }
  }

  function closeNav(restoreFocus) {
    if (!isOpen()) {
      return;
    }
    document.body.classList.remove("nav-open");
    setBackgroundInert(false);
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-label", "Open navigation");

    if (restoreFocus) {
      toggle.focus();
    }
  }

  toggle.addEventListener("click", function () {
    if (isOpen()) {
      closeNav(true);
    } else {
      openNav();
    }
  });

  if (closeBtn) {
    closeBtn.addEventListener("click", function () {
      closeNav(true);
    });
  }

  backdrop.addEventListener("click", function () {
    closeNav(true);
  });

  sidebar.addEventListener("click", function (event) {
    if (!isOpen()) {
      return;
    }
    var target = event.target;
    if (target && typeof target.closest === "function" && target.closest("a[href]")) {
      closeNav(false);
    }
  });

  document.addEventListener("keydown", function (event) {
    if (!isOpen()) {
      return;
    }

    if (event.key === "Escape") {
      event.preventDefault();
      closeNav(true);
      return;
    }

    if (event.key === "Tab") {
      var focusables = getFocusableElements();
      if (focusables.length === 0) {
        return;
      }
      var first = focusables[0];
      var last = focusables[focusables.length - 1];
      var active = document.activeElement;

      if (event.shiftKey) {
        if (active === first || !sidebar.contains(active)) {
          event.preventDefault();
          last.focus();
        }
      } else if (active === last || !sidebar.contains(active)) {
        event.preventDefault();
        first.focus();
      }
    }
  });

  if (typeof desktopQuery.addEventListener === "function") {
    desktopQuery.addEventListener("change", function (event) {
      if (event.matches) {
        closeNav(false);
      }
    });
  }

  // Commit the initial off-canvas state before enabling transitions so first paint never flashes.
  void sidebar.offsetWidth;
  if (typeof window.requestAnimationFrame === "function") {
    window.requestAnimationFrame(function () {
      document.documentElement.classList.add("nav-ready");
    });
  } else {
    document.documentElement.classList.add("nav-ready");
  }
})();

(function () {
  "use strict";

  var root = document.getElementById("dashboard-live");
  if (!root || typeof window.fetch !== "function") {
    return;
  }

  var POLL_INTERVAL_MS = 10000;
  var BACKOFF_MS = [10000, 20000, 40000, 60000];
  var HEARTBEAT_STALE_SECONDS = 90;

  var statusUrl = root.getAttribute("data-status-url") || "/api/status";

  var heartbeatAgeEl = document.getElementById("status-heartbeat-age");
  var heartbeatBadgeEl = document.getElementById("status-heartbeat-badge");
  var lastBeatEl = document.getElementById("status-last-beat");
  var gatewayBadgeEl = document.getElementById("status-gateway-badge");
  var guildEl = document.getElementById("status-guild");
  var commandCountEl = document.getElementById("status-command-count");
  var lastReconcileEl = document.getElementById("status-last-reconcile");
  var versionEl = document.getElementById("status-version");
  var uptimeEl = document.getElementById("status-uptime");
  var appliedEl = document.getElementById("status-features-applied");
  var pendingEl = document.getElementById("status-features-pending");
  var disabledEl = document.getElementById("status-features-disabled");
  var failedEl = document.getElementById("status-features-failed");
  var updatedEl = document.getElementById("status-updated");
  var announceEl = document.getElementById("status-announce");
  var refreshBtn = document.getElementById("status-refresh");

  var stopped = false;
  var pollTimerId = null;
  var tickTimerId = null;
  var activeController = null;
  var inFlight = false;
  var requestSeq = 0;
  var failureCount = 0;
  var lastUpdateFailed = false;
  var lastUpdatedAt = Date.now();
  var lastSampleTime = null;
  var baseHeartbeatAge = null;
  var baseHeartbeatStale = false;
  var baseUptime = null;
  var SKIP = {};

  function formatElapsed(seconds) {
    var total = Math.floor(Math.max(0, Number(seconds) || 0));
    var days = Math.floor(total / 86400);
    var rem = total % 86400;
    var hours = Math.floor(rem / 3600);
    rem = rem % 3600;
    var minutes = Math.floor(rem / 60);
    var secs = rem % 60;
    var parts = [];
    if (days) {
      parts.push(days + "d");
    }
    if (hours || days) {
      parts.push(hours + "h");
    }
    if (minutes || hours || days) {
      parts.push(minutes + "m");
    }
    parts.push(secs + "s");
    return parts.join(" ");
  }

  function setText(el, text) {
    if (el && el.textContent !== text) {
      el.textContent = text;
    }
  }

  function announceStatus(message) {
    setText(announceEl, message);
  }

  function renderSessionExpired() {
    if (updatedEl) {
      updatedEl.classList.add("status-updated-error");
      while (updatedEl.firstChild) {
        updatedEl.removeChild(updatedEl.firstChild);
      }
      updatedEl.appendChild(document.createTextNode("Session expired. "));
      var link = document.createElement("a");
      link.href = "/login";
      link.textContent = "Sign in";
      updatedEl.appendChild(link);
    }
    announceStatus("Session expired. Sign in.");
  }

  function setHeartbeatBadge(isStale) {
    if (!heartbeatBadgeEl) {
      return;
    }
    if (isStale) {
      heartbeatBadgeEl.classList.remove("badge-ok");
      heartbeatBadgeEl.classList.add("badge-stale");
      setText(heartbeatBadgeEl, "stale");
    } else {
      heartbeatBadgeEl.classList.remove("badge-stale");
      heartbeatBadgeEl.classList.add("badge-ok");
      setText(heartbeatBadgeEl, "healthy");
    }
  }

  function setGatewayBadge(isConnected) {
    if (!gatewayBadgeEl) {
      return;
    }
    if (isConnected) {
      gatewayBadgeEl.classList.remove("badge-disabled");
      gatewayBadgeEl.classList.add("badge-ok");
      setText(gatewayBadgeEl, "connected");
    } else {
      gatewayBadgeEl.classList.remove("badge-ok");
      gatewayBadgeEl.classList.add("badge-disabled");
      setText(gatewayBadgeEl, "disconnected");
    }
  }

  function renderUpdatedLine() {
    if (!updatedEl) {
      return;
    }
    var ageSec = Math.max(0, (Date.now() - lastUpdatedAt) / 1000);
    if (lastUpdateFailed) {
      updatedEl.classList.add("status-updated-error");
      setText(
        updatedEl,
        "Last update failed, retrying (" + formatElapsed(ageSec) + " ago)"
      );
    } else {
      updatedEl.classList.remove("status-updated-error");
      setText(updatedEl, "Updated " + formatElapsed(ageSec) + " ago");
    }
  }

  function renderElapsedMetrics() {
    if (lastSampleTime === null || lastUpdateFailed) {
      return;
    }
    var elapsedSec = Math.max(0, (Date.now() - lastSampleTime) / 1000);
    if (baseHeartbeatAge !== null) {
      var currentHeartbeat = baseHeartbeatAge + elapsedSec;
      setText(heartbeatAgeEl, formatElapsed(currentHeartbeat) + " ago");
      setHeartbeatBadge(
        baseHeartbeatStale || currentHeartbeat > HEARTBEAT_STALE_SECONDS
      );
    } else {
      setText(heartbeatAgeEl, "none");
      setHeartbeatBadge(true);
    }

    if (baseUptime !== null) {
      setText(uptimeEl, "Uptime: " + formatElapsed(baseUptime + elapsedSec));
    } else {
      setText(uptimeEl, "Uptime: unknown");
    }
  }

  function applyStatus(data) {
    var wasFailed = lastUpdateFailed;
    var nowMs = Date.now();
    lastSampleTime = nowMs;
    lastUpdatedAt = nowMs;
    lastUpdateFailed = false;
    failureCount = 0;

    baseHeartbeatAge =
      typeof data.heartbeat_age_seconds === "number"
        ? data.heartbeat_age_seconds
        : null;
    baseHeartbeatStale = Boolean(data.heartbeat_stale);
    baseUptime =
      typeof data.uptime_seconds === "number" ? data.uptime_seconds : null;

    renderElapsedMetrics();
    setText(
      lastBeatEl,
      data.last_beat_at ? String(data.last_beat_at) : "no heartbeat recorded"
    );
    setGatewayBadge(Boolean(data.gateway_connected));
    setText(guildEl, "Guild: " + (data.guild_id ? String(data.guild_id) : "not set"));
    setText(
      commandCountEl,
      String(typeof data.command_count === "number" ? data.command_count : 0)
    );
    setText(
      lastReconcileEl,
      "Last reconcile: " +
        (data.last_reconcile_at ? String(data.last_reconcile_at) : "not yet")
    );
    setText(versionEl, data.version ? String(data.version) : "unknown");

    var counts =
      data.feature_counts && typeof data.feature_counts === "object"
        ? data.feature_counts
        : {};
    setText(
      appliedEl,
      String(typeof counts.applied === "number" ? counts.applied : 0)
    );
    setText(
      pendingEl,
      String(typeof counts.pending === "number" ? counts.pending : 0)
    );
    setText(
      disabledEl,
      String(typeof counts.disabled === "number" ? counts.disabled : 0)
    );
    setText(
      failedEl,
      String(typeof counts.failed === "number" ? counts.failed : 0)
    );

    renderUpdatedLine();
    if (wasFailed) {
      announceStatus("Status updates resumed");
    }
  }

  function clearPollTimer() {
    if (pollTimerId !== null) {
      window.clearTimeout(pollTimerId);
      pollTimerId = null;
    }
  }

  function stopTick() {
    if (tickTimerId !== null) {
      window.clearInterval(tickTimerId);
      tickTimerId = null;
    }
  }

  function startTick() {
    if (tickTimerId !== null || stopped) {
      return;
    }
    tickTimerId = window.setInterval(function () {
      if (stopped || document.hidden) {
        return;
      }
      renderElapsedMetrics();
      renderUpdatedLine();
    }, 1000);
  }

  function stopAll() {
    stopped = true;
    clearPollTimer();
    stopTick();
    requestSeq += 1;
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    inFlight = false;
  }

  function schedulePoll(delayMs) {
    clearPollTimer();
    if (stopped || document.hidden) {
      return;
    }
    pollTimerId = window.setTimeout(function () {
      pollTimerId = null;
      fetchStatus(false);
    }, delayMs);
  }

  function fetchStatus(isManual) {
    if (stopped) {
      return;
    }
    if (!isManual && document.hidden) {
      return;
    }
    if (inFlight) {
      if (!isManual) {
        return;
      }
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
      inFlight = false;
    }

    clearPollTimer();
    var seq = ++requestSeq;
    var controller =
      typeof AbortController === "function" ? new AbortController() : null;
    activeController = controller;
    inFlight = true;

    var headers = { Accept: "application/json" };
    if (!isManual) {
      headers["X-Panel-Poll"] = "1";
    }
    var options = {
      credentials: "same-origin",
      cache: "no-store",
      headers: headers
    };
    if (controller) {
      options.signal = controller.signal;
    }

    window
      .fetch(statusUrl, options)
      .then(function (response) {
        if (seq !== requestSeq || stopped) {
          return SKIP;
        }
        if (response.status === 401) {
          stopAll();
          renderSessionExpired();
          return SKIP;
        }
        if (!response.ok) {
          throw new Error("Status request failed: " + response.status);
        }
        return response.json();
      })
      .then(function (data) {
        if (seq !== requestSeq || stopped || data === SKIP) {
          return;
        }
        if (!data || typeof data !== "object") {
          throw new Error("Invalid status payload");
        }
        activeController = null;
        inFlight = false;
        applyStatus(data);
        schedulePoll(POLL_INTERVAL_MS);
      })
      .catch(function (err) {
        if (seq !== requestSeq || stopped) {
          return;
        }
        if (err && err.name === "AbortError") {
          return;
        }
        activeController = null;
        inFlight = false;
        var wasFailed = lastUpdateFailed;
        lastUpdateFailed = true;
        var delay = BACKOFF_MS[Math.min(failureCount, BACKOFF_MS.length - 1)];
        failureCount += 1;
        renderUpdatedLine();
        if (!wasFailed) {
          announceStatus("Status updates paused, retrying");
        }
        schedulePoll(delay);
      });
  }

  if (refreshBtn) {
    refreshBtn.addEventListener("click", function (event) {
      if (
        stopped ||
        event.defaultPrevented ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey ||
        event.button !== 0
      ) {
        return;
      }
      event.preventDefault();
      fetchStatus(true);
    });
  }

  document.addEventListener("visibilitychange", function () {
    if (stopped) {
      return;
    }
    if (document.hidden) {
      clearPollTimer();
      stopTick();
      requestSeq += 1;
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
      inFlight = false;
    } else {
      startTick();
      fetchStatus(false);
    }
  });

  if (!document.hidden) {
    startTick();
    fetchStatus(false);
  }
})();
