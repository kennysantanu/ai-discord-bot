(function () {
  "use strict";

  // A server toast may paint in flow for one frame before this moves it into the fixed host.
  document.documentElement.classList.add("app-ready");

  var toggle = document.querySelector(".menu-toggle");
  var sidebar = document.getElementById("sidebar");
  var backdrop = document.getElementById("nav-backdrop");

  if (!toggle || !sidebar || !backdrop) {
    return;
  }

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

  var MAX_TOASTS = 3;
  var MAX_WAITING_TOASTS = 3;
  var AUTO_DISMISS_MS = 4000;
  var EXIT_MS = 200;
  var LIVE_RESET_MS = 100;
  var LIVE_MESSAGE_MS = 1000;
  var SEVERITY_CLASS = {
    success: "alert-success",
    info: "alert-info",
    warning: "alert-warn",
    error: "alert-error"
  };

  var host = document.getElementById("toast-host");
  var stack = document.getElementById("toast-stack");
  var live = document.getElementById("toast-live");
  var waiting = [];
  var announcements = [];
  var announcing = false;

  function announceNext() {
    announcing = announcements.length > 0;
    if (!announcing) {
      return;
    }
    live.textContent = "";
    window.setTimeout(function () {
      live.textContent = announcements.shift();
      window.setTimeout(announceNext, LIVE_MESSAGE_MS);
    }, LIVE_RESET_MS);
  }

  function enqueueAnnouncement(text) {
    if (live) {
      announcements.push(text);
      if (!announcing) {
        announceNext();
      }
    }
  }

  function updateToastScrollPadding() {
    var style = document.documentElement.style;
    if (stack.querySelector(".toast-warning, .toast-error")) {
      style.setProperty("--toast-bottom", host.getBoundingClientRect().bottom + "px");
    } else {
      style.removeProperty("--toast-bottom");
    }
  }

  function removeToast(toast) {
    if (!toast.parentNode || toast.classList.contains("toast-leaving")) {
      return;
    }
    toast.classList.add("toast-leaving");
    var duration = window.getComputedStyle(toast).animationName === "none" ? 0 : EXIT_MS;
    var removal = window.setTimeout(finish, duration);
    toast.addEventListener("animationend", finish);

    function finish() {
      window.clearTimeout(removal);
      toast.removeEventListener("animationend", finish);
      toast.remove();
      if (waiting.length) {
        var next = waiting.shift();
        showToast(next.level, next.text);
      } else {
        updateToastScrollPadding();
      }
    }
  }

  function showToast(level, text, animate) {
    var toast = document.createElement("div");
    toast.className = "alert toast " + SEVERITY_CLASS[level] + " toast-" + level;
    if (animate !== false) {
      toast.classList.add("toast-entering");
    }
    var body = document.createElement("span");
    body.className = "toast-text";
    body.textContent = text;
    toast.appendChild(body);

    if (level === "warning" || level === "error") {
      var close = document.createElement("button");
      close.type = "button";
      close.className = "toast-dismiss";
      close.setAttribute("aria-label", "Dismiss notification");
      close.textContent = "×";
      close.addEventListener("click", function () {
        removeToast(toast);
      });
      toast.appendChild(close);
    } else {
      window.setTimeout(function () {
        removeToast(toast);
      }, AUTO_DISMISS_MS);
    }

    stack.appendChild(toast);
    updateToastScrollPadding();
    if (level !== "error") {
      enqueueAnnouncement(text);
    }
  }

  window.panelToast = function (severity, text, options) {
    if (!host || !stack) {
      return;
    }
    var level = Object.prototype.hasOwnProperty.call(SEVERITY_CLASS, severity)
      ? severity
      : "info";
    var message = String(text);
    if (level === "error" && options && options.announce) {
      enqueueAnnouncement(message);
    }
    if (stack.children.length === MAX_TOASTS) {
      var oldestTimed = stack.querySelector(".toast-success:not(.toast-leaving), .toast-info:not(.toast-leaving)");
      if (!oldestTimed || waiting.length) {
        if (waiting.length === MAX_WAITING_TOASTS) {
          var oldestTimedIndex = waiting.findIndex(function (notice) {
            return notice.level === "success" || notice.level === "info";
          });
          if (oldestTimedIndex >= 0 || level === "warning" || level === "error") {
            waiting.splice(Math.max(0, oldestTimedIndex), 1);
          } else if (!oldestTimed) {
            return;
          }
        }
        if (waiting.length < MAX_WAITING_TOASTS) {
          waiting.push({ level: level, text: message });
          return;
        }
      }
      oldestTimed.remove();
    }
    showToast(level, message);
  };

  // Replace the server-rendered notice, then drop its key from the address bar.
  if (host && stack) {
    if (typeof window.ResizeObserver === "function") {
      new window.ResizeObserver(updateToastScrollPadding).observe(host);
    }
    window.addEventListener("resize", updateToastScrollPadding);
    var fallback = stack.querySelector("[data-toast]");
    if (fallback) {
      var severity = fallback.getAttribute("data-severity");
      var text = fallback.getAttribute("data-text");
      fallback.parentNode.removeChild(fallback);
      showToast(severity, text || "", false);
    }
  }
  if (
    window.history &&
    typeof window.history.replaceState === "function" &&
    typeof window.URL === "function"
  ) {
    try {
      var cleanUrl = new window.URL(window.location.href);
      if (cleanUrl.searchParams.has("notice")) {
        cleanUrl.searchParams.delete("notice");
        window.history.replaceState(
          window.history.state,
          "",
          cleanUrl.pathname + cleanUrl.search + cleanUrl.hash
        );
      }
    } catch (_err) {
      // Ignore URL errors.
    }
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
          if (isManual) {
            window.panelToast("error", "Session expired. Sign in again");
          }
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
        if (isManual) {
          window.panelToast("success", "Dashboard refreshed");
        }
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
        if (isManual) {
          window.panelToast("error", "Dashboard refresh failed", { announce: true });
        } else if (!wasFailed) {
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

(function () {
  "use strict";

  var list = document.querySelector("[data-features-list]");
  var announceEl = document.getElementById("features-announce");
  if (
    !list ||
    !announceEl ||
    typeof window.fetch !== "function" ||
    typeof window.AbortController !== "function" ||
    typeof window.URLSearchParams !== "function"
  ) {
    return;
  }

  var cards = list.querySelectorAll("[data-feature-card]");
  if (!cards.length) {
    return;
  }
  for (var c = 0; c < cards.length; c += 1) {
    if (
      !cards[c].querySelector("[data-feature-form]") ||
      !cards[c].querySelector("[data-feature-switch]") ||
      !cards[c].querySelector('input[name="csrf_token"]')
    ) {
      return;
    }
  }
  var ALLOWED_STATUSES = {
    applied: true,
    pending: true,
    disabled: true,
    failed: true
  };
  var BADGE_CLASSES = [
    "badge-applied",
    "badge-pending",
    "badge-disabled",
    "badge-failed",
    "badge-ok",
    "badge-warn",
    "badge-stale"
  ];

  function announce(message) {
    announceEl.textContent = "";
    announceEl.textContent = message;
  }

  function setStatusBadge(el, status) {
    if (!el) {
      return;
    }
    for (var i = 0; i < BADGE_CLASSES.length; i += 1) {
      el.classList.remove(BADGE_CLASSES[i]);
    }
    var safeStatus = ALLOWED_STATUSES[status] ? status : "disabled";
    el.classList.add("badge-" + safeStatus);
    el.textContent = status || "unknown";
  }

  function syncSwitch(card, desired) {
    var switchEl = card.querySelector("[data-feature-switch]");
    var switchTextEl = card.querySelector("[data-feature-switch-text]");
    var fallbackBtn = card.querySelector("[data-feature-fallback-btn]");
    var desiredInput = card.querySelector('input[name="desired"]');
    if (switchEl) {
      switchEl.checked = desired;
    }
    if (switchTextEl) {
      switchTextEl.textContent = desired ? "Enabled" : "Disabled";
    }
    if (fallbackBtn) {
      fallbackBtn.textContent = desired ? "Disable" : "Enable";
    }
    if (desiredInput) {
      desiredInput.value = desired ? "0" : "1";
    }
  }

  function applyFeatureState(card, data) {
    var statusEl = card.querySelector("[data-feature-status]");
    var desiredEl = card.querySelector("[data-feature-desired]");
    var appliedEl = card.querySelector("[data-feature-applied]");
    var reasonWrap = card.querySelector("[data-feature-reason]");
    var reasonText = card.querySelector("[data-feature-reason-text]");

    var desired = Boolean(data.desired);
    syncSwitch(card, desired);
    setStatusBadge(statusEl, typeof data.status === "string" ? data.status : "unknown");
    if (desiredEl) {
      desiredEl.textContent =
        (desired ? "enabled" : "disabled") + " (rev " + Number(data.revision || 0) + ")";
    }
    if (appliedEl) {
      appliedEl.textContent = "rev " + Number(data.applied_revision || 0);
    }
    if (reasonWrap && reasonText) {
      reasonText.textContent = data.reason ? String(data.reason) : "";
      reasonWrap.hidden = !data.reason;
    }
  }

  function userError(message) {
    var err = new Error(message);
    err.userMessage = message;
    return err;
  }

  function setSavingState(card, isSaving) {
    var switchEl = card.querySelector("[data-feature-switch]");
    var savingEl = card.querySelector("[data-feature-saving]");
    if (switchEl) {
      if (isSaving) {
        switchEl.setAttribute("aria-disabled", "true");
      } else {
        switchEl.removeAttribute("aria-disabled");
      }
    }
    if (savingEl) {
      savingEl.hidden = !isSaving;
    }
    if (isSaving) {
      card.setAttribute("aria-busy", "true");
      card.classList.add("is-saving");
    } else {
      card.removeAttribute("aria-busy");
      card.removeAttribute("data-saving-desired");
      card.classList.remove("is-saving");
    }
  }

  function showCardError(card, message) {
    var errorEl = card.querySelector("[data-feature-error]");
    if (!errorEl) {
      return;
    }
    errorEl.textContent = message;
  }

  list.addEventListener("click", function (event) {
    var target = event.target;
    if (!target || !target.matches || !target.matches("[data-feature-switch]")) {
      return;
    }
    var card = target.closest("[data-feature-card]");
    if (
      target.getAttribute("aria-disabled") === "true" ||
      (card && card.getAttribute("aria-busy") === "true")
    ) {
      event.preventDefault();
    }
  });

  list.addEventListener("change", function (event) {
    var target = event.target;
    if (!target || !target.matches || !target.matches("[data-feature-switch]")) {
      return;
    }
    var card = target.closest("[data-feature-card]");
    var form = target.closest("[data-feature-form]");
    if (!card || !form) {
      return;
    }
    if (
      card.getAttribute("aria-busy") === "true" ||
      target.getAttribute("aria-disabled") === "true"
    ) {
      if (card.hasAttribute("data-saving-desired")) {
        target.checked = card.getAttribute("data-saving-desired") === "1";
      }
      return;
    }

    var newDesired = Boolean(target.checked);
    var prevDesired = !newDesired;
    var featureName =
      card.getAttribute("data-feature-name") ||
      card.getAttribute("data-feature-key") ||
      "Feature";

    var csrfInput = form.querySelector('input[name="csrf_token"]');
    var params = new window.URLSearchParams();
    params.set("csrf_token", csrfInput ? csrfInput.value : "");
    params.set("desired", newDesired ? "1" : "0");

    card.setAttribute("data-saving-desired", newDesired ? "1" : "0");
    showCardError(card, "");
    setSavingState(card, true);
    announce("Saving " + featureName + "\u2026");

    window
      .fetch(form.getAttribute("action") || window.location.pathname, {
        method: "POST",
        credentials: "same-origin",
        cache: "no-store",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
          "X-Panel-Toggle": "1",
          Accept: "application/json"
        },
        body: params.toString()
      })
      .then(function (response) {
        var contentType = response.headers.get("content-type") || "";
        if (response.status === 401 || (response.redirected && response.url.indexOf("/login") !== -1)) {
          throw userError("Session expired. Sign in and try again.");
        }
        if (contentType.indexOf("application/json") === -1) {
          throw userError("Could not save change. Please try again.");
        }
        return response.json().then(function (data) {
          return { ok: response.ok, status: response.status, data: data };
        });
      })
      .then(function (result) {
        var data = result.data;
        if (!data || typeof data !== "object") {
          throw userError("Invalid server response. Please try again.");
        }

        if (result.ok) {
          applyFeatureState(card, data);
          showCardError(card, "");
          setSavingState(card, false);
          if (data.status === "failed") {
            window.panelToast(
              "warning",
              "Could not apply the change to " + featureName + (data.reason ? ": " + data.reason : ".")
            );
            return;
          }
          window.panelToast(
            data.status === "pending" ? "info" : "success",
            data.status === "pending"
              ? featureName + " change pending"
              : featureName + " " + (data.desired ? "enabled" : "disabled")
          );
          return;
        }

        if (typeof data.desired === "boolean" && typeof data.status === "string" && data.status !== "unknown") {
          applyFeatureState(card, data);
        } else {
          syncSwitch(card, prevDesired);
        }
        var reasonMsg = data.error ? String(data.error) : "Toggle rejected.";
        setSavingState(card, false);
        showCardError(card, reasonMsg);
        window.panelToast("error", featureName + " not changed: " + reasonMsg);
      })
      .catch(function (err) {
        syncSwitch(card, prevDesired);
        var msg =
          err && err.userMessage
            ? err.userMessage
            : "Network error while saving. Please try again.";
        setSavingState(card, false);
        showCardError(card, msg);
        window.panelToast("error", featureName + ": " + msg);
      });
  });

  list.classList.add("features-enhanced");
})();

(function () {
  "use strict";

  var themeForm = document.querySelector("[data-card-theme-form]");
  if (!themeForm) {
    return;
  }
  var themeSelect = themeForm.querySelector("[data-card-theme-select]");
  if (!themeSelect) {
    return;
  }
  themeSelect.addEventListener("change", function () {
    if (typeof themeForm.requestSubmit === "function") {
      themeForm.requestSubmit();
    } else {
      themeForm.submit();
    }
  });
})();

(function () {
  "use strict";

  function byId(id) {
    return document.getElementById(id);
  }

  var form = byId("persona-form");
  var restoreDialog = byId("restore-dialog");
  if (!form && !restoreDialog) {
    return;
  }

  var encoder = typeof window.TextEncoder === "function" ? new window.TextEncoder() : null;

  function utf8ByteLength(text) {
    return encoder ? encoder.encode(text).length : window.unescape(window.encodeURIComponent(text)).length;
  }

  var isDirty = false;
  var isSubmitting = false;
  var isRestoreSubmitting = false;
  var dialogConfirmBtn = byId("restore-dialog-confirm");
  var updateCountersAndValidity = null;
  var updateDirtyState = null;

  if (form) {
    var nameEl = byId("name");
    var promptEl = byId("system_prompt");
    var examplesEl = byId("examples");
    var saveBtn = byId("persona-save");
    var dirtyIndicator = byId("persona-dirty-indicator");
    var nameCounter = byId("name-counter");
    var promptCounter = byId("system_prompt-counter");
    var examplesCounter = byId("examples-counter");

    var initialName = nameEl ? nameEl.value : "";
    var initialPrompt = promptEl ? promptEl.value : "";
    var initialExamples = examplesEl ? examplesEl.value : "";
    var hasServerErrors = form.getAttribute("data-has-errors") === "1";

    var touched = { name: false, system_prompt: false, examples: false };

    var maxNameBytes = nameEl ? parseInt(nameEl.getAttribute("data-max-bytes"), 10) || 64 : 64;
    var maxPromptBytes = promptEl ? parseInt(promptEl.getAttribute("data-max-bytes"), 10) || 20000 : 20000;
    var maxExampleLines = examplesEl ? parseInt(examplesEl.getAttribute("data-max-lines"), 10) || 50 : 50;
    var maxExampleLineBytes = examplesEl ? parseInt(examplesEl.getAttribute("data-max-line-bytes"), 10) || 500 : 500;

    function setDescribedByToken(el, token, include) {
      if (!el || !token) {
        return;
      }
      var filtered = (el.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter(function (part) {
          return part && part !== token;
        });
      if (include) {
        filtered.unshift(token);
      }
      if (filtered.length) {
        el.setAttribute("aria-describedby", filtered.join(" "));
      } else {
        el.removeAttribute("aria-describedby");
      }
    }

    function setFieldErrorVisible(el, errorId, visible) {
      var errEl = byId(errorId);
      if (errEl) {
        errEl.hidden = !visible;
      }
      setDescribedByToken(el, errorId, Boolean(errEl && visible));
    }

    function applyFieldState(el, counterEl, errorId, isOverLimit, hasUntouchedServerErr) {
      if (!el) {
        return;
      }
      var errEl = errorId ? byId(errorId) : null;
      setDescribedByToken(el, errorId, Boolean(errEl && !errEl.hidden));
      var wrap = el.closest(".field");
      var invalid = isOverLimit || hasUntouchedServerErr;
      if (wrap) {
        wrap.classList.toggle("field-invalid", invalid);
      }
      if (counterEl) {
        counterEl.classList.toggle("byte-counter-error", isOverLimit);
      }
      if (invalid) {
        el.setAttribute("aria-invalid", "true");
      } else {
        el.removeAttribute("aria-invalid");
      }
    }

    updateCountersAndValidity = function () {
      var nameOver = false;
      var promptOver = false;
      var examplesOver = false;

      if (nameEl && nameCounter) {
        var nameBytes = utf8ByteLength(nameEl.value.replace(/\r\n?/g, "\n").trim());
        nameOver = nameBytes > maxNameBytes;
        nameCounter.textContent = nameBytes + " / " + maxNameBytes + " bytes";
        nameCounter.hidden = false;
        applyFieldState(nameEl, nameCounter, "name-error", nameOver, !touched.name && Boolean(byId("name-error")));
      }

      if (promptEl && promptCounter) {
        var promptBytes = utf8ByteLength(promptEl.value.replace(/\r\n?/g, "\n"));
        promptOver = promptBytes > maxPromptBytes;
        promptCounter.textContent = promptBytes + " / " + maxPromptBytes + " bytes";
        promptCounter.hidden = false;
        applyFieldState(
          promptEl,
          promptCounter,
          "system_prompt-error",
          promptOver,
          !touched.system_prompt && Boolean(byId("system_prompt-error"))
        );
      }

      if (examplesEl && examplesCounter) {
        var normalized = examplesEl.value.replace(/\r\n?/g, "\n");
        var lines = normalized ? normalized.split("\n").filter(Boolean) : [];
        var lineCount = lines.length;
        var longestLineBytes = 0;
        var firstOverLine = -1;
        var firstOverBytes = 0;
        for (var j = 0; j < lineCount; j += 1) {
          var lineBytes = utf8ByteLength(lines[j]);
          if (lineBytes > longestLineBytes) {
            longestLineBytes = lineBytes;
          }
          if (firstOverLine === -1 && lineBytes > maxExampleLineBytes) {
            firstOverLine = j + 1;
            firstOverBytes = lineBytes;
          }
        }
        examplesOver = lineCount > maxExampleLines || firstOverLine !== -1;
        examplesCounter.textContent =
          lineCount +
          " / " +
          maxExampleLines +
          " lines (" +
          (firstOverLine !== -1
            ? "line " + firstOverLine + ": " + firstOverBytes
            : "max line: " + longestLineBytes) +
          " / " +
          maxExampleLineBytes +
          " bytes)";
        examplesCounter.hidden = false;
        applyFieldState(
          examplesEl,
          examplesCounter,
          "examples-error",
          examplesOver,
          !touched.examples && Boolean(byId("examples-error"))
        );
      }

      var anyOver = nameOver || promptOver || examplesOver;
      if (saveBtn) {
        saveBtn.disabled = anyOver;
      }
      return !anyOver;
    };

    updateDirtyState = function () {
      var changed =
        (nameEl && nameEl.value !== initialName) ||
        (promptEl && promptEl.value !== initialPrompt) ||
        (examplesEl && examplesEl.value !== initialExamples);
      isDirty = Boolean(changed || hasServerErrors);
      form.setAttribute("data-dirty", isDirty ? "true" : "false");
      if (dirtyIndicator) {
        dirtyIndicator.hidden = !isDirty;
      }
    };

    function onFieldInput(fieldKey, fieldEl, errorId) {
      return function () {
        touched[fieldKey] = true;
        setFieldErrorVisible(fieldEl, errorId, false);
        updateCountersAndValidity();
        updateDirtyState();
      };
    }

    if (nameEl) {
      nameEl.addEventListener("input", onFieldInput("name", nameEl, "name-error"));
    }
    if (promptEl) {
      promptEl.addEventListener(
        "input",
        onFieldInput("system_prompt", promptEl, "system_prompt-error")
      );
    }
    if (examplesEl) {
      examplesEl.addEventListener("input", onFieldInput("examples", examplesEl, "examples-error"));
    }

    form.addEventListener("submit", function (event) {
      if (!updateCountersAndValidity()) {
        event.preventDefault();
        return;
      }
      isSubmitting = true;
      isDirty = false;
    });

    window.addEventListener("beforeunload", function (event) {
      if (!isDirty || isSubmitting) {
        return;
      }
      event.preventDefault();
      event.returnValue = "";
    });

    document.addEventListener(
      "click",
      function (event) {
        if (!isDirty || isSubmitting) {
          return;
        }
        if (
          event.defaultPrevented ||
          event.metaKey ||
          event.ctrlKey ||
          event.shiftKey ||
          event.altKey ||
          event.button !== 0
        ) {
          return;
        }
        var target = event.target;
        if (!target || typeof target.closest !== "function") {
          return;
        }
        var link = target.closest(".sidebar a[href], .pagination a[href]");
        if (!link) {
          return;
        }
        var href = link.getAttribute("href") || "";
        if (!href || href.charAt(0) === "#") {
          return;
        }
        if (
          !window.confirm(
            "You have unsaved persona changes. Leave this page and discard them?"
          )
        ) {
          event.preventDefault();
          event.stopPropagation();
          return;
        }
        isSubmitting = true;
        isDirty = false;
      },
      true
    );

    updateCountersAndValidity();
    updateDirtyState();
  }

  document.addEventListener("submit", function (event) {
    var target = event.target;
    if (target && target.matches && target.matches("[data-restore-form]")) {
      isSubmitting = true;
      isDirty = false;
    }
  });

  if (restoreDialog && typeof restoreDialog.showModal === "function") {
    var dialogAtEl = byId("restore-dialog-at");
    var dialogNameEl = byId("restore-dialog-name");
    var dialogForm = byId("restore-dialog-form");
    var dialogCancelBtn = byId("restore-dialog-cancel");
    var lastTrigger = null;

    document.addEventListener("click", function (event) {
      var target = event.target;
      if (!target || typeof target.closest !== "function") {
        return;
      }
      var trigger = target.closest("[data-restore-trigger]");
      if (!trigger) {
        return;
      }
      var disclosure = trigger.closest("[data-restore-disclosure]");
      var rowForm = disclosure ? disclosure.querySelector("[data-restore-form]") : null;
      if (!rowForm || !dialogForm) {
        return;
      }

      event.preventDefault();

      isRestoreSubmitting = false;
      if (dialogConfirmBtn) {
        dialogConfirmBtn.disabled = false;
      }

      if (dialogAtEl) {
        dialogAtEl.textContent = rowForm.getAttribute("data-restore-at") || "";
      }
      if (dialogNameEl) {
        dialogNameEl.textContent = rowForm.getAttribute("data-restore-name") || "";
      }
      dialogForm.setAttribute("action", rowForm.getAttribute("action") || "");
      var rowCsrf = rowForm.querySelector('input[name="csrf_token"]');
      var dialogCsrf = dialogForm.querySelector('input[name="csrf_token"]');
      if (rowCsrf && dialogCsrf) {
        dialogCsrf.value = rowCsrf.value;
      }

      lastTrigger = trigger;
      restoreDialog.showModal();
      if (dialogCancelBtn) {
        dialogCancelBtn.focus();
      }
    });

    if (dialogCancelBtn) {
      dialogCancelBtn.addEventListener("click", function () {
        restoreDialog.close("cancel");
      });
    }

    restoreDialog.addEventListener("click", function (event) {
      if (event.target === restoreDialog) {
        restoreDialog.close("cancel");
      }
    });

    restoreDialog.addEventListener("close", function () {
      if (lastTrigger && typeof lastTrigger.focus === "function") {
        lastTrigger.focus();
      }
      lastTrigger = null;
    });

    if (dialogForm) {
      dialogForm.addEventListener("submit", function (event) {
        if (isRestoreSubmitting) {
          event.preventDefault();
          return;
        }
        isRestoreSubmitting = true;
        if (dialogConfirmBtn) {
          dialogConfirmBtn.disabled = true;
        }
        isSubmitting = true;
        isDirty = false;
      });
    }
  }

  window.addEventListener("pageshow", function (event) {
    if (!event.persisted) {
      return;
    }
    isSubmitting = false;
    isRestoreSubmitting = false;
    if (dialogConfirmBtn) {
      dialogConfirmBtn.disabled = false;
    }
    if (updateCountersAndValidity) {
      updateCountersAndValidity();
    }
    if (updateDirtyState) {
      updateDirtyState();
    }
  });
})();

/* Reaction roles board form: dynamic binding rows, unlocked channels, escaped preview */
(function () {
  "use strict";

  var root = document.querySelector("[data-rr-form-root]");
  if (!root) {
    return;
  }

  var maxBindings = parseInt(root.getAttribute("data-max-bindings"), 10) || 20;
  var rowsContainer = root.querySelector("[data-rr-rows]");
  var template = root.querySelector("template[data-rr-row-template]");
  var addBtn = root.querySelector("[data-rr-add-row]");
  var titleEl = root.querySelector("[data-rr-title]");
  var descEl = root.querySelector("[data-rr-description]");
  var previewTitle = root.querySelector("[data-rr-preview-title]");
  var previewDesc = root.querySelector("[data-rr-preview-desc]");
  var previewList = root.querySelector("[data-rr-preview-bindings]");
  var errorSummary = root.querySelector("[data-rr-error-summary]");

  if (errorSummary && typeof errorSummary.focus === "function") {
    errorSummary.focus();
  }

  function updateRowUnlocks(row) {
    var sel = row.querySelector("[data-rr-role-select]");
    var info = row.querySelector("[data-rr-role-unlocks]");
    if (!sel || !info) {
      return;
    }
    var opt = sel.options[sel.selectedIndex];
    if (!opt || !opt.value) {
      info.textContent = "";
      return;
    }
    var unlocked = opt.getAttribute("data-unlocked") || "None";
    if (unlocked === "None") {
      info.textContent = "Unlocks no additional channels beyond @everyone.";
    } else {
      info.textContent = "Unlocks View Channel in: " + unlocked;
    }
  }

  function updatePreview() {
    if (previewTitle && titleEl) {
      previewTitle.textContent = titleEl.value.trim() || "(Untitled board)";
    }
    if (previewDesc && descEl) {
      previewDesc.textContent = descEl.value;
    }
    if (previewList && rowsContainer) {
      previewList.textContent = "";
      var rows = rowsContainer.querySelectorAll("[data-rr-row]");
      for (var i = 0; i < rows.length; i += 1) {
        var emojiEl = rows[i].querySelector("[data-rr-emoji-input]");
        var roleSel = rows[i].querySelector("[data-rr-role-select]");
        var emoji = emojiEl ? emojiEl.value.trim() : "";
        var roleLabel = "";
        if (roleSel && roleSel.selectedIndex >= 0) {
          var opt = roleSel.options[roleSel.selectedIndex];
          roleLabel = opt && opt.value ? opt.textContent.trim() : "";
        }
        if (!emoji && !roleLabel) {
          continue;
        }
        var li = document.createElement("li");
        li.textContent = (emoji || "(emoji)") + " " + (roleLabel ? "@" + roleLabel : "(role)");
        previewList.appendChild(li);
      }
    }
  }

  function updateRowControls() {
    if (!rowsContainer) {
      return;
    }
    var rows = rowsContainer.querySelectorAll("[data-rr-row]");
    for (var i = 0; i < rows.length; i += 1) {
      var upBtn = rows[i].querySelector("[data-rr-move-up]");
      var downBtn = rows[i].querySelector("[data-rr-move-down]");
      var removeBtn = rows[i].querySelector("[data-rr-remove-row]");
      if (upBtn) {
        upBtn.disabled = i === 0;
      }
      if (downBtn) {
        downBtn.disabled = i === rows.length - 1;
      }
      if (removeBtn) {
        removeBtn.disabled = rows.length <= 1;
      }
    }
    if (addBtn) {
      addBtn.disabled = rows.length >= maxBindings;
    }
  }

  if (addBtn && rowsContainer && template) {
    addBtn.addEventListener("click", function () {
      var rows = rowsContainer.querySelectorAll("[data-rr-row]");
      if (rows.length >= maxBindings) {
        return;
      }
      var fragment = template.content.cloneNode(true);
      rowsContainer.appendChild(fragment);
      updateRowControls();
      updatePreview();
      var added = rowsContainer.querySelectorAll("[data-rr-row]");
      var lastInput = added[added.length - 1].querySelector("[data-rr-emoji-input]");
      if (lastInput) {
        lastInput.focus();
      }
    });
  }

  if (rowsContainer) {
    rowsContainer.addEventListener("click", function (event) {
      var target = event.target;
      var row = target && target.closest ? target.closest("[data-rr-row]") : null;
      if (!row) {
        return;
      }
      if (target.matches("[data-rr-remove-row]")) {
        if (rowsContainer.querySelectorAll("[data-rr-row]").length > 1) {
          row.remove();
          updateRowControls();
          updatePreview();
        }
      } else if (target.matches("[data-rr-move-up]") && row.previousElementSibling) {
        rowsContainer.insertBefore(row, row.previousElementSibling);
        updateRowControls();
        updatePreview();
      } else if (target.matches("[data-rr-move-down]") && row.nextElementSibling) {
        rowsContainer.insertBefore(row.nextElementSibling, row);
        updateRowControls();
        updatePreview();
      }
    });

    rowsContainer.addEventListener("change", function (event) {
      var row = event.target && event.target.closest ? event.target.closest("[data-rr-row]") : null;
      if (row) {
        updateRowUnlocks(row);
      }
      updatePreview();
    });

    rowsContainer.addEventListener("input", updatePreview);
  }

  if (titleEl) {
    titleEl.addEventListener("input", updatePreview);
  }
  if (descEl) {
    descEl.addEventListener("input", updatePreview);
  }

  if (rowsContainer) {
    var initRows = rowsContainer.querySelectorAll("[data-rr-row]");
    for (var k = 0; k < initRows.length; k += 1) {
      updateRowUnlocks(initRows[k]);
    }
  }
  updateRowControls();
  updatePreview();
})();
