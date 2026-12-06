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
