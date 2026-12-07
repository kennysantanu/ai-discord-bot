(function () {
  "use strict";

  function byId(id) {
    return document.getElementById(id);
  }

  var pwForm = byId("settings-password-form");
  var confirmDialog = byId("settings-confirm-dialog");
  if (!pwForm && !confirmDialog) {
    return;
  }

  var noticeEl = byId("settings-notice");
  if (
    noticeEl &&
    noticeEl.textContent.trim() &&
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

  if (pwForm) {
    var currentEl = byId("current_password");
    var newEl = byId("new_password");
    var confirmEl = byId("confirm");
    var matchEl = byId("confirm-match");

    function clearFieldError(inputEl, errorId) {
      if (!inputEl) {
        return;
      }
      var errEl = byId(errorId);
      if (errEl) {
        errEl.hidden = true;
      }
      var wrap = inputEl.closest(".field");
      if (wrap) {
        wrap.classList.remove("field-invalid");
      }
      inputEl.removeAttribute("aria-invalid");
      var described = (inputEl.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter(function (part) {
          return part && part !== errorId;
        });
      if (described.length) {
        inputEl.setAttribute("aria-describedby", described.join(" "));
      } else {
        inputEl.removeAttribute("aria-describedby");
      }
    }

    function updateMatchHint() {
      if (!newEl || !confirmEl || !matchEl) {
        return;
      }
      if (!confirmEl.value) {
        matchEl.textContent = "";
        matchEl.hidden = true;
        matchEl.classList.remove("password-match-ok", "password-match-error");
        return;
      }
      var matches = newEl.value === confirmEl.value;
      matchEl.textContent = matches ? "Passwords match." : "Passwords do not match.";
      matchEl.classList.toggle("password-match-ok", matches);
      matchEl.classList.toggle("password-match-error", !matches);
      matchEl.hidden = false;
    }

    if (currentEl) {
      currentEl.addEventListener("input", function () {
        clearFieldError(currentEl, "current_password-error");
      });
    }
    if (newEl) {
      newEl.addEventListener("input", function () {
        clearFieldError(newEl, "new_password-error");
        updateMatchHint();
      });
    }
    if (confirmEl) {
      confirmEl.addEventListener("input", function () {
        clearFieldError(confirmEl, "confirm-error");
        updateMatchHint();
      });
    }
  }

  if (confirmDialog && typeof confirmDialog.showModal === "function") {
    var dialogTitleEl = byId("settings-dialog-title");
    var dialogDescEl = byId("settings-dialog-desc");
    var dialogForm = byId("settings-dialog-form");
    var dialogCancelBtn = byId("settings-dialog-cancel");
    var dialogConfirmBtn = byId("settings-dialog-confirm");
    var dialogSessionIdInput = byId("settings-dialog-session-id");
    var isDialogSubmitting = false;
    var lastTrigger = null;

    document.addEventListener("click", function (event) {
      var target = event.target;
      if (!target || typeof target.closest !== "function") {
        return;
      }
      var trigger = target.closest("[data-confirm-trigger]");
      if (!trigger) {
        return;
      }
      var disclosure = trigger.closest("[data-confirm-disclosure]");
      var rowForm = disclosure ? disclosure.querySelector("[data-confirm-form]") : null;
      if (!rowForm || !dialogForm) {
        return;
      }

      event.preventDefault();

      isDialogSubmitting = false;
      if (dialogConfirmBtn) {
        dialogConfirmBtn.disabled = false;
        dialogConfirmBtn.textContent =
          rowForm.getAttribute("data-confirm-button") || "Confirm";
      }
      if (dialogTitleEl) {
        dialogTitleEl.textContent =
          rowForm.getAttribute("data-confirm-title") || "Confirm action";
      }
      if (dialogDescEl) {
        dialogDescEl.textContent =
          rowForm.getAttribute("data-confirm-message") || "";
      }
      dialogForm.setAttribute("action", rowForm.getAttribute("action") || "");

      var rowCsrf = rowForm.querySelector('input[name="csrf_token"]');
      var dialogCsrf = dialogForm.querySelector('input[name="csrf_token"]');
      if (rowCsrf && dialogCsrf) {
        dialogCsrf.value = rowCsrf.value;
      }

      var rowSessionId = rowForm.querySelector('input[name="session_id"]');
      if (dialogSessionIdInput) {
        if (rowSessionId) {
          dialogSessionIdInput.disabled = false;
          dialogSessionIdInput.value = rowSessionId.value;
        } else {
          dialogSessionIdInput.value = "";
          dialogSessionIdInput.disabled = true;
        }
      }

      lastTrigger = trigger;
      confirmDialog.showModal();
      if (dialogCancelBtn) {
        dialogCancelBtn.focus();
      }
    });

    if (dialogCancelBtn) {
      dialogCancelBtn.addEventListener("click", function () {
        confirmDialog.close("cancel");
      });
    }

    confirmDialog.addEventListener("click", function (event) {
      if (event.target === confirmDialog) {
        confirmDialog.close("cancel");
      }
    });

    confirmDialog.addEventListener("close", function () {
      if (lastTrigger && typeof lastTrigger.focus === "function") {
        lastTrigger.focus();
      }
      lastTrigger = null;
    });

    if (dialogForm) {
      dialogForm.addEventListener("submit", function (event) {
        if (isDialogSubmitting) {
          event.preventDefault();
          return;
        }
        isDialogSubmitting = true;
        if (dialogConfirmBtn) {
          dialogConfirmBtn.disabled = true;
        }
      });
    }

    window.addEventListener("pageshow", function (event) {
      if (!event.persisted) {
        return;
      }
      isDialogSubmitting = false;
      if (dialogConfirmBtn) {
        dialogConfirmBtn.disabled = false;
      }
    });
  }
})();
