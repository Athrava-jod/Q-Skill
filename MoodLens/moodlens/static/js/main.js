document.addEventListener("DOMContentLoaded", () => {
  // Mobile navbar toggle
  const navToggle = document.querySelector(".nav-toggle");
  const primaryNav = document.getElementById("primary-nav");
  if (navToggle && primaryNav) {
    navToggle.addEventListener("click", () => {
      const isOpen = primaryNav.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // Dismissible flash notifications
  document.querySelectorAll(".alert-dismiss").forEach((btn) => {
    btn.addEventListener("click", () => {
      const alertEl = btn.closest(".flash-message");
      if (alertEl) {
        alertEl.remove();
      }
    });
  });

  // Single-text analyzer character counter and clear button
  const textarea = document.getElementById("text-input");
  const charCount = document.getElementById("char-count");
  const clearBtn = document.getElementById("clear-btn");

  if (!textarea || !charCount) {
    return;
  }

  const updateCount = () => {
    const length = textarea.value.length;
    charCount.textContent = `${length} character${length === 1 ? "" : "s"}`;
  };

  textarea.addEventListener("input", updateCount);

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      textarea.value = "";
      updateCount();
      textarea.focus();
    });
  }
});
