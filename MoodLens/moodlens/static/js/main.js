document.addEventListener("DOMContentLoaded", () => {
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
