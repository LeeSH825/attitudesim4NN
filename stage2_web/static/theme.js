"use strict";

(() => {
  const storageKey = "orbit-studio.theme";
  const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
  const picker = () => document.getElementById("theme-preference");

  function readPreference() {
    try {
      const saved = localStorage.getItem(storageKey);
      if (saved === "light" || saved === "dark") return saved;
    } catch {
      // 브라우저가 저장소를 차단해도 현재 탭에서는 테마를 변경할 수 있다.
    }
    return "system";
  }

  let preference = readPreference();
  function applyTheme() {
    const theme = preference === "system" ? (systemTheme.matches ? "dark" : "light") : preference;
    const control = picker();
    if (control) control.value = preference;
    if (document.documentElement.dataset.theme === theme) return;
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#19252a" : "#ffffff";
    window.dispatchEvent(new Event("themechange"));
  }

  // 첫 화면을 그리기 전에 저장된 선택을 적용한다.
  applyTheme();
  systemTheme.addEventListener("change", () => {
    if (preference === "system") applyTheme();
  });
  window.addEventListener("storage", (event) => {
    if (event.key === storageKey || event.key === null) {
      preference = readPreference();
      applyTheme();
    }
  });
  document.addEventListener("DOMContentLoaded", () => {
    const control = picker();
    control.value = preference;
    control.addEventListener("change", () => {
      preference = control.value;
      try {
        if (preference === "system") localStorage.removeItem(storageKey);
        else localStorage.setItem(storageKey, preference);
      } catch {
        // 저장할 수 없는 환경에서는 이번 탭의 선택을 유지한다.
      }
      applyTheme();
    });
  }, { once: true });
})();
