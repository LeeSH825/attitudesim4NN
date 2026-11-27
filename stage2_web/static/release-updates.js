(() => {
  const bar = document.getElementById("release-status");
  const message = document.getElementById("release-message");
  const install = document.getElementById("release-install");
  const check = document.getElementById("release-check");
  let release = null;
  let busy = false;

  function render(status) {
    release = status;
    bar.hidden = !status.enabled;
    if (bar.hidden) return;
    install.hidden = !status.available || Boolean(status.pending);
    if (status.pending) {
      message.textContent = status.pending + " 업데이트 예약됨. 작업을 마친 뒤 서버를 종료하고 실행기를 다시 여세요.";
    } else if (status.error) {
      message.textContent = status.error;
    } else if (status.available) {
      message.textContent = "현재 " + status.current + " · 새 버전 " + status.tag;
    } else {
      message.textContent = status.current + " · 최신 버전";
    }
  }

  async function load(action = "", body) {
    if (busy) return;
    busy = check.disabled = install.disabled = true;
    try {
      const options = body ? {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
      } : {};
      const response = await fetch("/api/updates" + action, options);
      const status = await response.json();
      if (!response.ok) throw new Error(status.error || "업데이트 요청을 처리할 수 없습니다.");
      render(status);
    } catch (error) {
      if (!bar.hidden) message.textContent = error.message;
    } finally {
      busy = check.disabled = install.disabled = false;
    }
  }

  check.addEventListener("click", () => load("/check", {}));
  install.addEventListener("click", () => load("/request", {tag: release.tag}));
  load();
  function refreshWhenVisible() {
    if (release?.enabled && !document.hidden) load();
  }
  window.setInterval(refreshWhenVisible, 15 * 60 * 1000);
  document.addEventListener("visibilitychange", refreshWhenVisible);
})();
