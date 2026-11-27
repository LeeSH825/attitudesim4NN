"use strict";

let selectedAttitudeWindow = null;

function getAttitudePreview(job) {
  if (job && selectedAttitudeWindow?.jobId === job.id) return selectedAttitudeWindow.preview;
  return job?.summary?.attitude_preview;
}

function mountAttitudeWindow(host, job, onChange) {
  const times = job.summary?.attitude_preview?.t_s;
  if (!host || !times?.length) return;
  if (selectedAttitudeWindow?.jobId !== job.id) selectedAttitudeWindow = null;
  const first = times[0], last = times.at(-1);
  host.innerHTML = `
    <summary>자세 조회 구간<span class="window-label"></span></summary>
    <form class="window-form">
      <label class="field"><span>시작 (경과 초)</span><input type="number" name="start" step="any" required></label>
      <label class="field"><span>종료 (경과 초)</span><input type="number" name="end" step="any" required></label>
      <button type="submit" class="button secondary">구간 보기</button>
      <button type="button" class="reset">전체 보기</button>
    </form>
    <p class="hint window-message" role="status"></p>`;
  const form = host.querySelector("form");
  const start = form.elements.namedItem("start"), end = form.elements.namedItem("end");
  const label = host.querySelector(".window-label"), message = host.querySelector(".window-message");
  for (const input of [start, end]) {
    input.min = first;
    input.max = last;
  }
  start.value = selectedAttitudeWindow?.start ?? first;
  end.value = selectedAttitudeWindow?.end ?? Math.min(first + 600, last);
  const describe = () => {
    label.textContent = selectedAttitudeWindow
      ? `${fmt(selectedAttitudeWindow.start)} ~ ${fmt(selectedAttitudeWindow.end)}초`
      : "전체";
  };
  describe();
  let requestNumber = 0;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const request = ++requestNumber;
    const left = start.valueAsNumber, right = end.valueAsNumber;
    if (!(left < right)) {
      message.textContent = "종료를 시작보다 늦게 설정하세요.";
      return;
    }
    message.textContent = "저장된 자세 표본을 읽고 있습니다.";
    try {
      const query = new URLSearchParams({ start_s: left, end_s: right });
      const preview = await api(`/api/jobs/${encodeURIComponent(job.id)}/attitude-preview?${query}`);
      if (request !== requestNumber || !host.isConnected) return;
      selectedAttitudeWindow = { jobId: job.id, start: left, end: right, preview };
      message.textContent = "";
      describe();
      onChange();
    } catch (error) {
      if (request === requestNumber && host.isConnected) message.textContent = error.message;
    }
  });
  form.querySelector(".reset").addEventListener("click", () => {
    ++requestNumber;
    selectedAttitudeWindow = null;
    message.textContent = "";
    describe();
    onChange();
  });
}
