"use strict";

window.ComparisonChart = (() => {
  const number = new Intl.NumberFormat("ko-KR", {maximumSignificantDigits: 5});
  const format = value => Number.isFinite(value) ? number.format(value) : "—";

  function plot(canvas, lines, range, cursor, log, overlays, gain = false) {
    const labels = canvas.parentElement.querySelector(".cv-end-labels");
    labels.replaceChildren();
    const width = Math.min(230, Math.max(82, Math.round(canvas.clientWidth * 0.27)));
    canvas.style.height = Math.max(gain ? 125 : 280, lines.length * 19 + 58) + "px";
    const series = {t_s: range}, styles = [];
    for (const [i, line] of lines.entries()) {
      const key = "series" + i;
      series[key] = log ? line.values.map(v => v > 0 ? Math.log10(v) : null) : line.values;
      styles.push({key, times: line.times, color: line.color, dashed: line.truth, wrap: line.wrap && !log});
    }
    const options = {xRange: range, cursorTime: cursor, labelWidth: width, overlays,
      shadeUntil:overlays?.common_start_s, shadeLabel:"시작 전"};
    if (gain) options.yRange = [0, 1];
    if (!styles.some(s => series[s.key].some(Number.isFinite))) {
      series.empty = [null, null];
      styles.push({key:"empty", times:range, color:"--muted"});
      options.yRange = [0, 1];
    }
    if (log) options.formatY = value => format(10 ** value);
    const bounds = drawTrace(canvas, series, styles, options);
    if (!bounds?.leftRange) return;
    const [minY, maxY] = bounds.leftRange;
    const endpoints = [];
    for (const [i, line] of lines.entries()) {
      const values = series[styles[i].key];
      let index = values.length - 1;
      while (index >= 0 && (line.times[index] > range[1] || !Number.isFinite(values[index]))) index--;
      if (index < 0 || line.times[index] < range[0]) continue;
      const y = bounds.bottom - (values[index] - minY) / (maxY - minY) * (bounds.bottom - bounds.top);
      const x = bounds.left + (line.times[index] - range[0]) / (range[1] - range[0]) * (bounds.right - bounds.left);
      endpoints.push({line, x, y, top: y});
    }
    endpoints.sort((a, b) => a.y - b.y);
    let edge = bounds.top - 18;
    for (const point of endpoints) {
      point.top = Math.max(point.y, edge + 18);
      edge = point.top;
    }
    edge = bounds.bottom + 18;
    for (const point of endpoints.reverse()) {
      point.top = Math.min(edge - 18, point.top);
      edge = point.top;
    }
    const ctx = canvas.getContext("2d"), style = getComputedStyle(canvas);
    for (const {line, x, y, top} of endpoints) {
      const label = document.createElement("span");
      label.textContent = label.title = line.label;
      label.style.cssText = "top:" + top + "px;left:" + (bounds.right + 10) + "px;color:var(" + line.color + ")";
      labels.append(label);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(bounds.right + 8, top);
      ctx.lineWidth = 0.8;
      ctx.strokeStyle = style.getPropertyValue(line.color);
      ctx.stroke();
    }
    return bounds;
  }

  const headers = [
    [["clean_all","교란 없음 · 추적 시작 이후"], ["clean_half","교란 없음 · 후반 절반"], ["event","교란 중"],
     ["clean_event","같은 구간 · 교란 없음"], ["post","종료 뒤 120초"], ["early","초기 교란 · 추적 시작 이후"]],
    [["pass_in","통과 중"], ["pass_out","같은 창의 통과 밖"], ["pass_diff","차이"], ["pass_ci","차이의 95 % 구간"],
     ["init_pass","초기 통과 · 추적 시작 이후"]]
  ];
  function summaryTable(caption, columns, rows) {
    const table = document.createElement("table");
    table.className = "dc-counts exp-table";
    table.createCaption().textContent = caption;
    const head = table.createTHead().insertRow();
    for (const title of ["필터 조건", ...columns.map(col => col[1])]) {
      const th = document.createElement("th");
      th.scope = "col"; th.textContent = title; head.append(th);
    }
    const body = table.createTBody();
    for (const row of rows) {
      const tr = body.insertRow(), th = document.createElement("th");
      th.scope = "row"; th.textContent = row.label; tr.append(th);
      if (row.fallback_windows != null) th.textContent += ` · 모든 초로 시작한 창 ${row.fallback_windows}개`;
      for (const [key] of columns) {
        const cell = row[key];
        const value = Array.isArray(cell.value) ? cell.value.map(format).join(" ~ ") : format(cell.value);
        tr.insertCell().textContent = value + " (n=" + cell.n + ")";
      }
    }
    return table;
  }
  function summary(host, result) {
    host.replaceChildren(summaryTable("자세 오차 (°)", headers[0], result.rows),
      summaryTable("지상국 통과와 자세 오차 (°)", headers[1], result.rows));
  }
  return {plot, summary, format};
})();
