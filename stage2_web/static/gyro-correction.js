"use strict";

// 학습 기록에서 행렬 학습 + CNN (Brossard) 모델의 학습된 행렬과 TEST 보정량을 따로 보여 준다.
window.GyroCorrection = (() => {
  const endpoint = run => "/api/stage9/runs/" + encodeURIComponent(run) + "/gyro-correction";
  const axes = ["X", "Y", "Z"];
  const lines = [["matrix_deg_s", "행렬 보정량 C̃·원시", "--plot-blue"], ["nn_deg_s", "NN 보정량 σ·CNN", "--plot-orange"]];
  const number = (value, digits) => Number.isFinite(value)
    ? value.toLocaleString("ko-KR", {minimumFractionDigits:digits, maximumFractionDigits:digits}) : "—";
  const small = value => Number.isFinite(value) ? Number(value.toPrecision(4)).toLocaleString("ko-KR", {maximumSignificantDigits:4}) : "—";
  const el = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const hosts = new WeakMap();

  function table(caption, columns, rows) {
    const node = el("table", null, "exp-table");
    node.append(el("caption", caption));
    const head = node.createTHead().insertRow();
    for (const name of ["", ...columns]) head.append(el("th", name));
    const body = node.createTBody();
    for (const [label, values] of rows) {
      const row = body.insertRow();
      row.append(el("th", label));
      for (const value of values) row.append(el("td", value));
    }
    return node;
  }

  function draw(panels, series) {
    const times = series.time_s;
    panels.forEach(({canvas}, axis) => {
      const data = {t_s:times};
      const plotted = lines.map(([key, label, color], i) => {
        data["v" + i] = series[key].map(row => row?.[axis] ?? null);
        return {key:"v" + i, label, color, times};
      });
      drawTrace(canvas, data, plotted, {formatX:small, formatY:small});
    });
  }

  function graphs(box, run, test, refresh) {
    const section = el("div", null, "gyro-correction-graphs");
    if (test.arrays?.state !== "local") {
      section.append(el("p", "그래프 자료를 이 PC로 가져오면 TEST 창별 시간 그래프를 볼 수 있습니다.", "hint"));
      const control = window.ModelEvaluation.arraysControl({...test, state:"complete"});
      section.append(control);
      const update = event => { if (event.detail === test.id) { window.removeEventListener("test-arrays-updated", update); refresh(); } };
      window.addEventListener("test-arrays-updated", update);
      box.append(section);
      return;
    }
    const label = el("label", null, "field");
    label.append(el("span", "TEST 창"));
    const select = el("select");
    select.name = "gyro-correction-window";
    (test.window_list || []).forEach((row, i) => select.add(new Option(`창 ${row.window_id}` + (row.dataset_id ? ` · ${row.dataset_id}` : ""), String(i))));
    label.append(select);
    const status = el("p", null, "hint");
    status.setAttribute("role", "status");
    const legend = el("div", null, "curve-legend");
    for (const [, name, color] of lines) {
      const key = el("span", name), swatch = el("i");
      swatch.style.color = "var(" + color + ")";
      key.prepend(swatch); legend.append(key);
    }
    const panels = axes.map(axis => {
      const node = el("section", null, "curve-panel");
      node.append(el("h4", `${axis}축 보정량 (°/s)`));
      const canvas = el("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `${axis}축 행렬·NN 보정량 시간 그래프`);
      node.append(canvas, el("div", "시간 (s) · 자력계 관측 구간 평균", "curve-axis"));
      return {node, canvas};
    });
    section.append(label, status, legend, ...panels.map(p => p.node));
    box.append(section);
    let ticket = 0, current = null;
    async function load() {
      const request = ++ticket;
      status.textContent = "창의 보정량을 읽고 있습니다.";
      try {
        const series = await api(endpoint(run) + "?window=" + encodeURIComponent(select.value));
        if (request !== ticket) return;
        current = series;
        status.textContent = "";
        draw(panels, series);
      } catch (error) { if (request === ticket) status.textContent = error.message; }
    }
    select.onchange = load;
    // 접힌 칸 안의 그림은 크기가 없으므로 펼치거나 창 크기가 바뀔 때 다시 그린다.
    const resize = () => {
      if (!section.isConnected) { window.removeEventListener("resize", resize); return; }
      if (current && box.open) draw(panels, current);
    };
    window.addEventListener("resize", resize);
    box.addEventListener("toggle", resize);
    if (select.options.length) load(); else status.textContent = "TEST 창 목록이 없습니다.";
  }

  async function show(host, run) {
    const ticket = (hosts.get(host) || 0) + 1;
    hosts.set(host, ticket);
    host.replaceChildren();
    if (!run) return;
    let view;
    try { view = await api(endpoint(run)); }
    catch (error) {
      if (hosts.get(host) === ticket) host.replaceChildren(el("p", error.message, "hint"));
      return;
    }
    if (hosts.get(host) !== ticket || !view.matrix) return;
    const box = el("details", null, "fold gyro-correction");
    box.dataset.role = "gyro-correction";
    box.append(el("summary", "자이로 보정량 (행렬 / NN)"));
    box.append(table("학습된 행렬 I + C̃", axes, view.matrix.map((row, i) => [axes[i], row.map(v => number(v, 6))])));
    const test = view.test || {};
    if (test.state !== "complete") {
      box.append(el("p", "TEST 평가가 끝나면 TEST 보정량을 보여 줍니다.", "hint"));
    } else if (!test.mean_abs_deg_s) {
      box.append(el("p", "이 TEST 결과에는 행렬·NN 보정량이 저장되어 있지 않습니다.", "hint"));
    } else {
      const mean = test.mean_abs_deg_s;
      box.append(table(`TEST ${test.windows}창 평균 크기 (°/s) · 자력계 관측 구간 평균의 |값|을 모든 창·관측에서 평균`, axes,
        [["행렬 보정량 C̃·원시", mean.matrix.map(small)], ["NN 보정량 σ·CNN", mean.nn.map(small)]]));
      graphs(box, run, test, () => show(host, run));
    }
    host.replaceChildren(box);
  }
  return {show};
})();
