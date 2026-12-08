"use strict";

window.TrainingCurves = (() => {
  const colors = ["--plot-green", "--plot-blue", "--plot-orange", "--plot-violet"];
  const hosts = new WeakMap();
  const finite = Number.isFinite;
  const field = key => row => row[key];
  const axis = {step:"사전학습 스텝", round:"학습 라운드", cycle:"배율 학습 주기"};
  const fmt = value => Number(value.toPrecision(4)).toLocaleString("ko-KR", {maximumSignificantDigits:4});
  const endpoint = id => "/api/stage9/runs/" + encodeURIComponent(id) + "/curve";
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };

  function line(rows, x, read, label, color, options = {}) {
    const times = [], values = [];
    for (const row of rows) {
      const y = read(row);
      if (finite(row[x]) && finite(y)) { times.push(row[x]); values.push(y); }
    }
    return {label, color, times, values, ...options};
  }
  function panels(curve) {
    const {pretrain = [], training = [], validation = []} = curve;
    function gatePanel(rows, title) {
      if (!rows) return [];
      const best = rows.reduce((chosen, row) => finite(row.cycle) && finite(row.selection_loss) &&
        (!chosen || row.selection_loss < chosen.selection_loss) ? row : chosen, null);
      return [{title, x:"cycle", y:"교차 엔트로피 손실", selected:best?.cycle,
        lines:[line(rows, "cycle", field("train_loss"), "TRAIN 손실", colors[0]),
               line(rows, "cycle", field("selection_loss"), "선택 VAL 손실", colors[1])]}];
    }
    const pre = [["objective","목적함수"], ["lg","자이로 손실"], ["lm","자기장 손실"], ["validation","검증 값"]]
      .map(([key, label], i) => line(pretrain, "step", field(key), label, colors[i]));
    pre.push(line(pretrain, "step", field("ld"), "자기장 방향 손실 (rad²)", "--curve-direction"));
    function gradients(rows, x, read, label, color) {
      return [
        line(rows, x, row => read(row)?.gradient_norm, label + " 기울기 크기", color, {axis:"right", dashed:true}),
        line(rows, x, row => {
          const step = read(row);
          return finite(step?.clip) && step.clip < 1 ? step.gradient_norm : null;
        }, label + " 기울기 잘림", color, {axis:"right", points:true})
      ];
    }
    pre.push(...gradients(pretrain, "step", row => row, "센서", colors[0]));
    const split = [];
    function phase(row, kind) {
      return row.phases?.find(p => p.phase === kind) || row.phases?.[kind === "gain" ? 0 : 1];
    }
    for (const [branch,label,color] of [[0,"이득 가지 0",colors[0]], [1,"이득 가지 1",colors[1]], [null,"이득",colors[0]]]) {
      split.push(line(training, "round", row => {
        const gain = phase(row, "gain");
        return (gain?.branch ?? null) === branch ? (gain?.objective ?? row.loss) : null;
      }, label + " 목적함수", color));
    }
    split.push(line(training, "round", row => phase(row, "sensor")?.objective, "센서 목적함수", colors[2]));
    split.push(line(training, "round", row => phase(row, "sensor")?.ld, "센서 자기장 방향 손실 (rad²)", "--curve-direction"));
    for (const [kind, label, color] of [["gain","이득",colors[1]],["sensor","센서",colors[2]]]) {
      split.push(...gradients(training, "round", row => phase(row, kind), label, color));
    }
    const bounded = validation.filter(row => row.window_rms_deg?.length && row.window_rms_deg.every(finite));
    const valid = [
      line(bounded, "round", row => Math.min(...row.window_rms_deg), "", colors[0]),
      line(bounded, "round", row => Math.max(...row.window_rms_deg), "창별 최솟값–최댓값", colors[0], {fillTo:"v0"}),
      line(validation, "round", field("mean_rms_deg"), "VALID 선택 창 평균 RMS", colors[1])
    ];
    return [
      {title:"사전학습", x:"step", y:"목적함수·손실", lines:pre, selected:curve.selected_step},
      ...gatePanel(curve.mag_gate_pretrain, "자력계 배율 사전학습"),
      ...gatePanel(curve.start_gate_pretrain, "시작용 배율"),
      {title:"Split 학습", x:"round", y:"목적함수", lines:split, selected:curve.selected_round},
      {title:"검증", x:"round", y:"VALID RMS (°)", lines:valid, selected:curve.selected_round}
    ];
  }
  function smooth(values) {
    let sum = 0;
    return values.map((v, i) => {
      sum += v;
      if (i >= 5) sum -= values[i-5];
      return sum / Math.min(i+1, 5);
    });
  }
  function domain(charts, dimension) {
    let lo = Infinity, hi = -Infinity;
    for (const p of charts.filter(item => item.x === dimension)) {
      for (const {times} of p.lines) if (times.length) {
        lo = Math.min(lo, times[0]); hi = Math.max(hi, times.at(-1));
      }
      if (finite(p.selected)) { lo = Math.min(lo, p.selected); hi = Math.max(hi, p.selected); }
    }
    return finite(lo) ? [lo, Math.max(lo + 1, hi)] : null;
  }
  function mount(host, key) {
    let view = hosts.get(host);
    if (view?.key === key && host.contains(view.note)) return view;
    host.innerHTML = '<div class="curve-controls"><label><input type="checkbox" data-curve="log"> 로그 축 (양수)</label>' +
      '<label><input type="checkbox" data-curve="average"> 이동평균 (5점)</label>' +
      '<button type="button" class="mini-button">전체 범위</button></div>' +
      '<div class="curve-panels"></div><p class="hint curve-note" role="status"></p>';
    view = {key, ranges:{}, cursors:{}, charts:[], plots:[], log:host.querySelector('[data-curve="log"]'),
      average:host.querySelector('[data-curve="average"]'), note:host.querySelector(".curve-note")};
    hosts.set(host, view);
    const chartsEl = host.querySelector(".curve-panels");
    view.draw = () => {
      for (const plot of view.plots) {
        const {p, canvas} = plot;
        const extent = domain(view.charts, p.x);
        if (!extent || !p.lines.some(s => s.times.length)) continue;
        const data = {t_s:extent};
        const series = [];
        p.lines.forEach((s, i) => {
          if (!s.times.length) return;
          const k = "v" + i;
          const values = view.average.checked && !s.points && !s.fillTo && !(p.lines.some(other => other.fillTo === k))
            ? smooth(s.values) : s.values;
          data[k] = view.log.checked ? values.map(v => v > 0 ? Math.log10(v) : null) : values;
          series.push({...s, key:k, points:s.points || s.times.length === 1});
        });
        const range = view.ranges[p.x] || extent, cursor = view.cursors[p.x];
        plot.bounds = drawTrace(canvas, data, series, {xRange:range, cursorTime:cursor, selectedX:p.selected,
          reserveRightAxis:view.charts.some(peer => peer.x === p.x && peer.lines.some(s => s.axis === "right" && s.times.length)),
          rightAxisLabel:"기울기 크기 (L2)", formatX:v => fmt(v), formatY:view.log.checked ? v => fmt(10 ** v) : undefined});
        const details = [];
        if (finite(cursor)) for (const s of p.lines) {
          const i = s.times.indexOf(cursor), value = data["v" + p.lines.indexOf(s)]?.[i];
          if (s.label && finite(value)) details.push(s.label + " " + fmt(view.log.checked ? 10 ** value : value));
        }
        plot.readout.textContent = finite(cursor) ? [axis[p.x] + " " + cursor, ...details].join(" · ") : "";
      }
    };
    view.set = charts => {
      view.charts = charts;
      while (view.plots.length > charts.length) view.plots.pop().node.remove();
      charts.forEach((p, i) => {
        let plot = view.plots[i];
        if (!plot) {
          const node = el("section");
          node.className = "curve-panel";
          node.innerHTML = '<h4></h4><div class="curve-legend"></div><canvas role="img"></canvas>' +
            '<div class="curve-axis"></div><div class="hint curve-readout"></div>';
          chartsEl.append(node);
          plot = {node, canvas:node.querySelector("canvas"), readout:node.querySelector(".curve-readout")};
          view.plots.push(plot);
          const position = e => {
            const b = plot.bounds;
            if (!b) return null;
            const px = e.clientX - plot.canvas.getBoundingClientRect().left;
            return Math.round(b.minT + (b.maxT-b.minT) * Math.max(0, Math.min(1, (px-b.left)/(b.right-b.left))));
          };
          const nearest = n => {
            let nearestValue, delta = Infinity;
            for (const s of plot.p.lines) for (const t of s.times) {
              if (Math.abs(n - t) < delta) { nearestValue = t; delta = Math.abs(n-t); }
            }
            return nearestValue;
          };
          let from;
          plot.canvas.onpointermove = e => {
            const at = position(e);
            if (finite(at)) { view.cursors[plot.p.x] = nearest(at); view.draw(); }
          };
          plot.canvas.onpointerdown = e => {
            if (e.button !== 0) return;
            from = position(e); plot.canvas.setPointerCapture(e.pointerId);
          };
          plot.canvas.onpointerup = e => {
            const to = position(e);
            if (finite(from) && finite(to) && to !== from) view.ranges[plot.p.x] = [Math.min(from,to), Math.max(from,to)];
            from = null; view.draw();
          };
          plot.canvas.onpointercancel = () => { from = null; };
          plot.canvas.ondblclick = () => { delete view.ranges[plot.p.x]; view.draw(); };
        }
        plot.p = p;
        plot.node.querySelector("h4").textContent = p.title;
        const legend = plot.node.querySelector(".curve-legend");
        legend.replaceChildren();
        for (const s of p.lines.filter(s => s.times.length && s.label)) {
          const key = el("span", s.label), swatch = el("i");
          swatch.className = s.points ? "point" : s.fillTo ? "band" : s.dashed ? "dashed" : "";
          swatch.style.color = "var(" + s.color + ")";
          key.prepend(swatch); legend.append(key);
        }
        if (finite(p.selected)) {
          const unit = {step:"스텝", round:"라운드", cycle:"주기"}[p.x];
          const selected = el("span", `선택 ${unit} ${p.selected}`);
          const swatch = el("i"); swatch.className = "selected"; selected.prepend(swatch); legend.append(selected);
        }
        const has = p.lines.some(s => s.times.length);
        plot.canvas.hidden = !has;
        const label = p.y + " / " + axis[p.x];
        plot.canvas.setAttribute("aria-label", p.title + " · " + label);
        plot.canvas.title = "드래그하여 확대 · 두 번 눌러 전체 범위";
        plot.node.querySelector(".curve-axis").textContent = has ? label : "기록된 표본이 없습니다.";
        if (!has) { plot.bounds = null; plot.readout.textContent = ""; }
      });
      view.draw();
    };
    view.average.onchange = view.log.onchange = view.draw;
    host.querySelector("button").onclick = () => { view.ranges = {}; view.draw(); };
    return view;
  }
  function show(host, data, key = "node") {
    const view = mount(host, key);
    view.set(panels(data));
    view.note.textContent = data.curve_available === false ? "이 실행의 학습 곡선을 가져오지 않았습니다." :
      data.source === "imported" || key === "node" ?
        "노드에서 가져온 실행에는 없음 · 기울기 크기와 잘림, 이득 가지 번호, 자기장 방향 손실, 창별 RMS 범위" : "";
  }
  function load(id) { return api(endpoint(id)); }
  function overlay(host, rows) {
    host.classList.add("curve-overlay");
    const lines = rows.map(({data, label}, i) => {
      const color = colors[i] || "--curve-run-" + i;
      if (!colors[i]) host.style.setProperty(color, "hsl(" + (i * 137.508 % 360) + " 62% var(--curve-lightness))");
      return line(data.validation || [], "round", field("mean_rms_deg"), label, color);
    });
    const view = mount(host, "overlay");
    view.set([{title:"검증 곡선 겹쳐 보기", x:"round", y:"VALID RMS (°)", lines}]);
    view.note.textContent = rows.filter(row => row.error).map(row => row.label + " · " + row.error).join(" / ");
  }
  window.addEventListener("resize", () => {
    for (const n of document.querySelectorAll(".curve-panels")) hosts.get(n.parentElement)?.draw();
  });
  return {load, show, overlay};
})();
