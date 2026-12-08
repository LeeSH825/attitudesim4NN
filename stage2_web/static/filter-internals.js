"use strict";

window.FilterInternals = (() => {
  // The chart can also display the stored magnetic variance as a standard deviation.
  const fields = {
    bias_deg_h: ["사후 자이로 바이어스", "°/h"],
    attitude_std_deg: ["자세 표준편차", "°"],
    bias_std_deg_h: ["바이어스 표준편차", "°/h"],
    innovation_uT: ["자기장 혁신", "µT", "norm"],
    innovation_normalized: ["정규화 혁신", "무차원", "norm"],
    gain_diag_deg_per_uT: ["자세 이득 대각 성분", "°/µT"],
    gain_norm_deg_per_uT: ["자세 이득 노름", "°/µT"],
    gain_factor: ["이득 배율 w", "무차원"],
    mag_gate_d1_uT: ["자력계 크기 차이 d1", "µT"],
    mag_gate_d3_uT: ["자력계 변화 차이 d3", "µT"],
    mag_gate_age_s: ["배율 추적 경과 시간", "초"],
    mag_check: ["자력계 검사값", "무차원", ["log1p 크기 차이", "log1p 방향 차이"]],
    correction_deg: ["자세 보정량", "°", "norm"],
    projected_gyro: ["자이로 투영 특징", "무차원"],
    projected_mag: ["자력계 투영 특징", "무차원"],
    gyro_correction_deg_s: ["자이로 보정량 (원시 − 보정, 1초 평균)", "°/s"],
    mag_correction_uT: ["자기 보정량 (원시 − 보정)", "µT"],
    mag_variance_uT2: ["자기 분산", "µT²"],
    mag_std_uT: ["자기 표준편차 (√분산)", "µT"],
  };
  const fmt = v => Number.isFinite(v) ? Number(v.toPrecision(5)).toLocaleString("ko-KR", {maximumSignificantDigits:5}) : "—";
  function mount(host, choices, selectTime, redrawOwner) {
    host.replaceChildren();
    if (!choices.length) return null;
    host.innerHTML = `<details class="run-settings fi-panel"><summary>내부 값</summary>
      <div class="exp-fields fi-selectors"></div>
      <p role="status" class="history-notice fi-status"></p>
      <div class="fi-chart" hidden><h3></h3><canvas class="exp-chart" role="img"></canvas>
      <dl class="trace-legend"></dl></div><div class="fi-hidden"></div></details>`;
    const details = host.firstElementChild;
    const controls = details.querySelector(".fi-selectors");
    const status = details.querySelector(".fi-status");
    const chart = details.querySelector(".fi-chart");
    const canvas = chart.querySelector("canvas");
    const hiddenHost = details.querySelector(".fi-hidden");
    const cache = new Map();
    const slots = [];
    let ticket = 0, readyTicket = -1, layout, xRange, cursorTime, hiddenCharts = [];
    function picker(label, options) {
      const field = document.createElement("label");
      field.className = "field";
      const caption = document.createElement("span");
      caption.textContent = label;
      const select = document.createElement("select");
      select.setAttribute("aria-label",label);
      select.append(...options);
      field.append(caption, select);
      controls.append(field);
      return select;
    }
    for (let i = 0; i < Math.min(choices.length, 2); i++) {
      const options = choices.map((c, j) => new Option(c.label, String(j)));
      if (i) options.unshift(new Option("비교 안 함", ""));
      const condition = picker(i ? "비교 조건" : "필터 조건", options);
      const quantity = picker(i ? "비교할 내부 값" : "표시할 내부 값", []);
      quantity.disabled = true;
      condition.onchange = () => {
        if (slots.length === 2 && slots[1].condition.value === slots[0].condition.value) {
          slots[1].condition.value = "";
        }
        load();
      };
      quantity.onchange = draw;
      slots.push({condition, quantity});
    }
    async function data(index, hidden = false) {
      const key = index + (hidden ? "/hidden" : "");
      if (!cache.has(key)) {
        const pending = choices[index].load(hidden).catch(error => { cache.delete(key); throw error; });
        cache.set(key, pending);
      }
      return cache.get(key);
    }
    async function load() {
      const current = ++ticket;
      chart.hidden = true;
      hiddenHost.replaceChildren();
      hiddenCharts = [];
      if (!details.open) return;
      status.textContent = "필터 내부 값을 계산하고 있습니다…";
      const errors = [];
      for (const slot of slots) {
        const index = slot.condition.value;
        slot.result = null;
        slot.quantity.disabled = true;
        slot.quantity.parentElement.hidden = index === "";
        if (index === "") continue;
        try {
          const result = await data(index);
          if (ticket !== current || !details.isConnected) return;
          if (result.series.mag_variance_uT2 && !result.series.mag_std_uT) {
            result.series.mag_std_uT = result.series.mag_variance_uT2.map(row => row.map(Math.sqrt));
          }
          slot.result = result;
          const previous = slot.quantity.value;
          const options = Object.keys(fields).filter(k => result.series[k]?.length);
          slot.quantity.replaceChildren(...options.map(k => new Option(fields[k][0] + " (" + fields[k][1] + ")", k)));
          if (options.includes(previous)) slot.quantity.value = previous;
          slot.quantity.disabled = !options.length;
          if (!options.length) errors.push(choices[index].label + " · 추적 구간에 표본이 없습니다.");
          if (result.hidden_available) addHidden(index, current);
        } catch (err) {
          if (ticket !== current) return;
          slot.quantity.replaceChildren();
          errors.push(choices[index].label + " · " + err.message);
        }
      }
      if (ticket !== current) return;
      status.textContent = errors.join(" ");
      readyTicket = current;
      draw();
    }
    function addHidden(index, current) {
      const section = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = choices[index].label + " · 은닉 상태와 중간값";
      const message = document.createElement("p");
      message.setAttribute("role", "status");
      section.append(summary, message);
      hiddenHost.append(section);
      let pending = false, ready = false;
      section.ontoggle = async () => {
        if (!section.open || pending) return;
        if (ready) { draw(); return; }
        pending = true;
        message.textContent = "은닉 상태를 계산하고 있습니다…";
        try {
          const result = await data(index, true);
          if (ticket !== current || !details.isConnected) return;
          for (const [key, rows] of Object.entries(result.hidden)) {
            if (!rows.length) continue;
            const title = document.createElement("h4");
            const map = document.createElement("canvas");
            let max = 0;
            for (const row of rows) for (const v of row) max = Math.max(max, Math.abs(v));
            title.textContent = key + " · 채널 1–" + rows[0].length + " · 범위 ±" + fmt(max);
            map.className = "exp-chart";
            map.setAttribute("role", "img");
            map.setAttribute("aria-label", title.textContent);
            section.append(title, map);
            const item = {map, times:result.hidden_time_s, bitmap:heatmap(rows,max), section};
            hiddenCharts.push(item);
            map.onclick = e => clickTime(e, item.layout);
          }
          message.textContent = "가로축은 경과 시간(초), 세로축은 위에서부터 채널 순서입니다. 파랑은 음수, 주황은 양수입니다.";
          ready = true;
          draw();
        } catch (err) { message.textContent = err.message; }
        finally { pending = false; }
      };
    }
    function heatmap(rows,max) {
      const bitmap = document.createElement("canvas");
      bitmap.width = rows.length;
      bitmap.height = rows[0].length;
      const ctx = bitmap.getContext("2d"), pixels = ctx.createImageData(bitmap.width,bitmap.height);
      rows.forEach((row,i) => row.forEach((value,j) => {
        const k = 4*(j*bitmap.width+i), f = Math.abs(value)/(max || 1);
        const color = value < 0 ? [22,91,174] : [192,85,12];
        for (let c=0; c<3; c++) pixels.data[k+c] = 249+(color[c]-249)*f;
        pixels.data[k+3] = 255;
      }));
      ctx.putImageData(pixels,0,0);
      return bitmap;
    }
    function drawMap(item) {
      if (!item.section.open) return;
      const surface = pixelCanvas(item.map);
      if (!surface) return;
      const {ctx, w, h} = surface, [min, max] = xRange;
      const left = 60, right = w - 60, top = 10, bottom = h - 26;
      const x = t => left + (t-min)/(max-min || 1)*(right-left);
      const {times, bitmap} = item;
      const step = times.length > 1 ? times[1]-times[0] : 1;
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.beginPath(); ctx.rect(left,top,right-left,bottom-top); ctx.clip();
      times.forEach((t,i) => {
        const a = i ? (times[i-1]+t)/2 : t-step/2;
        const b = i+1 < times.length ? (t+times[i+1])/2 : t+step/2;
        if (b < min || a > max) return;
        ctx.drawImage(bitmap,i,0,1,bitmap.height,x(a),top,Math.ceil(x(b)-x(a)),bottom-top);
      });
      ctx.fillStyle = getComputedStyle(canvas).getPropertyValue("--ink");
      if (Number.isFinite(cursorTime)) ctx.fillRect(x(cursorTime),top,1,bottom-top);
      ctx.restore();
      ctx.fillStyle = getComputedStyle(canvas).getPropertyValue("--plot-axis");
      ctx.textAlign = "left"; ctx.fillText(fmt(min) + " s",left,bottom+16);
      ctx.textAlign = "right"; ctx.fillText(fmt(max) + " s",right,bottom+16);
      item.layout = {left,right,minT:min,maxT:max};
    }
    function clickTime(event, bounds) {
      if (!bounds) return;
      const px = event.clientX-event.currentTarget.getBoundingClientRect().left-event.currentTarget.clientLeft;
      const f = Math.max(0,Math.min(1,(px-bounds.left)/(bounds.right-bounds.left)));
      selectTime(bounds.minT + f*(bounds.maxT-bounds.minT));
    }
    canvas.onclick = event => clickTime(event,layout);
    function draw() {
      if (readyTicket !== ticket || !details.open || !xRange || !details.isConnected) return;
      const lines = [], legends = [], units = [];
      const preview = {t_s:xRange};
      const titles = [];
      for (const [i,slot] of slots.entries()) {
        const key = slot.quantity.value, rows = slot.result?.series[key];
        if (!rows?.length) continue;
        const [name, unit, extra] = fields[key], times = slot.result.time_s;
        const label = choices[slot.condition.value].label;
        const multi = Array.isArray(rows[0]), n = multi ? rows[0].length : 1;
        if (!units.includes(unit)) units.push(unit);
        titles.push(name + " (" + unit + ")");
        for (let j = 0; j < n + (extra === "norm" ? 1 : 0); j++) {
          const values = multi ? rows.map(row => j === n ? Math.hypot(...row) : row[j]) : rows;
          const axis = j === n ? "크기" : Array.isArray(extra) ? extra[j] :
            n === 3 ? ["X","Y","Z"][j] : n === 1 ? "" : String(j+1);
          const index = lines.length, style = "--fi-color-" + index;
          canvas.style.setProperty(style,`hsl(${(198+j*137+i*47)%360} 66% var(--exp-luminance, 47%))`);
          const series = "s"+index;
          preview[series] = values;
          lines.push({key:series, times, color:style, axis:units[0] === unit ? "left" : "right", dashed:i === 1});
          const row = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
          row.style.setProperty("--series-color", canvas.style.getPropertyValue(style));
          if (i) dt.className = "fw-truth-line";
          dt.textContent = [label,name,axis].filter(Boolean).join(" · ");
          dd.textContent = fmt(values[times.indexOf(cursorTime)]) + " " + unit;
          row.append(dt,dd); legends.push(row);
        }
      }
      chart.hidden = !lines.length;
      chart.querySelector("dl").replaceChildren(...legends);
      if (lines.length) {
        chart.querySelector("h3").textContent = [...new Set(titles)].join(" / ") + " · 경과 시간 (초)";
        canvas.setAttribute("aria-label",chart.querySelector("h3").textContent);
        layout = drawTrace(canvas,preview,lines,{xRange,cursorTime,reserveRightAxis:true,rightAxisLabel:units[1]});
        chart.dataset.cursorTime = String(cursorTime);
      }
      hiddenCharts.forEach(drawMap);
    }
    details.ontoggle = () => { load(); redrawOwner?.(); };
    return {
      get open() { return details.open; },
      sync(range, seconds) { xRange = range; cursorTime = seconds; draw(); },
      clear() { ticket++; host.replaceChildren(); cache.clear(); },
    };
  }
  return {mount};
})();
