/* Compact interface symbols and offline, resolution-independent canvas drawings. */
const iconPaths = {
  grid: "M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z",
  clock: "M12 3A9 9 0 1 1 12 21A9 9 0 1 1 12 3ZM12 7V12L16 14",
  satellite:
    "M9 7L17 15L13 19L5 11ZM12 7L16 3L21 8L17 12M8 13L4 17L7 20L11 16M16 17Q20 17 20 13M16 21Q24 21 24 13",
  reset: "M3 10A9 9 0 1 1 5 18M3 4V10H9",
  orbit: "M12 4A8 8 0 1 1 12 20A8 8 0 1 1 12 4ZM2 17C0 14 17 2 21 5S7 22 2 17Z",
  target:
    "M12 4A8 8 0 1 1 12 20A8 8 0 1 1 12 4ZM12 9A3 3 0 1 1 12 15A3 3 0 1 1 12 9ZM12 2V5M12 19V22M2 12H5M19 12H22",
  signal: "M2 12H6L9 5L13 19L16 9L18 12H22",
  play: "M6 3L21 12L6 21Z",
  layers: "M12 3L22 8L12 13L2 8ZM3 12L12 17L21 12M3 16L12 21L21 16",
  plus: "M12 4V20M4 12H20",
  calendar: "M4 5H20V21H4ZM4 10H20M8 3V7M16 3V7M8 14H10M14 14H16",
  sliders: "M3 6H8M12 6H21M3 12H15M19 12H21M3 18H6M10 18H21M10 4V8M17 10V14M8 16V20",
  list: "M8 6H21M8 12H21M8 18H21M3 6H4M3 12H4M3 18H4",
  axis: "M5 19V3M5 19H22M5 19L16 8",
  upload: "M12 16V3M7 8L12 3L17 8M3 16V21H21V16",
  download: "M12 3V16M7 11L12 16L17 11M3 16V21H21V16",
  info: "M12 3A9 9 0 1 1 12 21A9 9 0 1 1 12 3ZM12 11V17M12 7V8",
  trash: "M5 6H19M9 6V3H15V6M7 6L8 21H16L17 6M10 10V17M14 10V17",
  radio:
    "M12 18L9 21H15ZM12 18V11M9 8A4 4 0 0 0 9 14M15 8A4 4 0 0 1 15 14M6 5A8 8 0 0 0 6 17M18 5A8 8 0 0 1 18 17",
  box: "M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22",
};
function paintIcons(root = document) {
  for (const holder of root.querySelectorAll("i[data-icon]:empty")) {
    const path = iconPaths[holder.dataset.icon];
    if (!path) continue;
    holder.setAttribute("aria-hidden", "true");
    const paint = holder.dataset.icon === "play" ? 'fill="currentColor"' : 'fill="none" stroke="currentColor"';
    holder.innerHTML = `<svg viewBox="0 0 24 24" focusable="false" ${paint}
      stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${path}"/></svg>`;
  }
}
function pixelCanvas(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = Math.min(window.devicePixelRatio || 1, 3);
  if (!w || !h) return null;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.scale(dpr, dpr);
  return {
    ctx,
    w,
    h,
  };
}
function missionArt(dimensions) {
  const canvas = document.getElementById("mission-art"),
    surface = pixelCanvas(canvas);
  if (!surface) return;
  const { ctx, w, h } = surface;
  const cx = w * (w < 600 ? 1.04 : 0.81),
    cy = h * 0.61,
    r = h * 0.65,
    tilt = -0.19,
    tau = 2 * Math.PI;
  const bg = ctx.createLinearGradient(0, 0, w, h);
  const style = getComputedStyle(canvas);
  const skyStart = style.getPropertyValue("--hero-sky-start").trim();
  bg.addColorStop(0, skyStart);
  bg.addColorStop(0.53, style.getPropertyValue("--hero-sky-mid"));
  bg.addColorStop(1, style.getPropertyValue("--hero-sky-end"));
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
  for (let n = 0; n < 160; n++) {
    const x = (((((n * 347 + Math.sin(n * 2.13) * 80) % 1000) + 1000) % 1000) / 1000) * w,
      y = (((((n * 733 + Math.cos(n) * 42) % 997) + 997) % 997) / 997) * h;
    if (x < w * 0.35) continue;
    ctx.fillStyle = n % 11 === 0 ? "#9bcbb998" : "#a2ccc540";
    ctx.fillRect(x, y, n % 13 === 0 ? 1.6 : 1, n % 13 === 0 ? 1.6 : 1);
  }
  function orbit(back) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-0.35);
    ctx.strokeStyle = back ? "#6dbfa24a" : "#b2ebc1b8";
    ctx.lineWidth = back ? 1 : 1.25;
    ctx.beginPath();
    ctx.ellipse(0, 0, r * 1.59, r * 0.4, 0, back ? Math.PI : 0, back ? tau : Math.PI);
    ctx.stroke();
    ctx.restore();
  }
  orbit(true);
  const atmosphere = ctx.createRadialGradient(
    cx - r * 0.3,
    cy - r * 0.78,
    r * 0.1,
    cx,
    cy,
    r * 1.08
  );
  atmosphere.addColorStop(0, "#416f74");
  atmosphere.addColorStop(0.68, "#173d47");
  atmosphere.addColorStop(0.92, "#102e39");
  atmosphere.addColorStop(0.927, "#8bbfbb");
  atmosphere.addColorStop(0.94, "#486f71");
  atmosphere.addColorStop(1, "#17373f00");
  ctx.fillStyle = atmosphere;
  ctx.beginPath();
  ctx.arc(cx, cy, r * 1.08, 0, tau);
  ctx.fill();
  function project(lat, lon) {
    const z = Math.sin(lat) * Math.sin(0.33) + Math.cos(lat) * Math.cos(lon) * Math.cos(0.33),
      v = Math.sin(lat) * Math.cos(0.33) - Math.cos(lat) * Math.cos(lon) * Math.sin(0.33),
      u = Math.cos(lat) * Math.sin(lon);
    return [
      cx + r * (u * Math.cos(tilt) + v * Math.sin(tilt)),
      cy + r * (u * Math.sin(tilt) - v * Math.cos(tilt)),
      z,
    ];
  }
  function line(points, color) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    let last = false;
    for (const p of points) {
      if (p[2] < 0) {
        last = false;
        continue;
      }
      if (last) ctx.lineTo(p[0], p[1]);
      else ctx.moveTo(p[0], p[1]);
      last = true;
    }
    ctx.stroke();
  }
  ctx.lineWidth = 0.65;
  for (let d = -75; d <= 75; d += 15) {
    const p = [];
    for (let i = -180; i <= 180; i += 2) p.push(project((d * Math.PI) / 180, (i * Math.PI) / 180));
    line(p, d === 0 ? "#8bc2ad80" : "#85b5ad56");
  }
  for (let d = -180; d < 180; d += 15) {
    const p = [];
    for (let i = -90; i <= 90; i += 2) p.push(project((i * Math.PI) / 180, (d * Math.PI) / 180));
    line(p, "#83b7ac59");
  }
  orbit(false);
  if (dimensions) {
    // A box at the orbital marker uses the configured body aspect ratios.
    const max = Math.max(...dimensions),
      size = w < 600 ? 14 : 19,
      x = (dimensions[0] / max) * size,
      y = (dimensions[1] / max) * size,
      z = (dimensions[2] / max) * size;
    ctx.save();
    ctx.translate(cx - r * 1.09, cy + r * 0.08);
    ctx.rotate(-0.18);
    function vertex(a, b, c) {
      return [(a * x - b * y) * 0.82, (a * x + b * y) * 0.46 - c * z];
    }
    function face(vertices, fill) {
      ctx.beginPath();
      vertices
        .map((p) => vertex(...p))
        .forEach(([xx, yy], i) => (i ? ctx.lineTo(xx, yy) : ctx.moveTo(xx, yy)));
      ctx.closePath();
      ctx.strokeStyle = "#ccedcb";
      ctx.lineWidth = 1.1;
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.stroke();
    }
    face(
      [
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
      ],
      "#699287"
    );
    face(
      [
        [1, -1, 1],
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, -1],
      ],
      "#2c5956"
    );
    face(
      [
        [-1, 1, 1],
        [1, 1, 1],
        [1, 1, -1],
        [-1, 1, -1],
      ],
      "#416d63"
    );
    ctx.restore();
    if (w > 650) {
      ctx.strokeStyle = "#a6d9bb81";
      ctx.lineWidth = 0.75;
      const xx = cx - r * 1.09 - 12,
        yy = cy + r * 0.08 + 10;
      ctx.beginPath();
      ctx.moveTo(xx, yy);
      ctx.lineTo(xx - 18, yy + 10);
      ctx.lineTo(xx - 65, yy + 10);
      ctx.stroke();
      ctx.fillStyle = "#b1d5c2";
      ctx.font = "9px Consolas, monospace";
      ctx.fillText("BODY FRAME", xx - 69, yy + 6);
    }
  }
  const fade = ctx.createLinearGradient(0, 0, w, 0);
  fade.addColorStop(0, skyStart);
  fade.addColorStop(0.3, `color-mix(in srgb, ${skyStart} 94%, transparent)`);
  fade.addColorStop(w < 600 ? 0.8 : 0.62, "transparent");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, w, h);
}
// The epoch describes the simulated orbit. KST is UTC+09:00 for the entire run.
function formatMissionTime(epochMs, seconds, mode = "utc") {
  if (!Number.isFinite(epochMs) || !Number.isFinite(seconds) || !["utc", "kst"].includes(mode)) {
    return null;
  }
  const displayMs = epochMs + Math.round(seconds * 1000) + (mode === "kst" ? 9 * 3600000 : 0);
  const date = new Date(displayMs);
  if (!Number.isFinite(date.getTime())) return null;
  return date.toISOString().replace("T", " ").replace(/(?:\.000)?Z$/, "");
}

function drawTimeTicks(ctx, x, xx, width, bottom, clock, style) {
  const first = 0;
  const last = x.length - 1;
  const indices = [...new Set([first, Math.floor(last / 2), last])];
  const zone = clock.mode === "kst" ? "KST" : "UTC";
  const span = x[last] - x[first];
  const digits = span > 0 && span < 0.01 ? Math.min(20, Math.ceil(-Math.log10(span)) + 1) : 3;
  ctx.font = "11px Consolas, monospace";
  ctx.fillStyle = style.getPropertyValue("--plot-axis");
  ctx.textAlign = "center";

  const ticks = indices.map((index) => {
    const stamp = formatMissionTime(clock.epochMs, x[index], clock.mode);
    const [date, time] = stamp ? stamp.split(" ") : [];
    const label = clock.formatX ? clock.formatX(x[index]) : time
      ? time + (width >= 300 ? " " + zone : "")
      : x[index].toLocaleString("ko-KR", { maximumFractionDigits: digits }) + " s";
    const position = xx(x[index]);
    const half = Math.max(ctx.measureText(label).width, date ? ctx.measureText(date).width : 0) / 2;
    const center = Math.max(half + 2, Math.min(width - half - 2, position));
    return { date, label, position, center, left: center - half, right: center + half };
  });
  let previousDate;
  for (const [i, tick] of ticks.entries()) {
    if (i > 0 && i < ticks.length - 1) {
      if (tick.left < ticks[0].right + 12 || tick.right > ticks.at(-1).left - 12) continue;
    }
    ctx.beginPath();
    ctx.strokeStyle = style.getPropertyValue("--plot-tick");
    ctx.moveTo(tick.position, bottom);
    ctx.lineTo(tick.position, bottom + 4);
    ctx.stroke();
    ctx.fillText(tick.label, tick.center, bottom + 17);
    if (tick.date && tick.date !== previousDate) {
      ctx.fillText(tick.date, tick.center, bottom + 32);
      previousDate = tick.date;
    }
  }
}

function drawTrace(canvas, preview, keyOrSeries, clock = {}) {
  const surface = pixelCanvas(canvas);
  if (!surface) return;
  const { ctx, w, h } = surface;
  const x = preview.t_s;
  const lines = typeof keyOrSeries === "string" ? [{ key: keyOrSeries, color: "--plot-green" }] : keyOrSeries;
  if (!x?.length || !lines?.length) return;
  const style = getComputedStyle(canvas);
  const series = lines.map(line => ({
    ...line, color: style.getPropertyValue(line.color), times: line.times || x,
    wrap: line.wrap || ["longitude_deg", "roll_deg", "yaw_deg"].includes(line.key),
  }));
  const validRange = range => Array.isArray(range) && range.length === 2 &&
    range.every(Number.isFinite) && range[0] < range[1];
  const zoomed = validRange(clock.xRange);
  const [minT, maxT] = zoomed ? clock.xRange : [x[0], x.at(-1)];
  function visibleYRange(linesOnAxis, fixedRange) {
    if (!linesOnAxis.length) return null;
    if (validRange(fixedRange)) return fixedRange;
    let lo = Infinity, hi = -Infinity;
    function include(value) {
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
    for (const { key, times, wrap } of linesOnAxis) {
      const values = preview[key] || [];
      for (let i = 0; i < values.length; i++) {
        const value = values[i], time = times[i];
        if (!Number.isFinite(value) || !Number.isFinite(time)) continue;
        if (!zoomed || (time >= minT && time <= maxT)) include(value);
        if (!zoomed || !i || time <= minT || times[i - 1] >= maxT) continue;
        // Include a segment's visible endpoints even when both samples lie outside the zoom.
        const prev = values[i - 1], prevTime = times[i - 1];
        if (!Number.isFinite(prev) || !(time > prevTime) || (wrap && Math.abs(value - prev) > 180)) continue;
        if (prevTime < minT) include(prev + (value - prev) * ((minT - prevTime) / (time - prevTime)));
        if (time > maxT) include(prev + (value - prev) * ((maxT - prevTime) / (time - prevTime)));
      }
    }
    if (lo === Infinity) return null;
    const pad = (hi - lo) * 0.1 || Math.max(Math.abs(lo) * 0.000005, 0.00001);
    return [lo - pad, hi + pad];
  }
  let leftRange = visibleYRange(series.filter(line => line.axis !== "right"), clock.yRange);
  const rightRange = visibleYRange(series.filter(line => line.axis === "right"), clock.rightYRange);
  if (!leftRange && !rightRange && clock.shadeLabel && clock.shadeUntil >= minT) leftRange = [0, 1];
  if (!leftRange && !rightRange) return;
  const bounds = {
    l: 60,
    r: w - (clock.labelWidth || (rightRange || clock.reserveRightAxis ? 60 : 13)),
    t: rightRange && clock.rightAxisLabel ? 24 : 15,
    b: h - (formatMissionTime(clock.epochMs, minT, clock.mode) ? 39 : 26),
  };
  if (bounds.r <= bounds.l || bounds.b <= bounds.t) return;
  const xx = (t) => bounds.l + (bounds.r - bounds.l) * ((t - minT) / (maxT - minT || 1)),
    yy = (v, range) => bounds.b - (bounds.b - bounds.t) * ((v - range[0]) / (range[1] - range[0]));
  if (clock.shadeUntil > minT) {
    ctx.fillStyle = style.getPropertyValue("--plot-shade");
    ctx.fillRect(bounds.l, bounds.t, xx(Math.min(clock.shadeUntil, maxT)) - bounds.l, bounds.b - bounds.t);
    if (clock.shadeLabel) {
      ctx.save();
      ctx.font = "12px sans-serif";
      ctx.fillStyle = style.getPropertyValue("--ink");
      ctx.textAlign = "left";
      ctx.fillText(clock.shadeLabel, bounds.l + 3, bounds.t + 14);
      ctx.restore();
    }
  }
  if (clock.overlays) DisturbanceOverlay.draw(canvas, {
    left: bounds.l, right: bounds.r, top: bounds.t, bottom: bounds.b, minT, maxT
  }, clock.overlays.disturbances, clock.overlays.passes);
  ctx.font = "10px Consolas, monospace";
  ctx.fillStyle = style.getPropertyValue("--plot-axis");
  if (rightRange && clock.rightAxisLabel) {
    ctx.textAlign = "right";
    ctx.fillText(clock.rightAxisLabel, w - 4, bounds.t - 11);
  }
  function tickLabel(range, fraction) {
    const span = range[1] - range[0], value = range[0] + span * fraction;
    if (clock.formatY) return clock.formatY(value);
    const digits = Math.max(span < 0.01 ? 5 : span < 1 ? 3 : 1, Math.ceil(-Math.log10(span / 3)));
    return digits <= 12 ? value.toFixed(digits) : String(value);
  }
  for (let i = 0; i < 4; i++) {
    const fraction = i / 3, py = bounds.b - (bounds.b - bounds.t) * fraction;
    ctx.strokeStyle = style.getPropertyValue("--plot-grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(bounds.l, py);
    ctx.lineTo(bounds.r, py);
    ctx.stroke();
    if (leftRange) {
      ctx.textAlign = "right";
      ctx.fillText(tickLabel(leftRange, fraction), bounds.l - 5, py + 3);
    }
    if (rightRange) {
      ctx.textAlign = "left";
      ctx.fillText(tickLabel(rightRange, fraction), bounds.r + 5, py + 3, w - bounds.r - 7);
    }
  }
  const ticks = zoomed ? [minT, minT + (maxT - minT) / 2, maxT] : x;
  drawTimeTicks(ctx, ticks, xx, w, bounds.b, clock, style);
  ctx.save();
  ctx.beginPath();
  ctx.rect(bounds.l, bounds.t, bounds.r - bounds.l, bounds.b - bounds.t);
  ctx.clip();
  for (const {key, fillTo, color, times} of series) {
    if (!fillTo || !leftRange) continue;
    const upper = preview[key], lower = preview[fillTo];
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.15;
    for (let i = 1; i < times.length; i++) {
      if (![upper[i-1], upper[i], lower[i-1], lower[i]].every(Number.isFinite)) continue;
      ctx.beginPath();
      ctx.moveTo(xx(times[i-1]), yy(upper[i-1], leftRange));
      ctx.lineTo(xx(times[i]), yy(upper[i], leftRange));
      ctx.lineTo(xx(times[i]), yy(lower[i], leftRange));
      ctx.lineTo(xx(times[i-1]), yy(lower[i-1], leftRange));
      ctx.closePath();
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
  if (Number.isFinite(clock.selectedX)) {
    ctx.strokeStyle = style.getPropertyValue("--plot-violet");
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    ctx.moveTo(xx(clock.selectedX), bounds.t);
    ctx.lineTo(xx(clock.selectedX), bounds.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const { key, color, times, wrap, axis, dashed = false, points = false } of series) {
    const values = preview[key];
    const range = axis === "right" ? rightRange : leftRange;
    if (!values || !range) continue;
    if (points) {
      ctx.fillStyle = color;
      values.forEach((value, index) => {
        if (!Number.isFinite(value)) return;
        ctx.beginPath();
        ctx.arc(xx(times[index]), yy(value, range), 3, 0, 2 * Math.PI);
        ctx.fill();
      });
      continue;
    }
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    values.forEach((value, index) => {
      if (!Number.isFinite(value)) return;
      const previous = values[index - 1];
      if (!Number.isFinite(previous) || (wrap && Math.abs(value - previous) > 180)) {
        ctx.moveTo(xx(times[index]), yy(value, range));
      } else {
        ctx.lineTo(xx(times[index]), yy(value, range));
      }
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
    if (dashed) ctx.setLineDash([]);
  }
  const i = clock.sampleIndex;
  const cursor = Number.isFinite(clock.cursorTime) ? clock.cursorTime : x[i];
  if (Number.isFinite(cursor) && cursor >= minT && cursor <= maxT) {
    const px = xx(cursor);
    ctx.lineWidth = 1;
    ctx.strokeStyle = style.getPropertyValue("--plot-cursor");
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(px, bounds.t);
    ctx.lineTo(px, bounds.b);
    ctx.stroke();
    ctx.setLineDash([]);
    for (const { key, color, times, axis } of series) {
      const index = times === x && x[i] === cursor ? i : times.indexOf(cursor);
      const value = preview[key]?.[index];
      const range = axis === "right" ? rightRange : leftRange;
      if (!Number.isFinite(value) || !range) continue;
      ctx.beginPath();
      ctx.arc(px, yy(value, range), 4, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = style.getPropertyValue("--plot-marker-edge");
      ctx.stroke();
    }
  }
  ctx.restore();
  return {left:bounds.l, right:bounds.r, top:bounds.t, bottom:bounds.b, leftRange, minT, maxT};
}
