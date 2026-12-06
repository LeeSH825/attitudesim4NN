"use strict";

window.DisturbanceOverlay = (() => {
  const charts = new WeakMap();
  const sensors = {gyro: "자이로", mag: "자력계"};

  function attach(canvas) {
    const tooltip = document.createElement("span");
    tooltip.className = "dist-band-tooltip";
    tooltip.setAttribute("role", "tooltip");
    tooltip.hidden = true;
    canvas.after(tooltip);
    const state = {bands: [], tooltip, pointer: null};
    charts.set(canvas, state);
    state.refresh = () => {
      const event = state.pointer;
      if (!event) { tooltip.hidden = true; return; }
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left) * canvas.clientWidth / rect.width;
      const y = (event.clientY - rect.top) * canvas.clientHeight / rect.height;
      const active = state.bands.filter(b => x >= b.left && x <= b.right && y >= b.top && y <= b.bottom);
      tooltip.hidden = !active.length;
      if (!active.length) return;
      tooltip.textContent = active.map(b => b.text).join("\n");
      tooltip.style.left = Math.max(0, Math.min(innerWidth - tooltip.offsetWidth - 4, event.clientX + 12)) + "px";
      tooltip.style.top = Math.max(0, Math.min(innerHeight - tooltip.offsetHeight - 4, event.clientY + 15)) + "px";
    };
    canvas.addEventListener("pointermove", event => { state.pointer = event; state.refresh(); });
    canvas.addEventListener("pointerleave", () => { state.pointer = null; tooltip.hidden = true; });
    return state;
  }

  function draw(canvas, bounds, disturbances = [], passes = []) {
    const state = charts.get(canvas) || attach(canvas);
    state.bands = [];
    state.tooltip.hidden = true;
    if (!bounds || bounds.maxT <= bounds.minT || !(disturbances.length || passes.length)) return;
    const {left, right, top, bottom, minT, maxT} = bounds;
    const x = t => left + (right - left) * (t - minT) / (maxT - minT);
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    for (const pass of passes) {
      const a = x(Math.max(minT, pass.start_s)), b = x(Math.min(maxT, pass.end_s));
      if (a >= b) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(a, top, b - a, bottom - top);
      ctx.clip();
      ctx.strokeStyle = "rgba(92, 127, 154, .4)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let p = a - (bottom - top); p < b; p += 9) {
        ctx.moveTo(p, bottom);
        ctx.lineTo(p + bottom - top, top);
      }
      ctx.stroke();
      ctx.restore();
    }
    for (const event of disturbances) {
      if (event.end_s < minT || event.start_s > maxT) continue;
      const a = Math.min(right - 2, x(Math.max(minT, event.start_s)));
      const b = Math.max(a + 2, x(Math.min(maxT, event.end_s)));
      ctx.fillStyle = "rgba(217, 52, 65, .23)";
      ctx.fillRect(a, top, b - a, bottom - top);
      const text = [event.label, sensors[event.sensor], event.profile, event.size,
        `${event.start_s}–${event.end_s} s`].filter(Boolean).join(" · ");
      state.bands.push({left:a, right:b, top, bottom, text});
    }
    ctx.restore();
    state.refresh();
  }

  return {draw};
})();
