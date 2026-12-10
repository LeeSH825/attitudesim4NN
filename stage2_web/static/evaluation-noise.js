"use strict";
window.EvaluationNoise = (() => {
  function mount(host, {onChange} = {}) {
    host.replaceChildren();
    const fields = {};
    for (const [sensor, title, unit] of [["gyro", "자이로", "rad/s"], ["mag", "자력계", "µT"]]) {
      const label = document.createElement("label"), select = document.createElement("select");
      label.className = "field";
      select.setAttribute("aria-label", "원시 입력 MEKF · " + title + " 잡음 (" + unit + ")");
      label.append(document.createTextNode("원시 입력 MEKF · " + title + " 잡음 (" + unit + ")"), select);
      select.add(new Option("선택하세요", ""));
      select.add(new Option("데이터셋 값", "dataset")); select.add(new Option("직접 입력", "manual"));
      const input = document.createElement("input"), hint = document.createElement("small");
      input.type = "number"; input.step = "any"; input.setAttribute("aria-label", title + " 표준편차 (" + unit + ")");
      input.hidden = true; hint.hidden = true; hint.className = "hint";
      select.onchange = () => {
        input.hidden = hint.hidden = select.value !== "manual";
        onChange?.();
      };
      input.oninput = () => onChange?.();
      fields[sensor] = {select, input, hint};
      host.append(label, input, hint);
    }
    function read() {
      const result = {};
      for (const [key, {select, input}] of Object.entries(fields)) {
        if (select.value === "dataset") result[key] = {mode: "dataset"};
        else if (select.value === "manual" && Number.isFinite(input.valueAsNumber) && input.valueAsNumber > 0)
          result[key] = {mode: "manual", value: input.valueAsNumber};
        else return null;
      }
      return result;
    }
    return {read, valid: () => read() !== null,
      manual: () => Object.values(fields).some(f => f.select.value === "manual"),
      hints({references = []} = {}) {
        for (const [key, {hint}] of Object.entries(fields)) {
          const unit = key === "mag" ? "µT" : "rad/s";
          hint.textContent = references.length ? "보정 전 TRAIN RMS: " + references.map(row => {
            const value = row[key === "mag" ? "mag_uT" : "gyro_rad_s"];
            return row.label + " " + (key === "mag" ? value.toFixed(4) : value.toPrecision(4)) + " " + unit;
          }).join(" · ") : "보정 전 TRAIN RMS를 제공할 창이 없습니다.";
        }
      },
      reset() {
        for (const {select, input, hint} of Object.values(fields)) {
          select.value = input.value = hint.textContent = ""; input.hidden = hint.hidden = true;
        }
      }};
  }
  return {mount};
})();
