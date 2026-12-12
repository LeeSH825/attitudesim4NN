window.GracefoData = (() => {
  function markup(info) {
    if (!info) return "";
    if (info.members) return info.members.map(markup).join("");
    const rows = [
      ["자료", [info.data_kind, info.satellite].join(" · ")],
      ["자세 기준", info.reference], ["자기장 모델", info.field_model],
      ["자이로", `공칭 ${info.gyro_nominal_hz} Hz · 창 앞 이력 ${info.gyro_history_s} s`],
      ["도착 시각", `${info.gyro_arrival} · 관측 시각까지 도착한 값으로 전파하고 늦은 값은 도착 뒤 정산합니다.`],
    ];
    for (const [profile, noise] of Object.entries(info.profile_sigmas || {})) {
      rows.push(["센서 프로파일", profile], ["필터 잡음 σ", noise.gyro_rad_s == null || noise.mag_uT == null
        ? "미정" : `자이로 ${noise.gyro_rad_s} rad/s · 자력계 ${noise.mag_uT} µT`], ["자이로 σ 출처", noise.gyro_source], ["자력계 σ 출처", noise.mag_source]);
    }
    for (const record of info.test_openings || []) rows.push(["TEST 개봉 기록",
      `이 묶음의 TEST는 이미 열렸습니다 (${record.opened_at}, ${record.run_id})`, record]);
    if (info.data_kind === "합성") rows.push(["원본 실측 묶음 SHA-256", info.source_manifest_sha256],
      ["시드", info.seed], ["실현", info.realization], ["온도·태양전지·히터 항", info.temperature_terms_status]);
    return '<dl class="fw-settings-list">' + rows.filter(([,v]) => v != null).map(([k,v,opening]) =>
      `<div><dt>${esc(k)}</dt><dd>${esc(String(v))}${opening ? " · " + window.ModelEvaluation.evaluator(opening).outerHTML : ""}${opening?.arrays ? " · " + window.ModelEvaluation.arraysControl(opening).outerHTML : ""}</dd></div>`).join("") + "</dl>";
  }

  const noiseRms = {
    GF1: ["0.0362 / 0.0434 / 0.0145", "0.1211 / 0.3847 / 0.1260", "0.3305 / 0.6877 / 0.1555"],
    GF2: ["0.0379 / 0.0462 / 0.0156", "0.4128 / 0.2069 / 0.1506", "1.3972 / 0.4326 / 0.2284"],
  };
  function noiseHint(satellite) {
    if (!noiseRms[satellite]) return "";
    const inputs = ["보정 후(오프셋 + 3×3 + 토커 6개)", "오프셋만 보정", "보정 안 함"];
    return `<table><caption>${satellite} 자력계 R 참고 · TRAIN 축별 RMS (µT, x / y / z)</caption>
      <thead><tr><th>입력</th><th>축별 RMS</th></tr></thead><tbody>` + inputs.map((name,i) =>
      `<tr><th scope="row">${name}</th><td>${noiseRms[satellite][i]}</td></tr>`).join("") + "</tbody></table>";
  }
  return {markup, noiseHint};
})();
