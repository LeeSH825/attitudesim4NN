"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require(process.argv[2]);
// 자력계 배율 설정 입력란의 처음 값과 이름(srcs/training/options.py MAG_GATE_SETTINGS).
const gateDefaults = {mag_gate_min_disturbance_uT:2, mag_gate_quantile:0.99, mag_gate_change_floor:0.5, mag_gate_alpha:0.3,
  mag_gate_gamma_uT_s:0.05, mag_gate_t_max_s:180, mag_gate_lr:0.01, mag_gate_steps_per_cycle:100, mag_gate_max_cycles:60,
  mag_gate_patience:5};
const gateSettingLabels = ["교란으로 볼 크기 기준 (µT)", "척도를 잴 때의 분위", "변화 척도 하한 (크기 척도의 배수)",
  "기준 벡터가 측정값을 따라가는 속도 α", "배율이 닫혀 있는 동안 허용 오차가 커지는 속도 γ (µT/s)",
  "기준 벡터를 다시 잡는 최대 시간 T_max (s)", "배율 사전학습 학습률", "배율 사전학습 한 번의 갱신 횟수",
  "배율 사전학습 최대 번 수", "연속으로 나아지지 않으면 멈출 번 수"];

async function test(page, mode = "options", staticDir = "../stage2_web/static") {
  const old = {kind:"sensor", id:"saved", profile:"p", checkpoint_sha256:"b".repeat(64), selected_step:1,
    options:{seed:99, gyro_nn:"affine", mag_nn:"direction"}};
  const source = {kind:"collection", id:"source", label:"묶음", window_s:3600, profiles:["p", "clean"], mag_gate_no_disturbance_profiles:["clean"],
    train_windows:8, validation_windows:4, test_windows:1, pretrained:[old]};
  const remoteAsset = "d".repeat(64), remoteSource = "collection:asset:" + remoteAsset;
  const methods = ["c2","c3","c4","c5","c6","c7"].map(id => ({id, label:id}));
  const remote = {node_id:"peer", label:"원격", display_no:2, state:"online", permissions:["execute"],
    compatible:true, capabilities:{protocol_version:1, job_kinds:["train_group","train_single","evaluate_valid","evaluate_model","evaluate_test"], slots:{train:{used:0,total:1}}, cpu_count:16}};
  const expanded = [], jobs = [], singles = [], postedGroups = [];
  const failedRun = {status:"failed", error:"torch_dll_failed · OSError · exit_1", worker_log:"worker.log"};
  const peerJob = {job_id:"e".repeat(32), kind:"train_group", issuer_node_id:"self", target_node_id:"peer",
    spec:{params:{name:"공유 센서 비교", methods:["c5"], training:{filter_variants:[
      {}, {feature_sources:["hidden","oracle_vector"], feature_control:"batch_roll", feature_norm:"spread", injection:"attention"}]}}},
    request_sha256:"f".repeat(64), status:"failed", current_attempt:1, events:[],
    attempts:[{number:1, attempt_id:"1".repeat(32), node_id:"peer", fence:1, state:"failed", reason:"unsupported_spec"}]};
  let groupDone = false, evaluation;
  const modelAssets = [], resultAssets = [], localEvaluations = [];
  const gyroRequests = [], gyroView = {gyro_nn:"brossard", matrix:[[1.012345678, 0.02, 0], [0, 0.99, 0], [0, 0, 1]],
    test:{state:"complete", id:"heldout", windows:2, arrays:{state:"local"},
      mean_abs_deg_s:{matrix:[0.1, 0.2, 0.3], nn:[0.01, 0.02, 0.03], observations:4},
      window_list:[{member:0, index:0, window_id:12}, {member:0, index:1, window_id:18}]}};
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", async route => {
    const req = route.request(), url = new URL(req.url()).pathname;
    const payload = req.postDataJSON();
    let data;
    if (url === "/") return route.fulfill({contentType:"text/html",
      body:'<div id="fw-training"></div><div id="filter-training-groups"></div><div id="cluster-nodes"></div>'});
    if (url.endsWith("/test-evaluation")) {
      if (payload) localEvaluations.push(payload);
      data = {checkpoint_sha256:"b".repeat(64), state:payload ? "complete" : "missing",
        split:"TEST", windows:2, rms_deg:1.25, id:"heldout"};
    } else if (url === "/api/stage9/evaluations" && payload) {
      localEvaluations.push(payload); data = {id:"evaluated", status:"running"};
    } else if (url === "/api/stage9") data = {sources:[source], jobs:[], cpu_count:6};
    else if (url === "/api/stage9/options") data = {defaults:{
      start:null, gyro_nn:"legacy", mag_nn:"legacy", mag_disturbance_loss:"include", seed:11,
      feature_sources:null, feature_control:"none", feature_norm:"legacy", injection:"film"}};
    else if (url === "/api/stage9/sources") data = {sources:[source], cpu_count:6};
    else if (url === "/api/stage9/source") data = source;
    else if (url === "/api/stage9/jobs" && payload) {
      singles.push(payload); data = {id:"single", name:"학습", status:"done", request:payload};
    } else if (url === "/api/stage9/jobs/single") data = {id:"single", name:"학습", status:"done", request:singles.at(-1), evaluation,
      ...(singles.length === 1 ? failedRun : {}), ...(evaluation?.fallback_windows != null ? {run_id:"web_stage9/trusted"} : {})};
    else if (url.endsWith("/evaluation-window")) {
      const index = Number(new URL(req.url()).searchParams.get("index"));
      const windows = [{id:12, start_s:60, fallback_all:false}, {id:18, start_s:90, fallback_all:true}];
      const pre = Array(windows[index].start_s).fill(null);
      data = {windows, fallback_windows:1, error_deg:[...pre, 1, 2], q_wxyz:[...pre, [1,0,0,0], [1,0,0,0]]};
    }
    else if (url.endsWith("/gyro-correction")) {
      const index = new URL(req.url()).searchParams.get("window");
      gyroRequests.push(index);
      data = index === null ? gyroView : {run_id:"web_stage9/brossard", window:gyroView.test.window_list[Number(index)], time_s:[1, 2, 3],
        matrix_deg_s:[[0.1, 0.2, 0.3], [null, null, null], [0.1, -0.2, 0.3]], nn_deg_s:[[0.01, 0.02, 0.03], [null, null, null], [-0.01, 0.02, 0.03]]};
    }
    else if (url === "/api/stage9/groups" && !payload) data = {methods, groups:[]};
    else if (url === "/api/stage9/groups/expand") {
      expanded.push(payload);
      const seeds = Array.isArray(payload.seed) ? payload.seed : [payload.seed ?? 11];
      const starts = Array.isArray(payload.start) ? payload.start : [payload.start];
      const groups = seeds.flatMap((seed, i) => starts.map((start, j) => {
        const request_id = String(i * starts.length + j + 1).repeat(32), name = "묶음 · 시드 " + seed;
        const method_counts = Object.fromEntries(payload.methods.filter(method => method !== "c2")
          .map(method => [method, ["c5","c7"].includes(method) ? (payload.filter_variants?.length ?? 1) : 1]));
        const filter_count = Object.values(method_counts).reduce((a, b) => a + b, 0);
        const entry = {...payload, start, request_id, name};
        const plannedMethods = [...payload.methods];
        if (!plannedMethods.includes("c2") && plannedMethods.some(m => m !== "c3")) plannedMethods.unshift("c2");
        const jobs = plannedMethods.flatMap(method => Array.from({length:method_counts[method] ?? 1}, () => ({
          method, dependency_only:!payload.methods.includes(method),
          start:["c4","c5"].includes(method) ? start : "raw60", gyro_nn:method === "c3" ? "legacy" : payload.gyro_nn ?? "legacy"
        })));
        if (seed === 11) delete entry.seed;
        else entry.seed = seed;
        return {request_id, name, options:seed === 11 ? {} : {seed}, filter_count, method_counts, jobs, payload:entry};
      }));
      data = {count:groups.length, groups};
    } else if (url === "/api/stage9/groups" && payload) {
      postedGroups.push(payload);
      data = Array.isArray(payload.seed) ? {count:2, groups:[{id:"one"},{id:"two"}]} : {id:"one"};
    } else if (url === "/api/stage9/groups/view") {
      const variant = {feature_sources:["oracle_vector"], feature_control:"batch_roll", injection:"shift"};
      data = {id:"view", name:"공유 센서", methods:["c4","c5"], source, profile:"p", filter_variants:[{}, variant], jobs:[
        {method:"c2", request:{}, status:"done"}, {method:"c4", request:{}, status:"done"},
        {method:"c5", request:{features:true}, status:"done"},
        {method:"c5", request:{features:true, ...variant}, ...(groupDone ? {status:"done"} : failedRun)}]};
    } else if (url === "/api/cluster/status") data = {network:true, enabled:true, session:true, node_id:"self", evaluation_version:1};
    else if (url === "/api/cluster/nodes") data = {nodes:[remote, {...remote, node_id:"peer2",label:"다른 노드"}, {...remote, node_id:"self",label:"이 PC"}, {...remote, node_id:"older", capabilities:{...remote.capabilities, job_kinds:["train_group","train_single","evaluate_test"]}}]};
    else if (url === "/api/cluster/catalog") data = {assets:[...modelAssets,
      ...[["self","source","a".repeat(64),"8"],["peer","peer-source",remoteAsset,"9"]].map(([origin,local,asset,id]) =>
        ({kind:"test_windows", asset_id:id.repeat(64), bytes:1, replicas:[],
          aliases:[{origin_node_id:origin, local_id:local, display_name:"TEST 창", summary:{source_asset_id:asset}}]})),
      {kind:"collection", asset_id:"a".repeat(64), bytes:1, usable_for_training:true, replicas:[],
        aliases:[{origin_node_id:"self", local_id:"source", display_name:"묶음"}]},
      {kind:"collection", asset_id:remoteAsset, bytes:1, usable_for_training:true, replicas:[],
        aliases:[{origin_node_id:"peer", local_id:"peer-source", display_name:"다른 묶음", usable_for_training:true,
          summary:{profiles:["p", "clean"], mag_gate_no_disturbance_profiles:["clean"],
            train_windows:9, validation_windows:4, test_windows:1, window_s:3600}}]}]};
    else if (url === "/api/cluster/session") data = {csrf:"test"};
    else if (url === "/api/cluster/execution") data = {state:"open", submissions:[], inbox:[]};
    else if (url === "/api/cluster/jobs" && !payload) data = {jobs:[peerJob]};
    else if (url === "/api/cluster/jobs/" + peerJob.job_id) data = peerJob;
    else if (url === "/api/cluster/jobs/" + peerJob.job_id + "/result") data = {job:peerJob, assets:resultAssets};
    else if (url === "/api/cluster/jobs" && payload) {
      jobs.push(payload); data = {job_id:"remote" + jobs.length};
    } else return route.fulfill({status:404, json:{error:url}});
    return route.fulfill({json:data});
  });
  await page.goto("http://127.0.0.1/");
  await page.evaluate(() => {
    window.get = id => document.getElementById(id);
    window.esc = text => String(text);
    window.api = async (url, opts) => {
      const response = await fetch(url, opts);
      if (!response.ok) throw new Error(url);
      return response.json();
    };
    window.ClusterNodes = {initialStatus: Promise.resolve({enabled:true})};
    window.ClusterHelp = {mark(node, key) { node.dataset.helpKey = key; return node; },
      reading:() => false, refreshContents:(node, content) => node.replaceChildren(content)};
  });
  if (mode !== "base" && mode !== "original") for (const file of ["model-evaluation.js", "visuals.js", "training-curves.js"])
    await page.addScriptTag({path:path.resolve(__dirname, staticDir, file)});
  if (mode === "current") await page.addScriptTag({path:path.resolve(__dirname, staticDir, "gyro-correction.js")});
  for (const file of ["stage9-training.js", "cluster-placement.js", "filter-training-groups.js", "cluster-jobs.js"]) {
    await page.addScriptTag({path:path.resolve(__dirname, staticDir, file)});
  }
  await page.evaluate(() => Stage9Training.mount(get("fw-training"), {getSource:() => ({collection_id:"source"})}));
  const form = page.locator(".s9-form");
  const input = name => form.locator('[name="' + name + '"]');
  const localDialog = page.getByRole("dialog", {name:"학습 요청 확인"});
  const submitLocal = async (button, path, check) => {
    await button.click();
    await localDialog.waitFor();
    if (check) await check(localDialog);
    await Promise.all([page.waitForResponse(r => new URL(r.url()).pathname === path && r.request().method() === "POST"),
      localDialog.getByRole("button", {name:"학습 시작"}).click()]);
  };
  const sendSingle = async check => {
    if (mode === "base" || mode === "original") await form.locator("[type=submit]").click();
    else await submitLocal(form.locator("[type=submit]"), "/api/stage9/jobs", check);
    await page.waitForFunction(() => !document.querySelector(".s9-form [type=submit]").disabled);
  };
  // Submit an unchanged raw-input model in both historical and current forms.
  if (["current", "original", "historical"].includes(mode)) {
    const historical = mode !== "current";
    await page.evaluate(() => crypto.getRandomValues = bytes => bytes.fill(42));
    if (!historical) {
      // 처음값: CPU 스레드는 이 PC의 논리 CPU 수(서버 cpu_count), 창 캐시는 2048 MiB.
      await page.waitForFunction(() => document.querySelector('.s9-form [name="threads"]').value === "6");
      assert.equal(await input("cache_mib").inputValue(), "2048");
      // 원시 입력 Split은 보정값 60초 대신 원시 60초로 시작하고, 다른 기법으로 돌아가면 보정값 60초로 돌아온다.
      await input("mode").selectOption("frozen");
      await page.waitForFunction(() => document.querySelector('.s9-form [name="start"]').value === "calibrated60");
      await input("mode").selectOption("raw");
      assert.equal(await input("start").inputValue(), "raw60");
      await input("mode").selectOption("frozen");
      assert.equal(await input("start").inputValue(), "calibrated60");
      // 예전 화면과 같은 입력으로 비교하도록 예전 처음값을 직접 적는다.
      await input("threads").fill("1");
      await input("cache_mib").fill("1024");
    }
    await input("mode").selectOption("raw");
    const start = input("start");
    if (await start.count()) await start.selectOption("raw60");
    const legacyEvaluation = input("evaluate_valid");
    if (historical && await legacyEvaluation.count()) await legacyEvaluation.uncheck();
    if (!historical) {
      assert.equal(await legacyEvaluation.count(), 0);
      assert.deepEqual(await input("mode").locator("option").evaluateAll(items => items.map(o => o.value).sort()), ["frozen","raw","sensor"]);
      assert.match(await form.innerText(), /TEST 전체/);
    }
    const single = page.waitForRequest(req => req.url().endsWith("/api/stage9/jobs") && req.method() === "POST");
    await sendSingle();
    const singleBody = (await single).postData();
    await page.evaluate(() => FilterTrainingGroups.open("collection","source"));
    await page.locator("#ft-none").click();
    await page.locator('#ft-methods [value="c3"]').check();
    if (!historical) {
      // C3만 고르고 보정값 60초가 선택돼 있어도 제출할 수 있고, C3는 원시 60초로 시작한다고 알린다.
      assert(await page.locator('#ft-start-options [value="calibrated60"]').isChecked());
      assert.match(await page.locator("#ft-plan").innerText(), /원시 60초로 시작/);
      assert(await page.locator("#ft-start").isEnabled());
    }
    const selectedStarts = page.locator('#ft-start-options input:checked:not([value="raw60"])');
    while (await selectedStarts.count()) await selectedStarts.first().uncheck();
    const rawStart = page.locator('#ft-start-options [value="raw60"]');
    if (await rawStart.count()) await rawStart.check();
    // 예전 화면과 같은 입력으로 비교하도록 시드 하나를 직접 적는다(지금 처음값은 11, 12, 13).
    if (!historical) {
      assert.equal(await page.locator("#ft-seed").inputValue(), "11, 12, 13");
      await page.locator("#ft-seed").fill("11");
      assert.equal(await page.locator("#ft-threads").inputValue(), "6");
      assert.equal(await page.locator("#ft-cache_mib").inputValue(), "2048");
      await page.locator("#ft-threads").locator("xpath=ancestor::details").evaluate(box => { box.open = true; });
      await page.locator("#ft-threads").fill("1");
      await page.locator("#ft-cache_mib").fill("1024");
    }
    const previous = page.locator("#ft-evaluate");
    if (historical && await previous.count()) await previous.uncheck();
    if (!historical) {
      assert.equal(await previous.count(), 0);
      assert.deepEqual(await page.locator("#ft-methods input").evaluateAll(items => items.map(o => o.value)), ["c2","c3","c4"]);
    }
    const group = page.waitForRequest(req => req.url().endsWith("/api/stage9/groups") && req.method() === "POST");
    if (mode === "original") await page.locator("#ft-start").click();
    else await submitLocal(page.locator("#ft-start"), "/api/stage9/groups");
    const groupBody = (await group).postData();
    if (!historical && !process.argv[4]) {
      const trusted = input("start").locator('[value="trusted60"]');
      assert(await trusted.isDisabled());
      assert(await input("mag_gate").isDisabled());
      await input("mode").selectOption("frozen");
      assert(await trusted.isEnabled());
      assert(await input("pretrained").isHidden() && await input("pretrained").isDisabled());
      await input("start").selectOption("trusted60");
      await sendSingle();
      assert.equal(singles.at(-1).start, "trusted60");
      assert(!Object.hasOwn(singles.at(-1), "pretrained_sha256"));
      const count = singles.length;
      await input("start").selectOption("raw60");
      await form.locator("[type=submit]").click();
      await localDialog.getByRole("button", {name:"취소"}).click();
      assert.equal(singles.length, count);
      const gateBox = form.locator("[data-gate-settings]");
      // 처음값은 꼴 3 · 방법 B이고, 교란 초가 없는 자료에서는 직접 고르기 전까지 «없음»으로 바뀐다.
      assert.equal(await input("mag_gate").inputValue(), "mlp");
      assert(await gateBox.isVisible());
      assert.equal(singles.at(-1).mag_gate, "mlp");
      await input("profile").selectOption("clean");
      assert.equal(await input("mag_gate").inputValue(), "none");
      assert(await gateBox.isHidden());
      await input("profile").selectOption("p");
      assert.equal(await input("mag_gate").inputValue(), "mlp");
      await input("mag_gate").selectOption("mlp");
      await input("profile").selectOption("clean");
      assert(await form.locator("[type=submit]").isDisabled());
      assert.match(await form.locator('[data-role="gate-note"]').innerText(), /교란 초가 없어/);
      await input("profile").selectOption("p");
      assert(await gateBox.isVisible());
      assert.deepEqual(await gateBox.locator("input").evaluateAll(items => items.map(o => [o.name, o.valueAsNumber])),
        Object.entries(gateDefaults));
      assert.deepEqual(await gateBox.locator("label span").evaluateAll(items => items.map(o => o.textContent)), gateSettingLabels);
      for (const [name, bad, message] of [["mag_gate_alpha", "1.5", "기준 벡터가 측정값을 따라가는 속도 α 값은 0 이상 1 이하인 수여야 합니다."],
          ["mag_gate_patience", "2.5", "연속으로 나아지지 않으면 멈출 번 수 값은 1 이상의 정수여야 합니다."],
          ["mag_gate_min_disturbance_uT", "0", "교란으로 볼 크기 기준 (µT) 값은 0보다 큰 수여야 합니다."]]) {
        const before = await input(name).inputValue();
        await input(name).fill(bad);
        assert(await form.locator("[type=submit]").isDisabled());
        assert.match(await form.locator('[data-role="gate-note"]').innerText(), new RegExp(message.replace(/[()]/g, "\\$&")));
        await input(name).fill(before);
      }
      await input("mag_gate_alpha").fill("0.2");
      await input("mag_gate_patience").fill("3");
      await sendSingle();
      assert.deepEqual([singles.at(-1).mag_gate, singles.at(-1).mag_gate_training, singles.at(-1).start],
        ["mlp", "frozen", "raw60"]);
      assert.deepEqual(Object.fromEntries(Object.keys(gateDefaults).map(k => [k, singles.at(-1)[k]])),
        {...gateDefaults, mag_gate_alpha:0.2, mag_gate_patience:3});
      await input("mag_gate").selectOption("none");
      assert(await gateBox.isHidden());
      await input("start").selectOption("calibrated60");
      assert.equal(await input("gyro_nn").inputValue(), "brossard");
      assert.deepEqual(await input("gyro_nn").locator("option").evaluateAll(items => items.map(o => [o.value, o.textContent])),
        [["brossard", "행렬 학습 + CNN (Brossard, 상한 없음)"], ["legacy_uncapped", "잔차 CNN (상한 없음)"]]);
      assert.equal(await form.locator('[data-role="uncapped-note"]').innerText(),
        "행렬 학습 + CNN (Brossard, 상한 없음)은 보정량·불확실도(calibrator) 특징과 함께 쓸 수 없습니다.");
      assert.equal(await input("mag_nn").inputValue(), "legacy");
      await input("seed").fill("2147483648");
      assert(await form.locator("[type=submit]").isDisabled());
      await input("seed").fill("12");
      const scales = form.locator("[data-scales] input");
      await scales.nth(2).fill("3");
      await scales.last().fill("0.25");
      await sendSingle();
      assert.deepEqual(singles.at(-1).gyro_cnn_scale_deg_s, [1, 2, 3]);
      assert.equal(singles.at(-1).attitude_scale_deg, 0.25);
      assert.equal(singles.at(-1).gyro_nn, "brossard");
      assert.equal(singles.at(-1).seed, 12);
      assert(!Object.keys(singles.at(-1)).some(k => k.startsWith("mag_gate")));

      await page.evaluate(() => FilterTrainingGroups.open("collection","source"));
      await page.locator("#ft-none").click();
      await page.locator('#ft-methods [value="c4"]').check();
      const gyroBoxes = page.locator("#ft-gyro_nn input");
      assert.deepEqual(await gyroBoxes.evaluateAll(items => items.map(o => [o.value, o.checked, o.disabled])),
        [["brossard", true, false], ["legacy_uncapped", false, false]]);
      assert.deepEqual(await page.locator("#ft-gyro_nn label").evaluateAll(items => items.map(o => o.textContent.trim())),
        ["행렬 학습 + CNN (Brossard, 상한 없음)", "잔차 CNN (상한 없음)"]);
      assert.equal(await page.locator("#ft-uncapped-note").innerText(),
        "행렬 학습 + CNN (Brossard, 상한 없음)은 보정량·불확실도(calibrator) 특징과 함께 쓸 수 없습니다.");
      // CPU 스레드 처음값은 실행 위치로 고른 PC를 따른다: 이 PC 6, 원격 노드 16.
      assert.equal(await page.locator("#ft-threads").inputValue(), "6");
      await page.locator('#ft-form [name="cluster_target"]').selectOption("peer");
      assert.equal(await page.locator("#ft-threads").inputValue(), "16");
      await page.locator("#ft-source").selectOption(remoteSource);
      const gate = page.locator("#ft-form [name=mag_gate]");
      const groupGateBox = page.locator("#ft-form [data-gate-settings]");
      assert.equal(await gate.inputValue(), "mlp");
      assert(await groupGateBox.isVisible());
      assert.equal(await page.locator("#ft-seed").inputValue(), "11, 12, 13");
      assert.equal(await page.locator("#ft-pretrain_updates").inputValue(), "1500");
      await gate.selectOption("log_linear");
      await page.locator("#ft-profile").selectOption("clean");
      assert(await page.locator("#ft-start").isDisabled());
      await page.locator("#ft-profile").selectOption("p");
      assert(await groupGateBox.isVisible());
      assert.deepEqual(await groupGateBox.locator("input").evaluateAll(items => items.map(o => [o.name, o.valueAsNumber])),
        Object.entries(gateDefaults));
      const quantile = page.locator("#ft-form [name=mag_gate_quantile]");
      await quantile.fill("0");
      assert(await page.locator("#ft-start").isDisabled());
      assert.match(await page.locator("#ft-form [data-role=gate-note]").innerText(), /척도를 잴 때의 분위 값은 0보다 크고 1 이하인 수여야 합니다/);
      await quantile.fill("0.99");
      await page.locator("#ft-form [name=mag_gate_t_max_s]").fill("120");
      await page.locator("#ft-seed").fill("12, 13");
      await page.locator("#ft-start").click();
      const dialog = page.locator("dialog[open]");
      await dialog.waitFor();
      const confirmation = await dialog.innerText();
      for (const label of ["시드 12", "시드 13", "C2", "C4", "꼴 1"]) assert(confirmation.includes(label));
      assert.equal(jobs.length, 0);
      await dialog.getByRole("button", {name:"취소"}).click();
      assert.equal(jobs.length, 0);
      await page.locator("#ft-start").click();
      await dialog.locator('[data-help-key="confirm-submit"]').click();
      await page.waitForFunction(() => location.hash.startsWith("#cluster/jobs/"));
      assert.deepEqual(jobs.map(j => j.params.seed), [12, 13]);
      for (const job of jobs) {
        assert.equal(job.target_node_id, "peer");
        assert.equal(job.params.source.asset_id, remoteAsset);
        assert.equal(job.params.mag_gate, "log_linear");
        assert.equal(job.params.mag_gate_training, "frozen");
        assert.deepEqual(Object.fromEntries(Object.keys(gateDefaults).map(k => [k, job.params[k]])),
          {...gateDefaults, mag_gate_t_max_s:120});
        assert.equal(job.params.gyro_nn, "brossard");
        assert(!Object.hasOwn(job.params, "evaluate_valid"));
      }
      await savedGroupHistory();
      await page.evaluate(() => {
        const holder = document.createElement("section");
        holder.id = "saved-test-model";
        document.body.append(holder);
        ModelEvaluation.actions(holder, [ModelEvaluation.forJob({status:"done", run_id:"web_stage9/" + "a".repeat(32), name:"저장 모델"})]);
      });
      const heldout = page.locator("#saved-test-model");
      await heldout.getByRole("button", {name:"TEST 전체 평가"}).click();
      await heldout.getByRole("link", {name:"TEST 결과 열기"}).waitFor();
      assert.match(await heldout.innerText(), /TEST 전체 2창.*1.2500°/);
      assert.deepEqual(localEvaluations, [{checkpoint_sha256:"b".repeat(64)}]);
      // 학습 기록의 자이로 보정량 칸: 학습된 I + C̃, TEST 평균 크기와 창별 X·Y·Z 시간 그래프.
      const firstWindow = page.waitForResponse(r => r.url().endsWith("/gyro-correction?window=0"));
      await page.evaluate(() => {
        const holder = document.createElement("div");
        holder.id = "gyro-correction-test";
        document.body.append(holder);
        GyroCorrection.show(holder, "web_stage9/brossard");
      });
      await firstWindow;
      const fold = page.locator('#gyro-correction-test [data-role="gyro-correction"]');
      assert.equal(await fold.locator("summary").innerText(), "자이로 보정량 (행렬 / NN)");
      await fold.locator("summary").click();
      const tables = fold.locator("table");
      assert.match(await tables.nth(0).innerText(), /학습된 행렬 I \+ C̃[\s\S]*X\s+1\.012346\s+0\.020000\s+0\.000000/);
      assert.match(await tables.nth(1).innerText(),
        /TEST 2창 평균 크기 \(°\/s\)[\s\S]*행렬 보정량 C̃·원시\s+0\.1\s+0\.2\s+0\.3\s+NN 보정량 σ·CNN\s+0\.01\s+0\.02\s+0\.03/);
      const windowSelect = fold.locator('[name="gyro-correction-window"]');
      assert.deepEqual(await windowSelect.locator("option").allTextContents(), ["창 12", "창 18"]);
      assert.deepEqual(await fold.locator("canvas").evaluateAll(items => items.map(c => c.getAttribute("aria-label"))),
        ["X축 행렬·NN 보정량 시간 그래프", "Y축 행렬·NN 보정량 시간 그래프", "Z축 행렬·NN 보정량 시간 그래프"]);
      await page.waitForFunction(() => document.querySelector("#gyro-correction-test canvas").width > 0);
      const secondWindow = page.waitForResponse(r => r.url().endsWith("/gyro-correction?window=1"));
      await windowSelect.selectOption("1");
      await secondWindow;
      assert.deepEqual(gyroRequests, [null, "0", "1"]);
    }
    assert.deepEqual(errors, []);
    return [singleBody, groupBody];
  }
  if (mode !== "options") {
    const legacy = mode === "base";
    const enabled = mode === "on";
    await page.evaluate(() => crypto.getRandomValues = bytes => bytes.fill(42));
    const toggle = form.getByLabel("학습이 끝나면 VALID 전체 평가");
    if (!legacy) {
      await input("start").selectOption("raw60");
      assert(await toggle.isChecked());
      if (!enabled) await toggle.uncheck();
    }
    const result = [];
    for (const [where, click] of [["/api/stage9/jobs", sendSingle], ["/api/stage9/groups", async () => {
      await page.evaluate(() => FilterTrainingGroups.open("collection","source"));
      const groupToggle = page.locator("#ft-evaluate");
      if (!legacy) {
        await page.locator('#ft-start-options [value="raw60"]').check();
        assert(await groupToggle.isChecked());
        const older = page.locator('#ft-form [name="cluster_target"] option[value=older]');
        assert(await older.isDisabled());
        assert.match(await older.innerText(), /이 노드는 학습 뒤 평가를 지원하지 않습니다/);
        if (!enabled) { await groupToggle.uncheck(); assert(await older.isEnabled()); }
      }
      const button = page.locator("#ft-start");
      if (legacy) await button.click();
      else await submitLocal(button, "/api/stage9/groups");
    }]]) {
      const request = page.waitForRequest(r => new URL(r.url()).pathname === where && r.method() === "POST");
      await click(); result.push((await request).postData());
      if (enabled && where.endsWith("/jobs")) {
        for (const [record, expected] of [
          [{state:"running", done:1,total:3}, "평가 중 · VALID 1/3창"],
          [{state:"failed",error:"모델을 읽을 수 없습니다."}, "평가 실패: 모델을 읽을 수 없습니다."],
          [{state:"queued"}, "평가 대기"], [{state:"skipped"}, "평가 건너뜀"],
          [{state:"complete",split_rms_deg:1,mekf_rms_deg:2,windows:3,node_id:"시험 노드"}, "Split RMS 평균 1.0000° · 보정 MEKF RMS 평균 2.0000° · 창 3개 · 평가한 노드 시험 노드"]]) {
          evaluation = record; await sendSingle();
          await page.waitForFunction(s => document.querySelector('[data-role="progress"]').textContent.includes(s), expected);
        }
      }
    }
    if (enabled) {
      peerJob.spec.params.training.evaluate_valid = true;
      peerJob.spec.params.training.threads = 4;
      peerJob.attempts[0].result = {node_id:"peer", children:[{method:"c5", local_id:"one", status:"done",
        evaluation:{state:"complete", windows:4, split_rms_deg:3, mekf_rms_deg:2}}]};
      await page.addScriptTag({path:path.resolve(__dirname, staticDir, "cluster-results.js")});
      await page.evaluate(async id => {
        const controller = new AbortController();
        await ClusterResults.open(get("cluster-nodes"), id, controller.signal);
        controller.abort();
      }, peerJob.job_id);
      const summary = await page.locator("#cluster-nodes").innerText();
      assert.match(summary, /평가 완료 · Split RMS 평균 3\.0000° · 보정 MEKF RMS 평균 2\.0000° · 창 4개 · 평가한 노드 원격/);
      for (const [i, origin] of ["peer2", "peer", "peer2", "peer"].entries()) {
        const model = {kind:"training_result", asset_id:String(i + 1).repeat(64), local_id:"학습 " + (i + 1),
          aliases:[{kind:"training",origin_node_id:origin}], available:true, replicas:[], parts:[]};
        modelAssets.push(model); resultAssets.push(model);
      }
      const completed = {kind:"evaluation_result", asset_id:"5".repeat(64), local_id:"학습 4",
        dependencies:{training_result:"4".repeat(64)}, available:true, replicas:[], parts:[]};
      modelAssets.push(completed); resultAssets.push(completed);
      await page.evaluate(async id => {
        const controller = new AbortController();
        await ClusterResults.open(get("cluster-nodes"), id, controller.signal);
        controller.abort();
      }, peerJob.job_id);
      await page.getByRole("button", {name:"평가 안 된 모델 모두 평가"}).click();
      const dialog = page.getByRole("dialog", {name:"저장된 모델 평가"});
      await dialog.getByRole("heading", {name:"노드별 예상 실행 순서"}).waitFor();
      assert.deepEqual(await dialog.locator("select").evaluateAll(items => items.map(item => item.value)), ["peer2","peer","peer2"]);
      assert.deepEqual(await dialog.locator("ol").allTextContents(), ["학습 1학습 3","학습 2"]);
      assert.match(await dialog.innerText(), /다른 노드 · 2개/);
      assert(await dialog.locator("select").first().locator("option[value=older]").isDisabled());
      assert.equal(await dialog.getByLabel("CPU 스레드").inputValue(), "4");
      await dialog.getByLabel("CPU 스레드").fill("2");
      await dialog.getByRole("button", {name:"평가 제출"}).click();
      await dialog.getByText("평가 요청 확인 · 모델 3개").waitFor();
      assert.deepEqual(jobs.slice(-3).map(j => [j.kind,j.target_node_id,j.params]), ["peer2","peer","peer2"].map((target,i) =>
        ["evaluate_model",target,{model_asset_id:String(i+1).repeat(64),threads:2}]));
      await dialog.getByRole("button", {name:"닫기"}).click();
      await page.getByRole("button", {name:"VALID 전체 다시 평가"}).click();
      await dialog.getByRole("button", {name:"평가 제출"}).click();
      await dialog.getByText("평가 요청 확인 · 모델 1개").waitFor();
      assert.equal(jobs.at(-1).params.force, true);
      assert.equal(jobs.at(-1).params.threads, 4);
      await dialog.getByRole("button", {name:"닫기"}).click();
      await page.evaluate(() => {
        const holder = document.createElement("div"); document.body.append(holder);
        ModelEvaluation.actions(holder, [ModelEvaluation.forJob({status:"done", run_id:"web_stage9/" + "a".repeat(32), name:"로컬 모델", request:{threads:3}})]);
        holder.querySelector("button").click();
      });
      await dialog.getByRole("button", {name:"평가 제출"}).click();
      await dialog.getByText("평가 요청 확인 · 모델 1개").waitFor();
      assert.deepEqual(localEvaluations, [{run_id:"web_stage9/" + "a".repeat(32),threads:3}]);
      await dialog.getByRole("button", {name:"닫기"}).click();
      for (const budgets of [[2,4], [3,null], [null,null], [5,5]]) {
        await page.evaluate(values => {
          const holder = document.createElement("div"); document.body.append(holder);
          ModelEvaluation.actions(holder, values.map((threads, i) => ModelEvaluation.forJob({status:"done",
            run_id:"web_stage9/" + String(i).repeat(32), name:"모델 " + i, request:{threads}})), {bulk:true});
          holder.querySelector("button").click();
        }, budgets);
        await dialog.getByRole("heading", {name:"노드별 예상 실행 순서"}).waitFor();
        assert.equal(await dialog.getByLabel("CPU 스레드").inputValue(), budgets[0] === 5 ? "5" : "1");
        await dialog.getByRole("button", {name:"닫기"}).click();
      }
    }
    assert.deepEqual(errors, []); return result;
  }
  assert(await input("evaluate_valid").isChecked());
  const trusted = input("start").locator('option[value="trusted60"]');
  assert.equal(await trusted.innerText(), "믿을 초 60개 시작");
  assert(await trusted.isDisabled());
  assert.match(await form.innerText(), /믿을 초 60개 시작은 보정 NN을 고정한 학습에서만/);
  const gate = input("mag_gate"), gateMethod = input("mag_gate_training");
  assert.deepEqual(await gate.locator("option").allTextContents(), ["없음", "꼴 1 (로그 선형)", "꼴 2 (제곱 선형)", "꼴 3 (작은 NN)"]);
  assert.equal(await gate.inputValue(), "none");
  assert(await gate.isDisabled() && await gateMethod.isHidden());
  assert.match(await form.locator('[data-role="gate-note"]').innerText(), /보정 NN을 고정한 Split-KalmanNet/);
  await input("evaluate_valid").uncheck();
  assert.equal(await input("start").inputValue(), "");
  assert(await form.locator("[type=submit]").isDisabled());
  assert.equal(await input("gyro_nn").inputValue(), "legacy");
  assert.equal(await input("gyro_nn").locator('[value="legacy_uncapped"]').textContent(), "잔차 CNN (상한 없음)");
  await input("start").selectOption("raw60");
  const scaleInputs = form.locator("[data-scales] input");
  for (const [index, value] of ["1.00", "2.0", "5.0", "2.00"].entries()) {
    await scaleInputs.nth(index).fill(value);
  }
  await sendSingle(async dialog => assert.match(await dialog.innerText(), /원시 60초 초기화 \(기존 방식\).*잔차 CNN \(기존\)/));
  const failureText = /DLL 초기화 실패.*OSError · 학습 프로세스 종료 코드 1 · 작업 기록 파일 · worker\.log/;
  assert.match(await page.locator('#fw-training [data-role="progress"]').innerText(), failureText);
  assert.match(await page.evaluate(() => Stage9Training.optionLabel({options:{extra_option:"on"}})), /extra_option on/);
  assert.match(await page.evaluate(() => Stage9Training.optionLabel({}, true)), /자력계 배율 없음/);
  const defaults = {source_kind:"collection", source_id:"source", profile:"p", mode:"joint", start:"raw60", name:"",
    features:true, batch:128, threads:1, cache_mib:1024, pretrain_updates:300, passes:1, rounds:null, warmup:100, validate_every:200};
  assert.deepEqual(singles[0], defaults);
  await input("seed").fill("2147483648");
  assert(await form.locator("[type=submit]").isDisabled());
  await input("seed").fill("2147483647");
  assert(await form.locator("[type=submit]").isEnabled());
  await input("gyro_nn").selectOption("affine_cnn");
  await input("mag_nn").selectOption("direction");
  await input("seed").fill("12");
  await scaleInputs.nth(2).fill("3");
  await sendSingle();
  assert.deepEqual(singles[1], {...defaults, gyro_nn:"affine_cnn", mag_nn:"direction", seed:12,
    gyro_cnn_scale_deg_s:[1, 2, 3]});
  await scaleInputs.nth(2).fill("5");
  await input("pretrained").selectOption("saved");
  assert.equal(await input("gyro_nn").inputValue(), "affine");
  assert(await input("gyro_nn").isDisabled() && await input("mag_nn").isDisabled());
  assert.equal(await input("features").inputValue(), "on");
  assert.match(await form.locator('[data-role="feature-note"]').innerText(), /은닉값과 보정량/);
  await sendSingle();
  assert.equal(singles[2].seed, 12);
  assert.equal(singles[2].gyro_nn, "affine");
  assert.equal(singles[2].pretrained_sha256, old.checkpoint_sha256);
  const lossOption = input("mag_disturbance_loss");
  assert.equal(await lossOption.inputValue(), "include");
  assert.match(await form.locator('[data-role="disturbance-hint"]').innerText(), /이득망 학습에는 모든 초/);
  await lossOption.selectOption("exclude");
  await sendSingle();
  assert.deepEqual(singles.at(-1), {...singles[2], mag_disturbance_loss:"exclude"});
  assert.match(await page.locator('#fw-training [name="job"] option:checked').innerText(), /자력계 교란 초 제외/);
  await input("mode").selectOption("frozen");
  assert(await lossOption.isDisabled());
  assert(await trusted.isEnabled());
  await input("start").selectOption("trusted60");
  assert(await lossOption.isDisabled());
  assert(await form.locator('[data-role="disturbance-hint"]').isHidden());
  await sendSingle();
  assert.equal(singles.at(-1).start, "trusted60");
  assert(!("mag_disturbance_loss" in singles.at(-1)));
  await input("start").selectOption("raw60");
  await gate.selectOption("log_linear");
  assert(await gateMethod.isVisible());
  assert.equal(await gateMethod.inputValue(), "");
  assert(await form.locator("[type=submit]").isDisabled());
  await gateMethod.selectOption("frozen");
  await sendSingle(async dialog => assert.match(await dialog.innerText(), /자력계 배율 꼴 1 · 방법 B/));
  assert.equal(singles.at(-1).mag_gate, "log_linear");
  assert.equal(singles.at(-1).mag_gate_training, "frozen");
  assert.match(await page.locator('#fw-training [name="job"] option:checked').innerText(), /자력계 배율 꼴 1 · 방법 B/);
  await gate.selectOption("none");
  await sendSingle();
  assert(!("mag_disturbance_loss" in singles.at(-1)));
  await input("mode").selectOption("joint");
  await lossOption.selectOption("include");
  const injections = ["film", "shift", "gain_scale", "attention"];
  assert.deepEqual(await input("injection").locator("option").allTextContents(),
    ["FiLM: 배율과 이동 (기존)", "이동만", "이득 배율", "어텐션: 최근 32초 특징", "이득 배율 0–1(sigmoid)"]);
  assert.equal(await input("injection").inputValue(), "film");
  for (const injection of injections.slice(1)) {
    await input("injection").selectOption(injection);
    await sendSingle();
    assert.deepEqual(singles.at(-1), {...singles[2], injection});
  }
  const feature = value => form.locator(`[name=feature_sources][value=${value}]`);
  await feature("hidden").uncheck();
  assert(await form.locator("[type=submit]").isDisabled());
  assert.match(await form.locator('[data-role="feature-error"]').innerText(), /전달 특징/);
  async function checkMagGateHints(container) {
    for (const text of [/크기 차이.*예측한 방향과의 차이.*매초.*자력계 쪽에만/,
      /0~1 사이의 값.*칼만 이득 전체.*0에 가까우면.*거의 반영하지 않습니다.*자력계 검사값과 함께/]) {
      assert(await container.locator("p.hint").filter({hasText:text}).isVisible());
    }
  }
  const magGate = {feature_sources:["mag_check"], injection:"gain_sigmoid"};
  await checkMagGateHints(form);
  await feature("mag_check").check();
  await input("injection").selectOption("gain_sigmoid");
  await input("mode").selectOption("frozen");
  assert(await gate.isDisabled());
  assert.match(await form.locator('[data-role="gate-note"]').innerText(), /이득 배율 0–1 전달 방식과 함께 쓸 수 없습니다/);
  await input("mode").selectOption("joint");
  await sendSingle();
  assert.deepEqual(singles.at(-1), {...singles[2], ...magGate});
  const gateLabels = await page.evaluate(options => {
    const run = {kind:"gain", sensor_nn:true, features:true, options};
    return [Stage9Training.methodLabel(run, false), Stage9Training.methodLabel(run)];
  }, magGate);
  assert.deepEqual(gateLabels, ["Split 센서 고정 · 이득 배율 0–1(sigmoid)", "Split 센서 고정 · 원시 60초 초기화 (기존 방식) · 자이로 보정 NN 잔차 CNN (기존) · 자이로 CNN 출력 크기 1 / 2 / 5 °/s · 기존 값 · 자세 단위 D 2° · 기존 값 · 특징 자력계 검사 · 전달 이득 0–1"]);
  assert.match(await page.locator('#fw-training [name="job"] option:checked').innerText(), /특징 자력계 검사.*전달 이득 0–1/);
  await input("features").selectOption("off");
  for (const mode of ["joint", "raw"]) {
    await input("mode").selectOption(mode);
    assert(await feature("mag_check").isDisabled() && await input("injection").isDisabled());
    assert.match(await form.locator('[data-role="mag-gate-unavailable"]').innerText(), /FiLM을 켜세요/);
    await sendSingle();
    assert(!singles.at(-1).features && !("feature_sources" in singles.at(-1)) && !("injection" in singles.at(-1)));
  }
  await input("mode").selectOption("joint");
  await input("features").selectOption("on");
  await feature("oracle_vector").check();
  await sendSingle();
  assert.deepEqual(singles.at(-1).feature_sources, ["oracle_vector","mag_check"]);
  await feature("mag_check").uncheck();
  await input("injection").selectOption("attention");
  await feature("physical").check();
  await feature("oracle_vector").check();
  await input("feature_norm").selectOption("spread");
  assert.match(await form.locator('[data-role="diagnostic-note"]').innerText(), /평가 도구/);
  await input("feature_control").selectOption("batch_roll");
  for (const batch of ["1", "3", "7"]) {
    await input("batch").fill(batch);
    assert(await form.locator("[type=submit]").isDisabled());
    assert.match(await form.locator('[data-role="feature-error"]').innerText(), /TRAIN.*VALID/);
  }
  await input("batch").fill("4");
  await sendSingle();
  assert.deepEqual(singles.at(-1), {...singles[2], batch:4, feature_sources:["physical","oracle_vector"],
    feature_norm:"spread", feature_control:"batch_roll", injection:"attention"});
  const [filterLabel, reportName, reportOptions] = await page.evaluate(request => {
    const run = {kind:"gain", sensor_nn:true, features:true, options:request};
    return [Stage9Training.methodLabel(run), Stage9Training.methodLabel(run, false), Stage9Training.optionLabel(run, true)];
  }, singles.at(-1));
  for (const label of [filterLabel, reportOptions]) {
    assert.match(label, /특징 물리량\+참값 벡터.*대조군 다른 창.*정규화 창 전체.*전달 어텐션.*진단용/);
  }
  assert.match(reportName, /FiLM · 진단용/);
  assert.match(await page.locator('#fw-training [data-role="progress"]').innerText(), /전달 어텐션.*진단용/);
  assert.match(await page.locator('#fw-training [name="job"] option:checked').innerText(), /전달 어텐션.*진단용/);
  await input("features").selectOption("off");
  assert(await feature("physical").isHidden());
  assert(await input("injection").isHidden() && await input("injection").isDisabled());
  await sendSingle();
  assert.deepEqual(singles.at(-1), {...singles[2], batch:4, features:false});
  await input("mode").selectOption("raw");
  assert(await input("gyro_nn").isHidden() && await input("mag_nn").isHidden());
  await sendSingle();
  assert(!("gyro_nn" in singles.at(-1)) && !("mag_nn" in singles.at(-1)) && singles.at(-1).seed === 12);
  await input("mode").selectOption("frozen");
  await input("features").selectOption("on");
  await input("pretrained").selectOption("");
  await input("start").selectOption("direct");
  await input("gyro_nn").selectOption("legacy_uncapped");
  await feature("calibrator").check();
  assert(await form.locator("[type=submit]").isDisabled());
  assert.match(await form.locator('[data-role="feature-error"]').innerText(), /상한 없음.*calibrator/);
  await feature("calibrator").uncheck();
  await sendSingle(async dialog => assert.match(await dialog.innerText(), /0초 직접 시작.*잔차 CNN \(상한 없음\)/));
  assert.equal(singles.at(-1).start, "direct");
  assert.equal(singles.at(-1).gyro_nn, "legacy_uncapped");
  const trustedRollNote = "다른 창의 특징으로 바꿔 넣기는 믿을 초 60개 시작과 함께 쓸 수 없습니다.";
  const roll = input("feature_control").locator('option[value="batch_roll"]');
  assert.equal(await input("feature_control").inputValue(), "batch_roll");
  assert(await trusted.isDisabled());
  assert((await form.innerText()).includes(trustedRollNote));
  await input("features").selectOption("off");
  assert(await trusted.isEnabled());
  await input("start").selectOption("trusted60");
  await input("features").selectOption("on");
  assert(await form.locator("[type=submit]").isDisabled());
  assert((await form.innerText()).includes(trustedRollNote));
  await input("feature_control").selectOption("none");
  assert(await trusted.isEnabled());
  assert(await roll.isDisabled());
  assert.equal(await form.locator('[data-role="trusted-roll-note"]').innerText(), trustedRollNote);
  evaluation = {state:"complete", windows:2, fallback_windows:1};
  await sendSingle();
  const valid = page.locator('[data-role="valid-window"]');
  await valid.waitFor({state:"visible"});
  assert.equal(singles.at(-1).start, "trusted60");
  assert.match(await valid.innerText(), /모든 초로 시작한 창 1개/);
  await valid.getByLabel("창 선택").selectOption("1");
  await valid.getByText("시작 전 0~90초 · 모든 초로 시작한 창 1개").waitFor();
  assert.match(await valid.locator("option:checked").innerText(), /창 18 · 시작 90초 · 모든 초로 시작/);
  assert(await valid.getByLabel("추정 자세", {exact:true}).isVisible());
  assert(await valid.getByLabel("자세 오차", {exact:true}).isVisible());
  evaluation = undefined;
  await input("start").selectOption("direct");
  await input("profile").selectOption("clean");
  assert(await trusted.isDisabled());
  await gate.selectOption("mlp");
  assert(await gateMethod.locator("[value=frozen]").isDisabled() && await gateMethod.locator("[value=finetune]").isDisabled());
  assert(await gateMethod.locator("[value=attitude]").isEnabled());
  assert.match(await form.locator('[data-role="gate-note"]').innerText(), /2 µT 이상 교란 초/);
  await input("profile").selectOption("p");
  await input("mode").selectOption("raw");
  assert.equal(await input("start").inputValue(), "direct");
  assert(await form.locator("[type=submit]").isDisabled());
  assert.match(await form.locator('[data-role="start-error"]').innerText(), /초기화 방식을 다시 선택하세요/);
  assert(await input("start").locator('[value="direct"]').isDisabled());
  await input("start").selectOption("raw60");
  await input("source").selectOption(remoteSource);
  await input("mode").selectOption("joint");
  await input("features").selectOption("on");
  await input("feature_control").selectOption("batch_roll");
  assert.match(await form.locator('[data-role="source"]').innerText(), /TRAIN 9개.*VALID 4개/);
  assert(await form.locator("[type=submit]").isDisabled());
  assert.match(await form.locator('[data-role="feature-error"]').innerText(), /TRAIN.*VALID/);
  await input("batch").fill("5");
  assert(await form.locator("[type=submit]").isEnabled());
  await page.evaluate(() => Stage9Training.unmount(get("fw-training")));

  const start = page.locator("#ft-start"), seeds = page.locator("#ft-seed");
  const startBox = key => page.locator(`#ft-start-options [value=${key}]`);
  const openGroup = async () => {
    await page.evaluate(() => FilterTrainingGroups.open("collection","source"));
    assert.equal(await page.locator("#ft-start-options input:checked").count(), 0);
    assert(await start.isDisabled());
    assert.match(await page.locator("#ft-plan").innerText(), /초기화 방식을 하나 이상 선택하세요/);
    await startBox("raw60").check();
  };
  await openGroup();
  assert.deepEqual(await page.locator("#ft-gyro_nn input:checked").evaluateAll(nodes => nodes.map(n => n.value)), ["legacy"]);
  assert.deepEqual(await page.locator("#ft-mag_nn input:checked").evaluateAll(nodes => nodes.map(n => n.value)), ["legacy"]);
  assert(await page.locator("#ft-evaluate").isChecked());
  await page.locator("#ft-evaluate").uncheck();
  await submitLocal(start, "/api/stage9/groups");
  await page.waitForFunction(() => location.hash === "#filters/group/one");
  const reference = {source_kind:"collection", source_id:"source", profile:"p", methods:methods.map(m => m.id), start:"raw60", name:"",
    batch:128, threads:1, cache_mib:1024, pretrain_updates:300, passes:1, rounds:null, warmup:null, validate_every:200};
  const {request_id, ...settings} = postedGroups[0];
  assert.match(request_id, /^[a-f0-9]{32}$/);
  assert.deepEqual(settings, reference);
  await openGroup();
  const affine = page.locator('#ft-gyro_nn [value="affine"]');
  await affine.check();
  assert(await start.isEnabled());
  assert.match(await page.locator("#ft-affine-note").innerText(), /은닉값과 보정량/);
  await affine.uncheck();
  await seeds.fill(Array.from({length:65}, (_, i) => i).join(","));
  assert(await start.isDisabled());
  assert.match(await page.locator("#ft-plan").innerText(), /64/);
  await seeds.fill("2147483648");
  assert(await start.isDisabled());
  await seeds.fill("12, 13");
  assert.match(await page.locator("#ft-plan").innerText(), /묶음 2개/);
  await submitLocal(start, "/api/stage9/groups");
  assert.deepEqual(postedGroups[1].seed, [12, 13]);
  assert.equal(postedGroups[1].request_id, expanded.at(-1).request_id);
  await openGroup();
  await startBox("raw60").uncheck();
  await startBox("direct").check();
  await startBox("calibrated60").check();
  assert.match(await page.locator("#ft-plan").innerText(), /묶음 2개 = .*초기화 2/);
  await page.locator('#ft-gyro_nn [value="legacy"]').uncheck();
  await page.locator('#ft-gyro_nn [value="legacy_uncapped"]').check();
  const calibrator = page.locator('#ft-feature-rows [value="calibrator"]');
  await calibrator.check();
  assert(await start.isDisabled());
  assert.match(await page.locator("#ft-plan").innerText(), /상한 없음.*calibrator/);
  await calibrator.uncheck();
  await start.click();
  const primaryRows = localDialog.locator(":scope > ol > li");
  await localDialog.waitFor();
  assert.equal(await primaryRows.count(), 2);
  for (const [index, label] of ["보정값 60초 초기화", "0초 직접 시작"].entries()) {
    const rows = await primaryRows.nth(index).locator("ol > li").allTextContents();
    assert.equal(rows.length, 6);
    for (const row of rows) {
      assert(row.includes(/^C[45]/.test(row) ? label : "원시 60초 초기화 (기존 방식)"));
      assert(row.includes(row.startsWith("C3") ? "자이로 보정 NN 미사용" : "잔차 CNN (상한 없음)"));
    }
  }
  await localDialog.getByRole("button", {name:"취소"}).click();
  assert.equal(postedGroups.length, 2);
  await page.locator('#ft-methods [value="c4"]').uncheck();
  await page.locator('#ft-methods [value="c5"]').uncheck();
  const groupGate = page.locator('#ft-form [name=mag_gate]'), groupGateMethod = page.locator('#ft-form [name=mag_gate_training]');
  assert(await groupGate.isDisabled());
  assert.match(await page.locator('#ft-form [data-role=gate-note]').innerText(), /보정 NN을 고정한/);
  assert(await start.isDisabled() && await startBox("direct").isChecked());
  assert.match(await page.locator("#ft-plan").innerText(), /센서 고정 Split.*원시 60초/);
  await openGroup();
  await page.locator("#ft-none").click();
  const method = key => page.locator(`#ft-methods [value=${key}]`);
  await method("c4").check();
  await method("c5").check();
  await groupGate.selectOption("square_linear");
  assert.equal(await groupGateMethod.inputValue(), "");
  assert(await start.isDisabled());
  await groupGateMethod.selectOption("finetune");
  await submitLocal(start, "/api/stage9/groups", async dialog => {
    const rows = await dialog.locator("ol ol li").allTextContents();
    assert.equal(rows.filter(row => row.includes("자력계 배율 꼴 2 · 방법 C")).length, 2);
  });
  assert.equal(postedGroups.at(-1).mag_gate, "square_linear");
  assert.equal(postedGroups.at(-1).mag_gate_training, "finetune");
  await openGroup();
  await page.locator("#ft-none").click();
  await method("c4").check();
  await method("c5").check();
  const rows = page.locator('#ft-feature-rows [data-role="feature-row"]');
  const addRow = () => page.locator("#ft-feature-add").click();
  const sourceBox = (i, key) => rows.nth(i).locator(`input[value=${key}]`);
  const removeRow = i => rows.nth(i).locator('[data-action="remove-variant"]').click();
  const plan = page.locator("#ft-plan");
  async function blocked(reason) {
    assert(await start.isDisabled());
    assert.match(await plan.innerText(), reason);
  }
  const injectionBox = key => page.locator(`#ft-injection input[value=${key}]`);
  assert.deepEqual(await page.locator("#ft-injection input:checked").evaluateAll(nodes => nodes.map(n => n.value)), ["film"]);
  await injectionBox("film").uncheck();
  await blocked(/전달 방식을 하나 이상 선택하세요/);
  await injectionBox("shift").check();
  await method("c5").uncheck();
  await blocked(/FiLM/);
  await method("c5").check();
  await injectionBox("shift").uncheck();
  await injectionBox("film").check();
  await removeRow(0);
  await blocked(/전달 특징/);
  await addRow();
  await sourceBox(0,"hidden").check();
  await addRow();
  await blocked(/각 줄/);
  await sourceBox(1,"hidden").check();
  await blocked(/중복/);
  await sourceBox(1,"hidden").uncheck();
  await sourceBox(1,"window").check();
  await addRow();
  await sourceBox(2,"oracle_vector").check();
  const controlBox = key => page.locator(`#ft-feature_control input[value=${key}]`);
  const normBox = key => page.locator(`#ft-feature_norm input[value=${key}]`);
  await controlBox("none").uncheck();
  await blocked(/대조군/);
  await controlBox("none").check();
  await normBox("legacy").uncheck();
  await blocked(/정규화/);
  await normBox("legacy").check();
  await startBox("trusted60").check();
  assert(await controlBox("batch_roll").isDisabled());
  assert.equal(await page.locator("#ft-trusted-roll-note").innerText(), trustedRollNote);
  await startBox("trusted60").uncheck();
  await controlBox("batch_roll").check();
  assert(await startBox("trusted60").isDisabled());
  assert((await page.locator("#ft-start-note").innerText()).includes(trustedRollNote));
  await startBox("trusted60").evaluate(box => {
    box.checked = true;
    box.dispatchEvent(new Event("input", {bubbles:true}));
  });
  assert(await start.isDisabled());
  assert((await plan.innerText()).includes(trustedRollNote));
  await startBox("trusted60").uncheck();
  assert.match(await page.locator("#ft-diagnostic-note").innerText(), /평가 도구/);
  await method("c5").uncheck();
  await blocked(/FiLM/);
  await method("c5").check();
  await page.locator("#ft-form details > summary").click();
  for (const batch of ["1", "3", "7"]) {
    await page.locator("#ft-batch").fill(batch);
    await blocked(/TRAIN.*VALID/);
  }
  await page.locator("#ft-batch").fill("4");
  await addRow();
  await sourceBox(3,"calibrator").check();
  await normBox("spread").check();
  await method("c7").check();
  await blocked(/최대 32개/);
  assert.match(await plan.innerText(), /필터 학습 33개/);
  await normBox("spread").uncheck();
  await injectionBox("attention").check();
  await blocked(/최대 32개/);
  assert.match(await plan.innerText(), /필터 학습 33개/);
  await injectionBox("attention").uncheck();
  await removeRow(3);
  await method("c7").uncheck();
  await seeds.fill("11, 12, 13");
  assert.match(await plan.innerText(), /묶음 3개.*묶음마다 필터 학습 7개 = C4 1 \+ C5 6/);
  const variants = [{}, {feature_control:"batch_roll"}, {feature_sources:["window"]},
    {feature_sources:["window"], feature_control:"batch_roll"}, {feature_sources:["oracle_vector"]},
    {feature_sources:["oracle_vector"], feature_control:"batch_roll"}];
  const groupScales = page.locator("#ft-form [data-scales] input");
  await groupScales.first().fill("1.00");
  await groupScales.last().fill("0.25");
  await submitLocal(start, "/api/stage9/groups");
  const local = postedGroups.at(-1);
  assert.equal(local.attitude_scale_deg, .25);
  assert(!("gyro_cnn_scale_deg_s" in local));
  assert.deepEqual(local.filter_variants, variants);
  assert.deepEqual(local.methods, ["c4", "c5"]);
  assert.deepEqual(local.seed, [11,12,13]);
  assert.deepEqual(expanded.at(-1), local);
  await openGroup();
  await checkMagGateHints(page.locator("#ft-form"));
  await page.locator("#ft-none").click();
  await method("c3").check();
  await sourceBox(0,"hidden").uncheck();
  await sourceBox(0,"mag_check").check();
  await injectionBox("film").uncheck();
  await injectionBox("gain_sigmoid").check();
  await blocked(/FiLM 기법\(C5, C7\)/);
  await method("c5").check();
  await submitLocal(start, "/api/stage9/groups");
  assert.deepEqual(postedGroups.at(-1).filter_variants, [magGate]);
  assert.deepEqual(expanded.at(-1), postedGroups.at(-1));
  await openGroup();
  await page.locator("#ft-none").click();
  await method("c4").check();
  const lossChoices = page.locator("#ft-mag_disturbance_loss");
  await startBox("trusted60").check();
  assert(await lossChoices.locator('[value="exclude"]').isDisabled());
  await startBox("trusted60").uncheck();
  await method("c6").check();
  await lossChoices.locator('[value="include"]').uncheck();
  await lossChoices.locator('[value="exclude"]').check();
  assert(await page.locator("#ft-form p.hint").filter({hasText:"연계 기법(C6, C7)에만 적용"}).isVisible());
  await submitLocal(start, "/api/stage9/groups");
  assert.deepEqual(postedGroups.at(-1).methods, ["c4","c6"]);
  assert.equal(postedGroups.at(-1).mag_disturbance_loss, "exclude");
  await openGroup();
  await seeds.fill("11, 12, 13");
  await page.locator("#ft-none").click();
  await method("c5").check();
  await addRow();
  await sourceBox(1,"oracle_vector").check();
  await page.locator("#ft-source").selectOption(remoteSource);
  await page.locator("#ft-form details > summary").click();
  await page.locator("#ft-batch").fill("4");
  await controlBox("batch_roll").check();
  await blocked(/TRAIN.*VALID/);
  assert.match(await page.locator("#ft-source-note").innerText(), /TRAIN 9개.*VALID 4개/);
  await page.locator("#ft-batch").fill("5");
  assert(await start.isEnabled());
  await controlBox("batch_roll").uncheck();
  for (const injection of injections.slice(1)) await injectionBox(injection).check();
  assert.match(await plan.innerText(), /묶음 3개.*묶음마다 필터 학습 8개 = C5 8/);
  await startBox("raw60").uncheck();
  await startBox("calibrated60").check();
  await page.locator('#ft-gyro_nn [value="legacy"]').uncheck();
  await page.locator('#ft-gyro_nn [value="legacy_uncapped"]').check();
  await page.locator('#ft-form [name="cluster_target"]').selectOption("peer");
  await groupGate.selectOption("log_linear");
  await page.locator("#ft-profile").selectOption("clean");
  assert(await groupGateMethod.locator("[value=frozen]").isDisabled());
  await page.locator("#ft-profile").selectOption("p");
  await groupGateMethod.selectOption("frozen");
  await start.click();
  const dialog = page.locator("dialog[open]");
  await dialog.waitFor();
  assert.equal(await dialog.count(), 1);
  const confirmation = await dialog.innerText();
  assert.match(confirmation, /묶음 · 시드 12/);
  assert.match(confirmation, /묶음 · 시드 13/);
  assert.match(confirmation, /필터 학습 8개/);
  assert.match(confirmation, /자력계 배율 꼴 1 · 방법 B/);
  assert.match(confirmation, /C2 · 공유 센서 사전학습 · 원시 60초 초기화/);
  assert.match(confirmation, /C5 .*보정값 60초 초기화.*잔차 CNN \(상한 없음\)/);
  for (const name of ["FiLM", "이동", "이득 배율", "어텐션"]) assert(confirmation.includes("전달 " + name));
  assert.match(confirmation, /참값 벡터.*진단용/);
  assert.equal(jobs.length, 0);
  await dialog.locator('[data-help-key="confirm-submit"]').click();
  await page.waitForFunction(() => location.hash === "#cluster/jobs/remote1");
  assert(expanded.some(group => JSON.stringify(group.seed) === "[12,13]"));
  assert.deepEqual(jobs.map(j => j.params.seed ?? 11), [11,12,13]);
  assert.deepEqual(jobs.map(j => j.request_id), ["1".repeat(32), "2".repeat(32), "3".repeat(32)]);
  const remoteVariants = [{}, {injection:"shift"}, {injection:"gain_scale"}, {injection:"attention"},
    ...injections.map(value => ({feature_sources:["oracle_vector"], ...(value === "film" ? {} : {injection:value})}))];
  assert.deepEqual(expanded.at(-1).filter_variants, remoteVariants);
  for (const job of jobs) {
    assert.equal(job.params.source.asset_id, remoteAsset);
    assert.equal(job.params.mag_gate, "log_linear");
    assert.equal(job.params.mag_gate_training, "frozen");
    assert.equal(job.params.evaluate_valid, true);
    assert.equal(job.params.start, "calibrated60");
    assert.equal(job.params.gyro_nn, "legacy_uncapped");
    assert(!("injection" in job.params));
    assert.deepEqual(job.params.filter_variants, remoteVariants);
  }
  await savedGroupHistory();
  async function savedGroupHistory() {
    const failureText = /DLL 초기화 실패.*OSError · 학습 프로세스 종료 코드 1 · 작업 기록 파일 · worker\.log/;
    await page.evaluate(() => FilterTrainingGroups.open("group","view"));
    assert.equal(await page.locator("#ft-jobs tr").count(), 4);
    assert.match(await page.locator("#ft-jobs tr").nth(2).innerText(), /c5.*특징 은닉/);
    assert.match(await page.locator("#ft-jobs tr").nth(3).innerText(), /c5.*참값 벡터.*다른 창.*전달 이동.*진단용/);
    assert.match(await page.locator("#ft-jobs tr").nth(3).innerText(), failureText);
    assert.match(await page.locator("#ft-progress").innerText(), /작업 3개 중 2개 완료/);
    assert(await page.locator("#ft-compare").isHidden());
    groupDone = true;
    await page.locator("#ft-refresh").click();
    await page.locator("#ft-compare").waitFor();
    assert.match(await page.locator("#ft-progress").innerText(), /작업 3개 중 3개 완료/);
    const openPeerJob = () => page.evaluate(id => ClusterJobs.open(id), peerJob.job_id);
    await openPeerJob();
    const detail = page.locator("#cluster-nodes section").filter({has:page.getByRole("heading", {name:"공유 센서 비교"})});
    const variantLabels = await detail.locator("ol li").allTextContents();
    assert.deepEqual(variantLabels, ["특징 은닉 · 대조군 없음 · 정규화 60~70초 · 전달 FiLM",
      "특징 은닉+참값 벡터 · 대조군 다른 창 · 정규화 창 전체 · 전달 어텐션 · 진단용"]);
    assert.match(await detail.locator('[data-help-key="job-state"]').innerText(), /실패/);
    assert.match(await detail.locator('[data-help-key="progress"]').innerText(), /이 노드에서 실행할 수 없는 작업 명세입니다\./);
    const attempt = peerJob.attempts[0];
    attempt.reason = "training_failed";
    peerJob.summary = {error:"이 데이터에는 2 µT 이상 교란 초가 없어 방법 B·C를 쓸 수 없습니다."};
    await openPeerJob();
    assert.match(await detail.locator('[data-help-key="progress"]').innerText(), /2 µT 이상 교란 초가 없어/);
    delete peerJob.summary;
    attempt.cause = "torch_dll_failed";
    attempt.result = {node_id:"peer", local_id:"group", children:[{method:"c5", local_id:"child", status:"failed", error:failedRun.error}]};
    await openPeerJob();
    assert.match(await detail.locator('[data-help-key="progress"]').innerText(), /학습 실패 · 학습 프로세스가 PyTorch/);
    assert.match(await detail.locator("tbody tr td:last-child").innerText(), /DLL 초기화 실패.*OSError · 학습 프로세스 종료 코드 1/);
    delete attempt.result;
    peerJob.current_attempt = 2;
    peerJob.status = "succeeded";
    peerJob.attempts.push({number:2, attempt_id:"2".repeat(32), node_id:"peer", fence:2, state:"succeeded",
      result:{node_id:"peer", local_id:"group", children:[
        {method:"c2", local_id:"sensor", status:"done", dependency_only:true},
        {method:"c5", local_id:"first", status:"done", depends_on:"sensor"},
        {method:"c5", local_id:"second", status:"done", depends_on:"sensor"}]}});
    await openPeerJob();
    const childNames = await detail.locator("tbody tr td:first-child").allTextContents();
    const legacyOptions = " · 원시 60초 초기화 (기존 방식) · 자이로 보정 NN 잔차 CNN (기존)";
    const legacyScales = " · 자이로 CNN 출력 크기 1 / 2 / 5 °/s · 기존 값 · 자세 단위 D 2° · 기존 값";
    assert.deepEqual(childNames, ["C2 · 센서 NN + MEKF" + legacyOptions + legacyScales + " · 이 모델에는 쓰이지 않음",
      ...variantLabels.map(label => "C5 · 센서 고정 + Split FiLM · " + label + legacyOptions + legacyScales)]);
    await page.evaluate(() => ClusterJobs.leave());
  }
  assert.deepEqual(errors, []);
}

async function main() {
  const executablePath = process.env.ORBIT_TEST_CHROMIUM;
  const args = executablePath ? ["--in-process-gpu", "--single-process", "--disable-gpu", "--disable-software-rasterizer"] : [];
  const browser = await chromium.launch({executablePath, args});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(8000);
    const selected = await test(page, "current");
    for (const data of selected) assert(!Object.hasOwn(JSON.parse(data), "evaluate_valid"));
    const bases = process.env.ORBIT_STUDIO_TEST_BASES || path.resolve(__dirname, "../.tmp");
    const archive = process.argv[4] || path.join(bases, "base-1208bac/stage2_web/static");
    if (require("node:fs").existsSync(path.join(archive, "stage9-training.js"))) {
      const previous = await test(await browser.newPage(), process.argv[4] ? "original" : "historical", archive);
      const comparable = process.argv[4] ? selected.map(body => body.replace(',"start":"raw60"', "")) : selected;
      assert.deepEqual(comparable, previous);
    }
    const frozen = path.join(bases, "base-7636ac0/stage2_web/static");
    if (!process.argv[4] && require("node:fs").existsSync(path.join(frozen, "stage9-training.js"))) {
      const historical = await browser.newPage();
      historical.setDefaultTimeout(8000);
      await test(historical, process.argv[3] === "evaluation" ? "on" : "options", frozen);
      await historical.close();
    }
    if (process.argv[3] !== "evaluation") {
      await workbenchStarts(page);
      await experimentStarts(page);
    }
  } finally {
    await browser.close();
  }
}

async function workbenchStarts(page) {
  await page.goto("http://127.0.0.1/");
  await page.evaluate(() => {
    document.body.innerHTML = '<div id="filter-workbench"></div>';
    window.get = id => document.getElementById(id);
    window.esc = String;
    window.ico = () => "";
    window.paintIcons = () => {};
    window.labels = {};
    window.opt = (id, label, selected) => `<option value="${id}" ${id === selected ? "selected" : ""}>${label}</option>`;
    const choice = id => [{id, label:id, available:true}];
    const runs = ["old", "direct", "calibrated60"].map(id => ({id, kind:"split", profile:"p", sensor_nn:true,
      checkpoint_sha256:"a".repeat(64), ...(id === "old" ? {} : {options:{start:id, gyro_nn:"legacy_uncapped"}})}));
    runs.push({id:"trusted", kind:"split", profile:"p", sensor_nn:true, options:{start:"trusted60"},
      start_gate_sha256:"d".repeat(64), checkpoint_sha256:"a".repeat(64)});
    runs.push({id:"raw", kind:"split", profile:"p", sensor_nn:false, checkpoint_sha256:"b".repeat(64)});
    const data = {id:"data", label:"검증 창", source:"workbench", environment:{}, profiles:["p"],
      window_s:600, windows:[{id:0, label:"0"}]};
    window.api = async url => {
      if (url === "/api/filter/datasets") return {datasets:[data], options:{stage9_runs:runs,
        initial_q_wxyz:[1,0,0,0], initial_gain_scale:1, filter_noise_defaults:{gyro_sigma_rad_s:1, mag_sigma_uT:1},
         models:choice("none").concat(choice("PROPOSED")), weights_sets:choice("600s"), baselines:choice("split_kalmannet"),
        split_gain_modes:choice("checkpoint"), film_modes:choice("off"), split_models:choice("RAW_SPLIT")}};
      if (url === "/api/collections") return {collections:[]};
      if (url === "/api/filter/datasets/data") return data;
      const query = new URL(url, location.origin);
      if (query.pathname !== "/api/filter/settings") throw new Error(url);
      return {available:true, initial:query.searchParams.get("initial"),
        stage9_run:runs.find(r => r.id === query.searchParams.get("stage9_run")),
        config:{baseline:"split_kalmannet", gyro:{profile:"p"}, mag:{profile:"p"}}};
    };
  });
  for (const file of ["stage9-training.js", "gracefo-data.js", "filter-workbench.js"]) {
    await page.addScriptTag({path:path.join(__dirname, "../stage2_web/static", file)});
  }
  await page.evaluate(() => {
    Stage9Training.mount = () => {};
    return FilterWorkbench.open("data");
  });
  await page.locator("#fw-tab-filter").click();
  const model = page.locator("#fw-stage9-run"), initial = page.locator("#fw-initial");
  const description = page.locator("#fw-stage9-description"), warning = page.locator("#fw-start-warning");
  assert.deepEqual(await initial.locator("option").evaluateAll(items => items.map(i => i.value)),
    ["direct", "raw60", "calibrated60", "trusted60", "nominal", "reference_first"]);
  const trusted = initial.locator('option[value="trusted60"]');
  assert(await trusted.isDisabled());
  assert.notEqual(await initial.inputValue(), "trusted60");
  const calibrated = initial.locator('option[value="calibrated60"]');
  assert(await calibrated.isDisabled());
  assert.match(await page.locator("#fw-initial-note").innerText(), /보정 NN이 필요/);
  await model.selectOption("direct");
  assert.equal(await initial.inputValue(), "direct");
  assert.match(await description.innerText(), /학습 초기화 · 0초 직접 시작/);
  assert(await warning.isHidden());
  await initial.selectOption("raw60");
  assert.match(await warning.innerText(), /학습과 추론의 초기화 방식이 다릅니다.*0초 직접 시작.*원시 60초/);
  await model.selectOption("calibrated60");
  assert(await trusted.isDisabled());
  assert.equal(await initial.inputValue(), "calibrated60");
  assert(await warning.isHidden());
  await initial.selectOption("direct");
  assert.match(await warning.innerText(), /보정값 60초 초기화.*직접 시작/);
  await model.selectOption("trusted");
  assert(await trusted.isEnabled());
  assert.equal(await initial.inputValue(), "trusted60");
  assert.match(await description.innerText(), /학습 초기화 · 믿을 초 60개 시작/);
  await model.selectOption("old");
  assert.equal(await initial.inputValue(), "raw60");
  assert.match(await description.innerText(), /학습 초기화 · 원시 60초 초기화 \(기존 방식\)/);
  assert(await warning.isHidden());
  await initial.selectOption("direct");
  assert.match(await warning.innerText(), /원시 60초 초기화 \(기존 방식\).*직접 시작/);
  await model.selectOption("raw");
  assert(await calibrated.isDisabled());
  await model.selectOption("");
  await page.locator("#fw-tab-sensors").click();
  await page.locator("#fw-gyro-model").selectOption("PROPOSED");
  await page.locator("#fw-tab-filter").click();
  await initial.selectOption("calibrated60");
  await page.locator("#fw-tab-sensors").click();
  await page.locator("#fw-gyro-model").selectOption("none");
  assert(await page.locator("#fw-run").isDisabled());
  assert.match(await page.locator("#fw-status").innerText(), /보정 NN이 필요/);
}

async function experimentStarts(page) {
  await page.evaluate(() => {
    document.body.innerHTML = '<div id="filter-experiments"></div>';
    // The form labels lists with disturbed-window counts; this case has none.
    window.Disturbances = {badge: () => ""};
    const collection = {id:"data", name:"비교", version:1, members:[{split:"TEST", window_s:600,
      windows:[{id:0}], sensor_profiles:{gyro:["p", "q"], mag:["p"]}}]};
    const base = {id:"mekf-raw60-raw", label:"MEKF · raw60", config:{initial:"raw60", baseline:"mekf",
      gyro_model:"none", mag_model:"none"}};
    const models = [{id:"old", sensor_nn:false}, {id:"new", sensor_nn:true, options:{start:"calibrated60"}},
      {id:"missing", sensor_nn:true}];
    const builtin = {id:"mekf-calibrated60-both", label:"MEKF · 보정값 60초 초기화",
      config:{initial:"calibrated60", baseline:"mekf", gyro_model:"PROPOSED", mag_model:"PROPOSED"}};
    const conditions = [base, builtin, ...models.flatMap(model => (model.sensor_nn ? ["direct", "raw60", "calibrated60"] : ["direct", "raw60"])
      .map(initial => ({id:model.id + "-" + initial, stage9:{...model, kind:"split", profile:"p", checkpoint_sha256:"a".repeat(64)},
        config:{stage9_run:model.id, stage9_sha256:"a".repeat(64), initial}})))];
    const trained = conditions.find(c => c.id === "new-calibrated60");
    const trustedRun = {id:"trusted", kind:"split", profile:"p", sensor_nn:true, options:{start:"trusted60"},
      start_gate_sha256:"c".repeat(64), checkpoint_sha256:"a".repeat(64)};
    const trusted = ["raw60", "trusted60"].map(initial => ({id:"trusted-" + initial, stage9:trustedRun,
      config:{baseline:"split_kalmannet", stage9_run:"trusted", stage9_sha256:trustedRun.checkpoint_sha256, initial,
        ...(initial === "trusted60" ? {start_gate_sha256:trustedRun.start_gate_sha256} : {})}}));
    const rule = {...trained, id:"rule-new", config:{...trained.config, rule_gate:{
      N:630, k:21, window_ids:Array.from({length:30}, (_, i) => i * 21), training_fingerprint:"d".repeat(64),
      d1_uT:3.40, d3_uT:2.67, HOLD:10, GROW:0.05, MAX_CLOSED:180, ALPHA:0.3, quantile:0.999, FIRST:60}}};
    let ready;
    window.deferRules = () => { ready = new Promise(resolve => { window.releaseRules = resolve; }); };
    window.deferRules();
    window.api = async (url, init) => {
      if (url === "/api/experiments") return {experiments:[]};
      if (url === "/api/collections") return {collections:[collection]};
      if (url === "/api/collections/data") return collection;
      if (url === "/api/stage9/groups/group") return {id:"group", name:"학습 비교", profile:"p",
        source:{kind:"collection", id:collection.id, label:collection.name}};
      if (url === "/api/experiments/old") return {id:"old", status:"done", split:"TEST", name:"저장된 실험", collection_id:"data",
        completed:1, total:1, failed:0, reference_id:base.id,
        conditions:[base, {...conditions.find(c => c.id === "new-direct"), label:"Split 센서 고정"}, rule]};
      if (url.startsWith("/api/experiments/old/results?")) return {rows:[], strata:[], scenarios:[],
        summary:[{condition_id:base.id}, {condition_id:"new-direct"}, {condition_id:rule.id}]};
      if (url.startsWith("/api/experiments/matrix?")) {
        if (window.showTrusted) return {conditions:[...conditions, ...trusted]};
        if (url.includes("include_rule_gate=false")) return {conditions, rule_gate_pending:true};
        await ready;
        return {conditions:[...conditions, rule], rule_gate_reasons:{
          missing:"규칙 배율: 이 PC에 학습 데이터가 없어 임계값을 구할 수 없습니다."}};
      }
      if (url === "/api/experiments/preview") {
        window.previewBody = JSON.parse(init.body);
        return {available_total:1};
      }
      throw new Error(url);
    };
  });
  for (const file of ["evaluation-noise.js", "gracefo-pairs.js", "filter-experiments.js"]) {
    await page.addScriptTag({path:path.join(__dirname, "../stage2_web/static", file)});
  }
  await page.evaluate(() => FilterExperiments.open("collection", "data"));
  const enabled = id => page.locator(`[data-model][value="${id}"]`);
  const choice = id => page.locator(`[data-condition][value="${id}"]`);
  const warning = page.locator("#exp-matrix .alert:visible");
  const sigmas = page.locator("#exp-noise-field select");
  for (const select of await sigmas.all()) await select.selectOption("dataset");
  assert(await choice("mekf-raw60-raw").isChecked());
  assert.equal(await choice("mekf-calibrated60-both").isChecked(), false);
  assert(await choice("new-calibrated60").isChecked());
  assert(await choice("new-calibrated60").isDisabled());
  assert(await choice("old-raw60").isChecked());
  assert.equal(await choice("old-calibrated60").count(), 0);
  await enabled("new").check();
  assert(await choice("new-calibrated60").isEnabled());
  assert(await page.locator("#exp-rule-status").isVisible());
  await page.evaluate(() => window.releaseRules());
  const rule = choice("rule-new");
  await rule.waitFor();
  assert.equal(await rule.isChecked(), false);
  const ruleLabel = page.locator('label:has([value="rule-new"])');
  assert.match(await ruleLabel.innerText(), /Split 센서 고정.*규칙 배율 \(크기·변화 검사\) · 평가 보정값 60초/);
  const description = "임계값: 교란 없는 TRAIN 630개 중 간격 21로 30개, d1 99.9 % = 3.40 µT, d3 99.9 % = 2.67 µT · 유지 10초, 증가 0.05 µT/s, 최대 닫힘 180초, 추적 계수 0.3";
  const hint = page.locator('label:has([value="rule-new"]) + .hint');
  assert(await hint.isVisible());
  assert.equal(await hint.innerText(), description);
  assert.match(await page.locator('fieldset:has([data-model][value="missing"])').innerText(), /학습 데이터가 없어/);
  assert.equal(await warning.count(), 0);
  await choice("new-calibrated60").uncheck();
  await choice("new-direct").check();
  assert.match(await warning.innerText(), /보정값 60초 초기화.*0초 직접 시작/);
  await page.locator("#exp-gyro").selectOption("q");
  await choice("new-direct").waitFor();
  assert(await enabled("new").isChecked());
  assert(await choice("new-direct").isChecked());
  assert.equal(await choice("new-calibrated60").isChecked(), false);
  for (const select of await sigmas.all()) await select.selectOption("dataset");
  await page.locator("#exp-preview").click();
  await page.waitForFunction(() => window.previewBody);
  const payload = await page.evaluate(() => window.previewBody.conditions);
  assert.deepEqual(payload.map(c => c.id), ["mekf-raw60-raw", "new-direct"]);
  assert.match(payload[1].label, /평가 0초 직접 시작/);
  await page.locator('[data-preset="stage9"]').click();
  assert(await enabled("old").isChecked());
  assert(await choice("old-raw60").isChecked());
  assert(await choice("new-calibrated60").isChecked());
  assert.equal(await choice("new-direct").isChecked(), false);
  assert.equal(await warning.count(), 0);
  assert.equal(await rule.isChecked(), false);
  await rule.check();
  for (const select of await sigmas.all()) await select.selectOption("dataset");
  await page.locator("#exp-preview").click();
  await page.waitForFunction(() => window.previewBody.conditions.some(c => c.id === "rule-new"));
  const recorded = await page.evaluate(() => window.previewBody.conditions.find(c => c.id === "rule-new"));
  assert.match(recorded.label, /규칙 배율 \(크기·변화 검사\) · 평가 보정값 60초/);
  assert.equal(recorded.config.rule_gate.d3_uT, 2.67);
  await page.evaluate(() => window.deferRules());
  await page.locator("#exp-gyro").selectOption("p");
  await page.locator("#exp-rule-status").waitFor();
  await page.locator('[data-preset="stage9"]').click();
  await page.evaluate(() => window.releaseRules());
  assert.equal(await rule.isChecked(), false);
  await page.evaluate(() => FilterExperiments.open("group", "group"));
  assert(await enabled("old").isChecked());
  assert(await choice("old-raw60").isChecked());
  assert(await enabled("new").isChecked());
  assert(await choice("new-calibrated60").isChecked());
  assert.equal(await rule.isChecked(), false);
  await page.addScriptTag({path:path.join(__dirname, "../stage2_web/static/experiment-report.js")});
  await page.evaluate(() => {
    window.ExperimentCharts = {leave() {}, mount(host, record) { window.chartConditions = record.conditions; }};
    return FilterExperiments.open("run", "old");
  });
  await page.waitForFunction(() => window.chartConditions?.length);
  const savedHint = page.locator('#er-summary th:has([data-condition="rule-new"]) .hint');
  assert(await savedHint.isVisible());
  assert.equal(await savedHint.innerText(), description);
  assert.match(await page.locator("#er-summary").innerText(), /학습과 추론의 초기화 방식이 다릅니다/);
  assert.match(await page.evaluate(() => window.chartConditions[1].label), /평가 0초 직접 시작/);
  await page.evaluate(() => { window.showTrusted = true; return FilterExperiments.open("collection", "data"); });
  await enabled("trusted").check();
  const trusted = choice("trusted-trusted60");
  assert.equal(await trusted.isChecked(), false);
  assert.equal(await choice("new-trusted60").count(), 0);
  assert.match(await page.locator('label:has([value="trusted-trusted60"])').innerText(), /평가 믿을 초 60개 시작/);
  await trusted.check();
  for (const select of await sigmas.all()) await select.selectOption("dataset");
  await page.locator("#exp-preview").click();
  await page.waitForFunction(() => window.previewBody.conditions.some(c => c.id === "trusted-trusted60"));
  const submitted = await page.evaluate(() => window.previewBody.conditions.find(c => c.id === "trusted-trusted60"));
  assert.equal(submitted.config.start_gate_sha256, "c".repeat(64));
}

main().catch(error => { console.error(error); process.exitCode = 1; });
