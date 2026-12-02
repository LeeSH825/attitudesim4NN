"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require(process.argv[2]);

async function test(page) {
  const old = {kind:"sensor", id:"saved", profile:"p", checkpoint_sha256:"b".repeat(64), selected_step:1,
    options:{seed:99, gyro_nn:"affine", mag_nn:"direction"}};
  const source = {kind:"collection", id:"source", label:"묶음", window_s:3600, profiles:["p"],
    train_windows:8, validation_windows:4, pretrained:[old]};
  const methods = ["c2","c3","c4","c5","c6","c7"].map(id => ({id, label:id}));
  const remote = {node_id:"peer", label:"원격", display_no:2, state:"online", permissions:["execute"],
    compatible:true, capabilities:{protocol_version:1, job_kinds:["train_group","train_single"], slots:{train:{used:0,total:1}}}};
  const expanded = [], jobs = [], singles = [], postedGroups = [];
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", async route => {
    const req = route.request(), url = new URL(req.url()).pathname;
    const payload = req.postDataJSON();
    let data;
    if (url === "/") return route.fulfill({contentType:"text/html", body:'<div id="fw-training"></div><div id="filter-training-groups"></div>'});
    if (url === "/api/stage9") data = {sources:[source], jobs:[]};
    else if (url === "/api/stage9/options") data = {defaults:{gyro_nn:"legacy", mag_nn:"legacy", seed:11, feature_control:"off"}};
    else if (url === "/api/stage9/sources") data = {sources:[source]};
    else if (url === "/api/stage9/source") data = source;
    else if (url === "/api/stage9/jobs" && payload) {
      singles.push(payload); data = {id:"single", name:"학습", status:"done", request:payload};
    } else if (url === "/api/stage9/jobs/single") data = {id:"single", name:"학습", status:"done", request:singles.at(-1)};
    else if (url === "/api/stage9/groups" && !payload) data = {methods, groups:[]};
    else if (url === "/api/stage9/groups/expand") {
      expanded.push(payload);
      const groups = payload.seed.map((seed, i) => {
        const request_id = String(i + 1).repeat(32), name = "묶음 · 시드 " + seed;
        return {request_id, name, options:{seed}, payload:{...payload, seed, request_id, name}};
      });
      data = {count:groups.length, groups};
    } else if (url === "/api/stage9/groups" && payload) {
      postedGroups.push(payload);
      data = Array.isArray(payload.seed) ? {count:2, groups:[{id:"one"},{id:"two"}]} : {id:"one"};
    } else if (url === "/api/cluster/status") data = {network:true, enabled:true, session:true, node_id:"self"};
    else if (url === "/api/cluster/nodes") data = {nodes:[remote]};
    else if (url === "/api/cluster/catalog") data = {assets:[{kind:"collection", asset_id:"a".repeat(64),
      bytes:1, usable_for_training:true, replicas:[], aliases:[{origin_node_id:"self", local_id:"source", display_name:"묶음"}]}]};
    else if (url === "/api/cluster/session") data = {csrf:"test"};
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
    window.ClusterHelp = {mark(node, key) { node.dataset.helpKey = key; return node; }};
  });
  for (const file of ["stage9-training.js", "cluster-placement.js", "filter-training-groups.js"]) {
    await page.addScriptTag({path:path.join(__dirname, "../stage2_web/static", file)});
  }
  await page.evaluate(() => Stage9Training.mount(get("fw-training"), {getSource:() => ({collection_id:"source"})}));
  const form = page.locator(".s9-form");
  const input = name => form.locator('[name="' + name + '"]');
  const sendSingle = async () => {
    await Promise.all([page.waitForResponse(r => new URL(r.url()).pathname === "/api/stage9/jobs"), form.locator("[type=submit]").click()]);
    await page.waitForFunction(() => !document.querySelector(".s9-form [type=submit]").disabled);
  };
  await sendSingle();
  assert.match(await page.evaluate(() => Stage9Training.optionLabel({mode:"frozen", feature_control:"on"})), /on/);
  const defaults = {source_kind:"collection", source_id:"source", profile:"p", mode:"joint", name:"",
    features:true, batch:128, threads:1, cache_mib:1024, pretrain_updates:300, passes:1, rounds:null, warmup:100, validate_every:200};
  assert.deepEqual(singles[0], defaults);
  await input("seed").fill("2147483648");
  assert(await form.locator("[type=submit]").isDisabled());
  await input("seed").fill("2147483647");
  assert(await form.locator("[type=submit]").isEnabled());
  await input("gyro_nn").selectOption("affine_cnn");
  await input("mag_nn").selectOption("direction");
  await input("seed").fill("12");
  await sendSingle();
  assert.deepEqual(singles[1], {...defaults, gyro_nn:"affine_cnn", mag_nn:"direction", seed:12});
  await input("pretrained").selectOption("saved");
  assert.equal(await input("gyro_nn").inputValue(), "affine");
  assert(await input("gyro_nn").isDisabled() && await input("mag_nn").isDisabled());
  assert.equal(await input("features").inputValue(), "off");
  await sendSingle();
  assert.equal(singles[2].seed, 12);
  assert.equal(singles[2].gyro_nn, "affine");
  assert.equal(singles[2].pretrained_sha256, old.checkpoint_sha256);
  await input("mode").selectOption("raw");
  assert(await input("gyro_nn").isHidden() && await input("mag_nn").isHidden());
  await sendSingle();
  assert(!("gyro_nn" in singles[3]) && !("mag_nn" in singles[3]) && singles[3].seed === 12);
  await page.evaluate(() => Stage9Training.unmount(get("fw-training")));

  const openGroup = () => page.evaluate(() => FilterTrainingGroups.open("collection","source"));
  await openGroup();
  const start = page.locator("#ft-start"), seeds = page.locator("#ft-seed");
  await start.click();
  await page.waitForFunction(() => location.hash === "#filters/group/one");
  const reference = {source_kind:"collection", source_id:"source", profile:"p", methods:methods.map(m => m.id), name:"",
    batch:128, threads:1, cache_mib:1024, pretrain_updates:300, passes:1, rounds:null, warmup:null, validate_every:200};
  const {request_id, ...settings} = postedGroups[0];
  assert.match(request_id, /^[a-f0-9]{32}$/);
  assert.deepEqual(settings, reference);
  await openGroup();
  const affine = page.locator('#ft-gyro_nn [value="affine"]');
  await affine.check();
  assert(await start.isDisabled());
  assert.match(await page.locator("#ft-plan").innerText(), /FiLM/);
  await affine.uncheck();
  await seeds.fill(Array.from({length:65}, (_, i) => i).join(","));
  assert(await start.isDisabled());
  assert.match(await page.locator("#ft-plan").innerText(), /64/);
  await seeds.fill("2147483648");
  assert(await start.isDisabled());
  await seeds.fill("12, 13");
  assert.match(await page.locator("#ft-plan").innerText(), /묶음 2개/);
  await Promise.all([page.waitForResponse(r => new URL(r.url()).pathname === "/api/stage9/groups"
    && r.request().method() === "POST"), start.click()]);
  assert.deepEqual(postedGroups[1].seed, [12, 13]);
  assert.equal(postedGroups[1].request_id, expanded[0].request_id);
  await openGroup();
  await seeds.fill("12, 13");
  await page.locator('#ft-form [name="cluster_target"]').selectOption("peer");
  await start.click();
  const dialog = page.locator("dialog[open]");
  await dialog.waitFor();
  assert.equal(await dialog.count(), 1);
  assert.deepEqual(await dialog.locator("li").allTextContents(), ["묶음 · 시드 12","묶음 · 시드 13"]);
  assert.equal(jobs.length, 0);
  await dialog.locator('[data-help-key="confirm-submit"]').click();
  await page.waitForFunction(() => location.hash === "#cluster/jobs/remote1");
  assert.deepEqual(expanded[0].seed, [12,13]);
  assert.deepEqual(jobs.map(j => j.params.seed), [12,13]);
  assert.deepEqual(jobs.map(j => j.request_id), ["1".repeat(32), "2".repeat(32)]);
  assert.deepEqual(errors, []);
}

async function main() {
  const executablePath = process.env.ORBIT_TEST_CHROMIUM;
  const args = executablePath ? ["--in-process-gpu", "--single-process", "--disable-gpu", "--disable-software-rasterizer"] : [];
  const browser = await chromium.launch({executablePath, args});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(8000);
    await test(page);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
