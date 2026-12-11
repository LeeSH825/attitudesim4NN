"use strict";
const assert = require("node:assert/strict");

class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.isConnected = true; this.value = ""; this.dataset = {}; }
  get firstElementChild() { return this.children[0]; }
  setAttribute(key,value) { this[key] = value; }
  showModal() { this.open = true; }
  close() { this.open = false; this.onclose?.(); }
  append(...children) {
    if (this.tag === "select" && !this.children.length) this.value = children[0].value;
    this.children.push(...children);
  }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  before(node) { this.panel = node; }
  remove() { this.isConnected = false; }
  child(tag) { const node = new Element(tag); this.append(node); return node; }
  createTHead() { return this.child("thead"); }
  createTBody() { return this.child("tbody"); }
  insertRow() { return this.child("tr"); }
  insertCell() { return this.child("td"); }
}
global.document = {createElement:tag => new Element(tag), body:new Element("body")};
global.location = {hash:"#workspace"};
global.Option = class { constructor(text,value) { Object.assign(this,{text,value}); } };
global.window = {
  ClusterNodes: {},
  ClusterHelp: {
    mark(node, key) { node.dataset.helpKey = key; return node; },
    reading: () => false,
    refreshContents: (node, ...items) => node.replaceChildren(...items)
  },
  addEventListener() {}, removeEventListener() {}
};
global.crypto ||= require("node:crypto").webcrypto;
/* Load the placement module here. */
const moduleUnderTest = window.ClusterPlacement;
const node = (node_id,draining = false) => ({node_id,label:"노드",display_no:1,draining,state:"online",
  permissions:["execute"],compatible:true,capabilities:{protocol_version:1,job_kinds:["generate"],slots:{generate:{used:0,total:1}}}});

async function run(name) {
  const submit = new Element("button");
  if (name === "result-variants") {
    const root = new Element("main"), controller = new AbortController();
    const variants = [{}, {feature_sources:["oracle_vector"], feature_norm:"spread", injection:"attention"}];
    const children = ["c2", "c5", "c5", "c7", "c7"].map((method, index) => ({method, local_id:String(index)}));
    const job = {kind:"train_group", job_id:"job", status:"succeeded", attempts:[{result:{children}}],
      spec:{params:{training:{filter_variants:variants, start:"calibrated60", gyro_nn:"legacy_uncapped"}}}};
    global.fetch = async () => ({ok:true, json:async () => ({job, assets:[]})});
    await window.ClusterResults.open(root, "job", controller.signal);
    controller.abort();
    const summary = root.children[2].firstElementChild;
    const rows = summary.children.find(n => n.tag === "table").children[1].children;
    assert.deepEqual(rows.map(r => r.children[1].textContent), ["0", "1", "2", "3", "4"]);
    const titles = rows.map(r => r.children[0].textContent);
    const actualStarts = ["원시 60초 초기화 (기존 방식)", "보정값 60초 초기화", "보정값 60초 초기화",
      "원시 60초 초기화 (기존 방식)", "원시 60초 초기화 (기존 방식)"];
    assert.deepEqual(titles, [
      "C2", "C5 · 특징 은닉 · 대조군 없음 · 정규화 60~70초 · 전달 FiLM", "C5 · 특징 참값 벡터 · 대조군 없음 · 정규화 창 전체 · 전달 어텐션 · 진단용",
      "C7 · 특징 은닉 · 대조군 없음 · 정규화 60~70초 · 전달 FiLM", "C7 · 특징 참값 벡터 · 대조군 없음 · 정규화 창 전체 · 전달 어텐션 · 진단용"
    ].map((title, i) => title + " · " + actualStarts[i] + " · 자이로 보정 NN 잔차 CNN (상한 없음)"
      + " · 자이로 CNN 출력 크기 1 / 2 / 5 °/s · 기존 값 · 자세 단위 D 2° · 기존 값" + (i === 0 ? " · 이 모델에는 쓰이지 않음" : "")));
    return;
  }
  if (name === "open-result") {
    const root = new Element("main");
    const signal = new AbortController().signal;
    const asset = {asset_id:"a".repeat(64), local_id:"child", kind:"generation_result", parts:["settings"], available:true};
    const job = {kind:"generate",job_id:"job",status:"succeeded"};
    let refresh, finish;
    global.setTimeout = callback => { refresh = callback; };
    global.fetch = async path => ({ok:true,json:() => path.endsWith("/settings")
      ? new Promise(resolve => { finish = resolve; }) : {job,assets:[asset]}});
    await window.ClusterResults.open(root,"job",signal);
    const article = () => root.children[4].children[0].children[1];
    const read = article().children[1].onclick();
    await Promise.resolve();
    asset.available = false;
    await refresh();
    assert.equal(article().children[1].disabled,true);
    finish({settings:"observed"});
    await read;
    assert.ok(article().children.at(-1).children[0].textContent.includes("observed"));
    asset.available = true;
    await refresh();
    assert.ok(article().children.at(-1).children[0].textContent.includes("observed"));
    asset.asset_id = "b".repeat(64);
    await refresh();
    assert.equal(article().children.at(-1).children.length,0);
    return;
  }
  if (name === "source-test-windows") {
    const trainer = node("trainer"), self = node("local");
    trainer.capabilities.job_kinds.push("train_single", "train_group");
    trainer.capabilities.slots.train = {used:0, total:1};
    const source = {kind:"dataset", asset_id:"a".repeat(64), bytes:10, replicas:[],
      aliases:[{local_id:"data", origin_node_id:"local", display_name:"원본", summary:{test_windows:1}}]};
    const windows = (key, origin, local, sourceId, bytes) => ({kind:"test_windows", asset_id:key.repeat(64), bytes, replicas:[],
      aliases:[{local_id:local, origin_node_id:origin, display_name:"TEST 창", summary:{source_asset_id:sourceId}}]});
    const test = windows("b", "local", "data", source.asset_id, 7);
    const others = [windows("c", "other", "data", source.asset_id, 20), windows("d", "local", "other", source.asset_id, 30),
      windows("e", "local", "data", "f".repeat(64), 40)];
    const catalog = {assets:[source, ...others]};
    const status = {enabled:true, network:true, session:true, node_id:"local"};
    window.ClusterNodes.initialStatus = Promise.resolve(status);
    const replies = {status, nodes:{nodes:[self,trainer]}, "catalog?limit=100":catalog};
    global.fetch = async path => ({ok:true, json:async () => replies[path.slice("/api/cluster/".length)]});
    for (const kind of ["train_single", "train_group"]) {
      const p = moduleUnderTest.mount(submit,kind); await p.ready;
      const option = p.target.children[1];
      p.target.value = trainer.node_id;
      assert.equal(option.disabled,true);
      assert.match(option.text,/TEST 평가 미지원/);
      const group = kind === "train_group";
      const request = {source_kind:"dataset", source_id:"data", profile:"common", ...(group ? {methods:["c3"]} : {mode:"raw"})};
      const preview = group ? [{payload:request, name:"묶음", filter_count:1, jobs:[{method:"c3"}]}] : null;
      await assert.rejects(moduleUnderTest.intercept(submit,request,null,preview), /TEST 평가 미지원/);
      trainer.capabilities.job_kinds.push("evaluate_test");
      const supported = moduleUnderTest.mount(submit,kind); await supported.ready;
      assert.equal(supported.target.children[1].disabled,false);
      supported.target.value = trainer.node_id;
      await assert.rejects(moduleUnderTest.intercept(submit,request,null,preview), /TEST 창 공유가 아직 준비되지 않았습니다/);
      assert.equal(supported.dialog,undefined);
      catalog.assets.push(test);
      await moduleUnderTest.intercept(submit,request,null,preview);
      assert.equal(supported.dialog.open,true);
      assert.ok(supported.dialog.children.some(c => c.textContent === "다운로드 예상 크기 · 17 바이트"));
      const inputs = supported.dialog.children.flatMap(c => (c.children || []).filter(n => n.tag === "code").map(n => n.title));
      assert.deepEqual(inputs, [source.asset_id, test.asset_id]);
      supported.dialog.close();
      catalog.assets.pop();
      trainer.capabilities.job_kinds.pop();
    }
    return;
  }
  if (name === "bytes") {
    const obj = (bytes,dependencies,replicas) => ({bytes,dependencies,replicas});
    const here = [{node_id:"target",availability:"confirmed"}];
    const rows = new Map([["root",obj(10,{a:"a",b:"b"},[])],["a",obj(20,{shared:"c"},here)],
      ["b",obj(30,{shared:"c"},[])],["c",obj(40,{},[])]]);
    assert.equal(moduleUnderTest.estimatedBytes(rows,["root"],"target"),80);
    assert.equal(moduleUnderTest.estimatedBytes(rows,["root"],"elsewhere"),100);
    assert.equal(moduleUnderTest.estimatedBytes(rows,["root"],"target",new Set(["root","b","c"])),0);
    for (const row of rows.values()) row.replicas = here;
    assert.equal(moduleUnderTest.estimatedBytes(rows,["root"],"target"),0);
    assert.throws(() => moduleUnderTest.estimatedBytes(new Map(),["missing"],"target"));
    return;
  }
  if (name === "off") {
    let requests = 0;
    global.fetch = () => { requests++; throw new Error("unexpected request"); };
    for (const status of [{enabled:false},null]) {
      window.ClusterNodes.initialStatus = Promise.resolve(status);
      for (const kind of ["generate","train_group","train_single"]) {
        const placement = moduleUnderTest.mount(submit,kind);
        await placement.ready;
        assert.equal(submit.panel,undefined);
        const request = Object.freeze({name:"기존 실행"});
        assert.equal(moduleUnderTest.intercept(submit,request),null);
        assert.deepEqual(await moduleUnderTest.sources(placement,[{id:"local"}]),[{id:"local"}]);
      }
    }
    assert.equal(requests,0);
    return;
  }
  if (name === "queue" || name === "blocked" || name === "local-input") {
    const here = node("local"), remote = node("remote");
    const status = {enabled:true,network:true,session:true,node_id:"local"};
    window.ClusterNodes.initialStatus = Promise.resolve(status);
    const asset = {asset_id:"a".repeat(64),bytes:42,replicas:[]};
    const alias = {display_name:"A",origin_node_id:"remote",local_id:"A"};
    const responses = {status,nodes:{nodes:[here,remote]},"catalog?limit=100":{assets:[asset]},
      cache:{items:[]},session:{},jobs:{job_id:"b".repeat(32)}};
    const posts = [];
    global.fetch = async (path,opts) => {
      if (path === "/api/cluster/jobs" && opts.method === "POST") posts.push(JSON.parse(opts.body));
      return {ok:true,json:async () => responses[path.slice("/api/cluster/".length)]};
    };
    if (name === "blocked") {
      for (const changes of [{draining:true}, {compatible:false}, {duplicate_session:true}]) {
        Object.assign(remote,node("remote"),{duplicate_session:false},changes);
        const p = moduleUnderTest.mount(submit,"generate"); await p.ready;
        assert.equal(p.target.children[1].disabled,true);
        p.target.value = "remote";
        await assert.rejects(moduleUnderTest.intercept(submit,{}));
        assert.equal(p.dialog,undefined);
      }
      Object.assign(remote, node("remote"), {duplicate_session:false, train_wait_reason:"target_training_unavailable"});
      remote.capabilities.training = {state:"unavailable", reason:"torch_dll_failed"};
      here.train_wait_reason = remote.train_wait_reason;
      here.capabilities.training = remote.capabilities.training;
      for (const kind of ["train_group", "train_single"]) {
        const p = moduleUnderTest.mount(submit,kind); await p.ready;
        assert.equal(moduleUnderTest.waitReason(remote,kind),"target_training_unavailable");
        for (const option of p.target.children) {
          assert.equal(option.disabled,true);
          assert.match(option.text,/학습 불가 · 학습 프로세스가 PyTorch를 불러오지 못했습니다/);
          p.target.value = option.value;
          await assert.rejects(moduleUnderTest.intercept(submit,{}), /DLL 초기화 실패/);
        }
      }
      assert.equal(moduleUnderTest.waitReason(remote,"generate"),null);
      assert.equal(posts.length,0);
      return;
    }
    if (name === "local-input") {
      here.capabilities.job_kinds.push("train_single","evaluate_test");
      here.capabilities.slots.train = {used:1,total:1};
      responses["catalog?limit=100"].assets.push({kind:"test_windows",asset_id:"c".repeat(64),bytes:5,replicas:[],
        aliases:[{...alias, summary:{source_asset_id:asset.asset_id}}]});
    }
    for (const [reason, label] of (name === "queue" ? [
      ["target_busy","작업 슬롯 사용 중"], ["target_resources","계산 자원 부족"], ["target_offline","오프라인"]
    ] : [["target_busy","작업 슬롯 사용 중"]])) {
      remote.generate_wait_reason = reason;
      remote.state = reason === "target_offline" ? "offline" : "online";
      if (reason === "target_offline") {
        remote.capabilities = null;
        remote.compatible = false;
      }
      const p = moduleUnderTest.mount(submit,name === "queue" ? "generate" : "train_single"); await p.ready;
      const option = p.target.children[name === "queue" ? 1 : 0];
      assert.ok(!option.disabled);
      const notice = "지금은 대기합니다: " + label;
      assert.ok(option.text.includes(notice));
      p.target.value = option.value;
      const request = name === "local-input" ? {source_kind:"dataset", mode:"frozen", start:"direct", profile:"common"} : {source_kind:"dataset"};
      await moduleUnderTest.intercept(submit,request, {asset_id:asset.asset_id,alias});
      assert.equal(p.dialog.open,true);
      assert.ok(p.dialog.children.some(c => c.textContent === notice));
      await p.dialog.children.find(c => c.textContent === "제출").onclick();
      assert.equal(posts.at(-1).target_node_id,name === "queue" ? "remote" : "local");
    }
    return;
  }
  assert.equal(name,"default");
  const status = {enabled:true,network:true,session:true,node_id:"local"};
  window.ClusterNodes.initialStatus = Promise.resolve(status);
  const data = {status,nodes:{nodes:[node("local"),node("remote"),node("drained",true)]},"catalog?limit=100":{assets:[]}};
  global.fetch = path => Promise.resolve({ok:true,json:async () => data[path.slice("/api/cluster/".length)]});
  let p = moduleUnderTest.mount(submit,"generate"); await p.ready;
  const options = p.target.children;
  assert.equal(options[0].text,"이 PC"); assert.equal(p.target.value,"");
  assert.equal(options[2].disabled,true);
  const trainNode = node("trainer");
  trainNode.capabilities.job_kinds.push("train_single");
  trainNode.capabilities.slots.train = {used:0,total:1};
  trainNode.train_wait_reason = "waiting_claim";
  assert.equal(moduleUnderTest.waitReason(trainNode,"train_single"),"target_no_test_evaluation");
  trainNode.capabilities.job_kinds.push("evaluate_test");
  assert.equal(moduleUnderTest.waitReason(trainNode,"train_single"),null);
  p.target.value = options[1].value;
  p = moduleUnderTest.mount(submit,"generate"); await p.ready;
  assert.equal(p.target.value,"");
  assert.equal(moduleUnderTest.intercept(submit,{}),null);
}
run(process.argv[2]).catch(err => { process.stderr.write(err.message); process.exitCode = 1; });
