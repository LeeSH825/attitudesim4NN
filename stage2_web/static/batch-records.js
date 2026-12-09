"use strict";

window.BatchRecords = (function batchRecords(){
  const splits = ["TRAIN", "VALID", "TEST"];
  const statusLabels = {queued: "대기 중", running: "생성 중", paused: "일시 정지", failed: "실패", done: "완료", pending: "등록 예정", cancelled: "취소"};
  const label = status => statusLabels[status] || status;
  const endpoint = id => "/api/batches/" + encodeURIComponent(id);
  const managementLink = id => "#collections/batch/" + encodeURIComponent(id);
  const actionBusy = new Set();

  function title(record) {
    return `${record.name} · 일괄 생성 ${fmt(record.counts.total)}개`;
  }

  function orderLabel(plan) {
    return plan.split_order === "chronological" ? "UTC 시간순" : `시드로 섞기 · 분할 시드 ${fmt(plan.split_seed)}`;
  }

  function utc(iso) { return String(iso || "").replace("T", " ").replace(/(?:\.0+)?(?:Z|\+00:00)$/, " UTC"); }

  function visibilityLabel(rule) {
    const slew = rule.slew_s != null ? ` · 진입·복귀 각 ${fmt(rule.slew_s)}초` : "";
    const contact = rule.min_contact_s != null ? ` · ${fmt(rule.min_contact_s)}초 미만 구간 건너뜀` : "";
    return `${rule.station_id} · ${fmt(rule.min_elevation_deg)}° 이상${slew}${contact}`;
  }

  function pager(index, pages) {
    if (pages <= 1) return "";
    return `<div class="dc-actions"><button type="button" data-page="${index - 1}" class="mini-button" ${index === 0 ? "disabled" : ""}>이전</button>
      <span>${fmt(index + 1)} / ${fmt(pages)}</span><button type="button" data-page="${index + 1}" class="mini-button" ${index === pages - 1 ? "disabled" : ""}>다음</button></div>`;
  }

  function jobs(record, highlight) {
    const {index, size, pages} = record.page;
    return `<div class="batch-job-list"><ul>${record.jobs.map((j, i) => {
      const text = record.plan?.gracefo_replay ? `실현 ${j.replica_index}` : `${j.scenario_index}번 시나리오 · 센서 잡음 생성 ${j.replica_index}회차`;
      const selected = highlight === index * size + i;
      const link = j.id && ["queued", "running", "done", "failed"].includes(j.status)
        ? `<a href="#history/${encodeURIComponent(j.id)}" ${selected && state.selected === j.id ? 'aria-current="page"' : ""}>${esc(text)}</a>` : esc(text);
      return `<li class="${selected ? "active" : ""}"><span>${link}${j.error ? `<small>${esc(j.error)}</small>` : ""}</span><span>${esc(label(j.status))}</span></li>`;
    }).join("")}</ul>${pager(index, pages)}</div>`;
  }

  function recordDetail(host, record, options) {
    const {view, onPage, onRefresh, onDelete, onSplit, highlight} = options;
    const plan = record.plan, c = record.counts;
    const retryCancelled = record.status === "cancelled" && plan?.gracefo_replay && !c.running;
    const action = retryCancelled ? ["retry", "취소한 합성 다시 시도"] : {failed: ["retry", "실패한 작업 다시 시도"], paused: ["resume", "생성 계속"], running: ["pause", "추가 실행 일시 정지"], queued: ["pause", "추가 실행 일시 정지"]}[record.status];
    const disabled = actionBusy.has(record.id) ? "disabled" : "";
    const collectionId = encodeURIComponent(record.collection_id || "");
    const remove = onDelete && !record.remote && !record.cluster
      ? '<button class="delete-trigger" type="button" data-remove>묶음 삭제</button>' : "";
    const members = jobs(record, highlight);
    const markup = (options.history ? members + remove : `
      <div class="batch-progress-head"><strong>${esc(label(record.status))}</strong><span>완료 ${fmt(c.done)} / ${fmt(c.total)}</span></div>
      <progress max="${esc(c.total || 1)}" value="${esc(c.done)}" aria-label="완료된 실행"></progress>
      <p class="hint">실행 중 ${fmt(c.running)} · 대기 ${fmt(c.queued + c.pending)} · 실패 ${fmt(c.failed)}</p>
      ${record.error ? `<p class="history-notice error">${esc(record.error)}</p>` : ""}
      ${record.withheld ? `<p class="hint">다른 PC가 맡긴 묶음입니다. 노드 네트워크가 이 작업을 확인할 때까지 기다립니다. 이 PC에서 바로 이어서 생성하려면 일시 정지한 뒤 생성 계속을 누르세요.</p>` : ""}
      <div class="dc-actions">${action ? `<button class="button secondary" type="button" data-batch-action="${action[0]}" ${disabled}>${action[1]}</button>` : ""}
      ${["queued", "running", "paused", "failed"].includes(record.status) ? `<button class="button secondary" type="button" data-batch-action="cancel" ${disabled}>생성 중단</button>` : ""}
      ${record.collection_id ? `<a class="button secondary" href="#collections/version/${collectionId}">저장된 분할 보기</a>
        <a class="button secondary" href="/api/collections/${collectionId}/training-index.csv" download>학습 인덱스 CSV</a>
        <a class="button secondary" href="#filter/collection/${collectionId}">필터 RMSE 평가</a>
        <a class="button secondary" href="#experiments/collection/${collectionId}">실험 비교</a>` : ""}
      ${onSplit && !plan?.gracefo_replay ? '<button class="button secondary" type="button" data-split>이 묶음으로 새 분할 만들기</button>' : ""}${remove}</div>
      ${plan ? `<details data-section="plan" class="dc-groups" ${view.plan ? "open" : ""}><summary>저장한 생성 계획</summary>
        <dl class="batch-base-list">${(plan.gracefo_replay ? [
          ["원본 실측 묶음", plan.source_id], ["프로파일", plan.profile], ["난수 시드", plan.sensor_seed],
          ["실현 수", plan.replicas], ["분할 방식", "실측 묶음의 고정 분할"]
        ] : [
          ["생성 범위", `${utc(plan.first_utc)} ~ ${utc(plan.end_utc)}`],
          ["실행 구성", `${fmt(plan.count)}개 시나리오 × 센서 잡음 생성 ${fmt(plan.replicas)}회`],
          ["길이·간격", `실행 ${fmt(plan.duration_s)}초 · 시작 간격 ${fmt(plan.spacing_s)}초 · 창 ${fmt(plan.window_s)}초`],
          ["센서 시드", `${fmt(plan.sensor_seed)} ~ ${fmt(plan.last_sensor_seed)}`],
          ["분할 방식", orderLabel(plan)],
          ...(plan.station_visibility ? [["지상국 지향 조건", visibilityLabel(plan.station_visibility)]] : []),
          ["분할 비율", splits.map(s => `${s} ${fmt(plan.ratios[s])}%`).join(" · ")],
          ...(plan.attitude_repeat?.period_s ? [["첫 반복 주기", `${fmt(plan.attitude_repeat.period_s)}초`]] : [])
        ]).map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl></details>` : ""}
      ${c.total ? `<details data-section="jobs" class="dc-groups" ${view.jobs ? "open" : ""}><summary>실행별 진행 상태 (${fmt(c.total)}개)</summary>${members}</details>` : ""}`)
      + '<p class="history-notice error" role="status"></p>';
    if (host.batchMarkup !== markup || !host.firstElementChild) {
      host.innerHTML = markup;
      host.batchMarkup = markup;
    }
    for (const section of host.querySelectorAll("details[data-section]")) {
      section.ontoggle = () => { if (host.contains(section)) view[section.dataset.section] = section.open; };
    }
    host.onclick = async event => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.hasAttribute("data-page")) return onPage(Number(button.dataset.page));
      if (button.hasAttribute("data-split")) return onSplit(record.id);
      if (button.hasAttribute("data-remove")) return deletion(record, options);
      const action = button.dataset.batchAction;
      if (!action || actionBusy.has(record.id)) return;
      if (action === "cancel" && !confirm(plan?.gracefo_replay ? "진행 중인 실현과 남은 합성 생성을 중단할까요? 완료된 실현은 보관합니다."
        : "남은 실행을 더 등록하지 않고 이 묶음을 중단할까요? 이미 생성 중인 실행은 끝까지 진행되고, 중단한 묶음은 다시 이어갈 수 없습니다.")) return;
      actionBusy.add(record.id);
      host.querySelectorAll("[data-batch-action]").forEach(b => { b.disabled = true; });
      try {
        await api(`${endpoint(record.id)}/${action}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
        actionBusy.delete(record.id);
        await onRefresh(record.id);
      } catch (error) {
        host.querySelector('[role="status"]').textContent = error.message;
      } finally {
        actionBusy.delete(record.id);
        host.querySelectorAll("[data-batch-action]").forEach(b => { b.disabled = false; });
      }
    };
  }

  function list(options) {
    const views = new Map();
    function view(id) {
      if (!views.has(id)) views.set(id, {page: 0, open: false, revision: 0});
      return views.get(id);
    }
    function row(record) {
      const v = view(record.id), c = record.counts, plan = record.plan_summary || record.plan;
      v.summary = record;
      if (record.deleting) {
        v.open = false;
        v.located = null;
        v.revision++;
      }
      const detailsId = (options.history ? "history-members-" : "collection-batch-") + record.id;
      return `<div class="batch-row" data-batch="${esc(record.id)}"><button type="button" class="job-item" data-expand
        aria-expanded="${v.open}" aria-controls="${esc(detailsId)}" ${record.deleting ? "disabled" : ""}><strong>${esc(title(record))}</strong>
        <span class="job-meta"><span>일괄 생성 · 완료 ${fmt(c.done)} / ${fmt(c.total)}</span>
        <span class="badge ${esc(record.status)}">${esc(record.deleting ? "삭제 중" : label(record.status))}</span></span>
        <span class="job-meta">등록 ${esc(timestamp(record.created_at))}${record.remote || record.cluster ? " · 다른 PC가 맡긴 묶음" : ""}</span>
        ${!options.history && plan ? `<span class="job-meta">시나리오 ${fmt(plan.count)}개 × 센서 잡음 ${fmt(plan.replicas)}회 · 실행 ${fmt(plan.duration_s)}초 · 시간창 ${fmt(plan.window_s)}초${record.bytes != null ? ` · ${esc(sizeText(record.bytes))}` : ""}</span>
        <progress aria-label="완료된 실행" max="${esc(c.total || 1)}" value="${esc(c.done)}"></progress>` : ""}</button>
        ${record.deleting && options.onDelete && !record.remote && !record.cluster ? '<button type="button" class="delete-trigger" data-remove>묶음 삭제</button>' : ""}
        <div class="batch-record" id="${esc(detailsId)}" ${v.open ? "" : "hidden"}></div></div>`;
    }
    async function bind(host) {
      await Promise.all([...host.querySelectorAll(".batch-row")].map(async section => {
        const id = section.dataset.batch, v = view(id);
        const target = section.querySelector(".batch-record"), toggle = section.querySelector("[data-expand]");
        const retry = section.querySelector(":scope > [data-remove]");
        if (retry) retry.onclick = () => deletion(v.summary, options);
        async function show() {
          const ticket = ++v.revision;
          toggle.setAttribute("aria-expanded", String(v.open));
          target.hidden = !v.open;
          if (!v.open) return;
          if (!target.childElementCount) target.textContent = "실행별 진행 상태를 불러오는 중…";
          try {
            const record = v.located || await api(`${endpoint(id)}?page=${v.page}`);
            if (!section.isConnected || v.revision !== ticket) return;
            v.located = null;
            v.page = record.page.index;
            recordDetail(target, record, {...options, view: v,
              highlight: options.history && v.member === state.selected ? v.highlight : null,
              onPage: page => { v.page = page; return show(); }});
          } catch (err) {
            if (ticket === v.revision) target.textContent = err.message;
          }
        }
        toggle.onclick = () => { v.open = !v.open; show(); };
        if (v.open) await show();
      }));
    }
    function locate(record, member) {
      Object.assign(view(record.id), {open: true, page: record.page.index, located: record,
        highlight: record.member_index, member});
    }
    function render(host, markup) {
      const template = document.createElement("template");
      template.innerHTML = markup;
      const old = new Map([...host.querySelectorAll(":scope > [data-batch]")].map(el => [el.dataset.batch, el]));
      let position = host.firstElementChild;
      for (const next of [...template.content.children]) {
        let existing = old.get(next.dataset.batch);
        if (existing && existing.querySelector("[data-expand]").disabled !== next.querySelector("[data-expand]").disabled) {
          existing.replaceWith(next);
          if (position === existing) position = next;
          existing = next;
        }
        if (existing) {
          const previous = existing.querySelector("[data-expand]"), updated = next.querySelector("[data-expand]");
          if (previous.innerHTML !== updated.innerHTML) previous.innerHTML = updated.innerHTML;
          previous.disabled = updated.disabled;
          previous.setAttribute("aria-expanded", updated.getAttribute("aria-expanded"));
        }
        const element = existing || (position?.isEqualNode(next) ? position : next);
        if (position !== element) host.insertBefore(element, position);
        position = element.nextElementSibling;
      }
      while (position) {
        const after = position.nextElementSibling;
        position.remove();
        position = after;
      }
      return bind(host);
    }
    return {row, render, locate, expand(id) { view(id).open = true; }};
  }

  async function deletion(record, {onDelete, onRefresh}) {
    const dialog = get("batch-delete-dialog"), body = get("batch-delete-content");
    const confirmButton = get("batch-delete-confirm");
    const cancel = dialog.querySelector("[autofocus]");
    const labels = {version: "저장 버전", training: "학습 기록", experiment: "필터 분석 실험", generating: "생성 중", reading: "읽는 중", remote_batch: "다른 PC가 맡긴 묶음"};
    const token = Symbol();
    let pending = false;
    dialog.request = token;
    dialog.oncancel = event => { if (pending) event.preventDefault(); };
    confirmButton.disabled = false;
    confirmButton.textContent = "묶음 삭제";
    confirmButton.hidden = true;
    cancel.disabled = false;
    body.textContent = "삭제할 항목을 확인하는 중…";
    function restoreFocus() {
      const scope = location.hash.startsWith("#history") ? get("job-list")
        : location.hash.startsWith("#collections") ? get("dc-batch-list") : null;
      if (!scope) return;
      const row = scope.querySelector(`[data-batch="${CSS.escape(record.id)}"]`);
      const button = row?.querySelector("[data-remove]");
      const target = button && !button.closest("[hidden]") ? button : row?.querySelector("[data-expand]");
      (target || (scope.id === "job-list" ? get("refresh") : get("dc-refresh")))?.focus();
    }
    dialog.onclose = () => {
      dialog.request = null;
      restoreFocus();
    };
    dialog.showModal();
    async function check() {
      try {
        const value = await api(`${endpoint(record.id)}/delete-check`);
        if (dialog.request !== token) return;
        const blockers = value.blockers || [];
        body.innerHTML = `<p><strong>${esc(record.name)}</strong> · 실행 ${fmt(value.runs)}개${value.bytes != null ? ` · ${esc(sizeText(value.bytes))}` : ""}</p>
          ${value.resuming ? '<p role="status">' + esc(value.message) + '</p>' : ""}
          ${value.versions.length && value.versions.some(v => v.name == null) ? '<p>함께 지워지는 저장 버전 ' + fmt(value.versions.length) + '개</p>' :
            value.versions.length ? `<h3>함께 지워지는 저장 버전</h3><ul>${value.versions.map(v => `<li>${esc(v.name)} · v${esc(v.version)}</li>`).join("")}</ul>` : ""}
          ${Object.entries(labels).map(([kind, name]) => {
            const items = blockers.filter(b => b.kind === kind);
            return items.length ? `<h3>${name}</h3><ul>${items.map(b => `<li>${b.link?.startsWith("#") ? `<a href="${esc(b.link)}">${esc(b.name)}</a>` : esc(b.name)}</li>`).join("")}</ul>` : "";
          }).join("")}
          ${value.can_delete ? `<p>삭제한 묶음은 복구할 수 없습니다.</p>${value.shared ? "<p>다른 PC의 목록에서도 사라집니다.</p>" : ""}` : ""}`;
        confirmButton.hidden = !value.can_delete;
        cancel.textContent = value.can_delete ? "취소" : "닫기";
        return value;
      } catch (error) {
        if (dialog.request === token) body.textContent = error.message;
      }
    }
    cancel.textContent = "취소";
    body.onclick = event => { if (pending) event.preventDefault(); else if (event.target.closest("a")) dialog.close(); };
    confirmButton.onclick = async () => {
      if (confirmButton.disabled || dialog.request !== token) return;
      pending = true;
      confirmButton.disabled = true;
      cancel.disabled = true;
      confirmButton.textContent = "삭제 중…";
      try {
        await api(endpoint(record.id), {method: "DELETE"});
        if (dialog.request === token) dialog.close();
        await onDelete(record.id);
        if (document.activeElement === document.body) restoreFocus();
      } catch (error) {
        if (dialog.request !== token) return;
        confirmButton.hidden = true;
        if (error.status === 409) {
          const current = await check();
          if (current?.resuming) await onRefresh();
        } else body.textContent = error.message;
      } finally {
        pending = false;
        if (dialog.request === token) {
          cancel.disabled = false;
          confirmButton.disabled = false;
          confirmButton.textContent = "묶음 삭제";
        }
      }
    };
    await check();
  }

  return {list, recordDetail, title, label, pager, managementLink, orderLabel, utc, visibilityLabel};
})();
