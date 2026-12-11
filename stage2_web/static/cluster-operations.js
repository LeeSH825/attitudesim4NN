"use strict";

window.ClusterOperations = (() => {
  const when = seconds => seconds == null ? "미상" : new Date(typeof seconds === "number" ? seconds * 1000 : seconds).toLocaleString("ko-KR");
  function expiry(time, instruction) {
    if (!Number.isFinite(time)) return null;
    const remaining = time - Date.now() / 1000;
    return when(time) + (remaining < 0 ? " · 만료 오류 · " + instruction :
      remaining <= 30 * 86400 ? " · 30일 이내 만료 경고 · " + instruction : "");
  }
  function certificates(record) {
    return [
      ["node-expiry", "노드 인증서 만료",expiry(record.node_expires_at,"노드의 인증서 갱신을 실행하세요.")],
      ["tls-expiry", "조정자 TLS 인증서 만료",expiry(record.tls_expires_at,"조정자 관리자가 TLS 인증서를 갱신하세요.")],
      ["ca-expiry", "CA 인증서 만료",expiry(record.ca_expires_at,"조정자 관리자와 새 CA로의 신뢰 재설정을 준비하세요.")]
    ];
  }
  function counts(record) {
    return "실행 " + (record.active_attempts ?? "미상") + "건 · 전송 " + (record.active_transfers ?? "미상") + "건";
  }
  function nodeRows(record) {
    return [["compatibility", "조정자 기준 호환", record.compatible == null ? "미상" : record.compatible ? "호환" : "비호환"],
      ["accepting", "신규 접수",record.draining ? "중지 (drain)" : "허용"],["remaining", "남은 작업",counts(record)],...certificates(record)];
  }
  const recoveryLabels = {witness_ahead:"증인 순번 앞섬",witness_conflict:"같은 순번의 체인 충돌",
    missing_witness:"증인 미보고", unreconciled:"미확정", conflict:"충돌", restored:"복구 완료", pending:"복구 예정",
    planned:"복구 예정", receipt_conflict:"영수증 충돌", issuer_missing:"제출자 근거 없음", submission_unconfirmed:"접수 미확정",
    node_unreported:"노드 미보고", attempt_unconfirmed:"시도 미확정", permission_denied:"권한 없음",
    missing_sequence:"원장 순번 누락", entry_hash:"원장 항목 해시 불일치", invalid_entry:"원장 항목 형식 오류",
    network_or_generation:"원장의 네트워크 또는 운영 세대 불일치", chain_hash:"원장 체인 해시 불일치",
    retired_authority:"이미 교체한 CA · 신뢰 재설정 필요", unrecorded_certificate:"복원 원장에 없는 인증서",
    cancellation_unconfirmed:"취소 여부 미확정", cancellation_conflict:"취소와 실행 영수증 충돌",
    discarded:"버림", resubmit_allowed:"재제출 허용", normal:"정상", recovering:"복구 중", resumed:"기존 신뢰로 재개", reset:"신뢰 재설정", valid:"정상"};
  function recoveryView(card, data, tools) {
    const {el,button,request} = tools;
    const info = (key, value) => window.ClusterHelp.mark(el("p", value), key);
    card.replaceChildren(el("h2","복구"));
    card.append(info("recovery-state","상태 · " + (recoveryLabels[data.state] || data.state)));
    if (data.state === "normal") return;
    card.append(info("restored-seq","복원 원장 순번 · " + data.seq),el("code",data.chain_sha256),
      info("chain","체인 판정 · " + (recoveryLabels[data.reason] || data.reason || "정상")));
    if (data.ca_fingerprint) card.append(info("ca","CA SHA-256 지문"),el("code",data.ca_fingerprint));
    for (const witness of data.witnesses || []) {
      card.append(info("witness",["증인",witness.node_id,witness.fingerprint,"순번 " + witness.seq,when(witness.received_at),
        recoveryLabels[witness.reason] || witness.reason || "조정자와 일치"].join(" · ")));
    }
    for (const node of data.missing || []) {
      card.append(info("missing","미보고 · " + node.label + " · " + node.node_id),button("revoke-missing", "미보고 노드 폐기",() => {
        if (confirm(node.label + " 노드의 모든 인증서를 폐기할까요?")) return request("revoke",{node_id:node.node_id});
      }));
    }
    for (const row of data.receipts || []) {
      card.append(info("receipt",["영수증",row.job_id,recoveryLabels[row.state] || row.state,recoveryLabels[row.reason] || row.reason].filter(Boolean).join(" · ")));
      if (row.state === "unreconciled") {
        for (const [decision,key,label] of [["discard","discard","버림"],["allow_resubmit","allow-resubmit","재제출 허용"]]) {
          card.append(button(key,label,() => {
            if (confirm(row.job_id + " · " + label + " 처리할까요?")) return request("recovery/resolve",{job_id:row.job_id,decision});
          }));
        }
      }
    }
    if (data.state === "recovering") {
      const resume = button("resume-trust", "기존 신뢰로 재개",() => request("recovery/resume",{}));
      resume.disabled = !data.can_resume;
      card.append(resume,button("reset-trust", "신뢰 재설정",() => {
        if (confirm("새 CA를 만들고 모든 노드의 재가입을 요구할까요?")) return request("recovery/reset",{});
      }));
    }
  }
  async function refresh(target, status, tools, current) {
    const {el,section,details,button,request} = tools;
    const d = status.deployment;
    if (d && !window.ClusterHelp.reading(target.identity)) {
      target.identity.append(details([["app-version", "앱 버전",d.app_version],["protocol", "프로토콜",d.protocol_version],
        ["job-kinds", "지원 작업",d.job_kinds?.map(kind => ({evaluate_valid:"이전 실행의 검증 기록", evaluate_model:"저장된 모델 평가", evaluate_test:"노드 TEST 평가"}[kind] || kind)).join(" · ")],["coord-schema", "조정자 DB 스키마",d.coordinator_schema],["agent-schema", "에이전트 DB 스키마",d.agent_schema],
        ["cache-path", "캐시 폴더",status.cache_dir || d.cache_dir],["backup-path", "백업 폴더",status.backups_dir || d.backups_dir],
        ["accepting", "신규 접수",d.local_drain || d.admin_drain ? "중지 (drain)" : "허용"],["remaining", "남은 작업",counts(d)],...certificates(d)]));
      target.identity.append(button(d.local_drain ? "local-resume" : "local-stop", d.local_drain ? "이 PC의 신규 접수 재개" : "이 PC의 신규 접수 중지",
        () => request("drain",{enabled:!d.local_drain})),el("p","업데이트나 재시작 전에 신규 접수를 중지하고 실행·전송이 모두 0건이 된 뒤 닫으세요."));
    }
    if (status.role !== "coordinator") return;
    if (!target.backup?.isConnected) {
      target.backup = section("조정자 백업");
      target.backup.append(el("p","CA 개인 키가 있는 키 폴더를 별도로 보호해 보관하세요."),
        button("backup", "조정자 백업",() => request("backup",{})),button("renew-tls", "조정자 TLS 인증서 갱신",() => request("renew-tls",{})));
      target.backups = el("div");
      target.backup.append(target.backups);
      target.recovery = section("복구");
      target.content.append(target.backup,target.recovery);
    }
    const [backups,recovery] = await Promise.all([request("backups"),request("recovery")]);
    if (!current()) return;
    target.backups.replaceChildren(...backups.backups.map(b => el("p",
      [b.name,when(b.created_at),"스키마 " + b.schema_version,"원장 순번 " + b.seq,b.sha256].join(" · "))));
    if (!window.ClusterHelp.reading(target.recovery)) recoveryView(target.recovery,recovery,tools);
  }
  return {refresh,nodeRows};
})();
