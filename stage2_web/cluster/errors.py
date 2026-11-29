"""클러스터 HTTP 오류. 요청 본문이나 비밀 값을 예외에 보관하지 않는다."""

MESSAGES = {
    "invite_unknown": "등록되지 않은 초대입니다.",
    "invite_expired": "초대가 만료되었습니다.",
    "invite_consumed": "이미 사용한 초대입니다.",
    "invite_revoked": "취소된 초대입니다.",
    "enrollment_rejected": "가입 요청이 거절되었습니다.",
    "ca_fingerprint_mismatch": "받은 CA 지문과 입력한 지문이 다릅니다.",
    "certificate_revoked": "폐기된 인증서입니다.",
    "certificate_unknown": "등록되지 않은 인증서입니다.",
    "certificate_mismatch": "인증서의 노드 신원이 등록 기록과 다릅니다.",
    "client_certificate_required": "노드 인증서가 필요합니다.",
    "permission_denied": "이 노드에 요청을 수행할 권한이 없습니다.",
    "unknown_asset": "해당 해시의 자산을 찾을 수 없습니다.",
    "unsupported_kind": "이 종류의 자산은 입력으로 전송할 수 없습니다.",
    "asset_in_use": "사용 중인 캐시 사본입니다. 읽기가 끝난 뒤 제거하세요.",
    "invalid_cache_dir": "캐시 경로를 확인하세요. 데이터·실행 기록·개인 키 폴더와 분리된 절대 경로가 필요합니다.",
    "provider_certificate_outdated": "공급을 시작하려면 노드 인증서를 갱신하세요.",
    "provider_unavailable": "저장한 공급자 주소와 포트를 열 수 없습니다.",
    "provider_unreachable": "공급자에 연결할 수 없습니다.",
    "provider_not_authorized": "공급자가 비활성 상태이거나 전송할 권한이 없습니다.",
    "revocation_unknown": "조정자에서 전송권의 폐기 상태를 확인할 수 없습니다.",
    "grant_unknown": "등록된 전송권을 찾을 수 없습니다.",
    "grant_mismatch": "이 요청에 사용할 수 있는 전송권이 아닙니다.",
    "grant_expired": "전송권이 만료되었습니다.",
    "asset_busy": "원본 파일이 사용 중입니다.",
    "asset_changed": "원본 파일이 변경되어 다시 확인하고 있습니다.",
    "cache_busy": "캐시 파일이 사용 중입니다.",
    "limit_exceeded": "전송할 입력이 파일 또는 배열 상한을 초과했습니다.",
    "insufficient_space": "검증 캐시의 저장 공간이 부족합니다.",
    "inventory_resync": "인벤토리 전체 스냅샷이 필요합니다.",
    "asset_conflict": "같은 자산 ID에 서로 다른 메타데이터가 있습니다.",
    "catalog_entry_too_large": "단일 목록 항목이 응답 크기 한도를 넘었습니다.",
    "invalid_witness": "서명된 보안 원장 순번을 검증하지 못했습니다.",
    "unsupported_protocol": "지원하지 않는 노드 프로토콜 버전입니다.",
    "csrf_failed": "운영자 요청 확인에 실패했습니다. 다시 로그인하세요.",
    "operator_session_required": "로컬 운영자 로그인이 필요합니다.",
    "origin_rejected": "이 PC의 같은 출처 웹 페이지에서 요청하세요.",
    "not_implemented": "분산 작업 제출은 4단계에서 지원합니다.",
    "invalid_request": "요청 형식이나 값을 확인하세요.",
    "not_found": "요청한 클러스터 경로를 찾을 수 없습니다.",
    "login_invalid": "로그인 코드가 올바르지 않거나 이미 사용되었습니다.",
    "cluster_unavailable": "클러스터를 시작하지 못했습니다. 로컬 상태를 확인하세요.",
    "coordinator_untrusted": "조정자 인증서를 이 네트워크의 CA와 주소로 확인하지 못했습니다.",
    "coordinator_unreachable": "조정자에 연결할 수 없습니다.",
    "listener_unavailable": "저장한 주소와 포트에서 조정자 리스너를 열 수 없습니다.",
    "cluster_state_incomplete": "구성된 조정자의 상태 또는 키가 누락되었습니다.",
    "invalid_identity": "로컬에 저장된 노드 키 정보를 확인하세요.",
    "insecure_key_permissions": "이 PC의 개인 키 소유자와 접근 권한을 확인하세요.",
    "invalid_response": "조정자의 응답 형식을 확인할 수 없습니다.",
    "internal_error": "노드 요청 처리 중 오류가 발생했습니다.",
    "network_unconfigured": "아직 네트워크가 구성되지 않았습니다.",
    "already_configured": "이 PC는 이미 네트워크에 구성되었습니다.",
    "invalid_csr": "인증서 서명 요청을 검증할 수 없습니다.",
    "invalid_permissions": "선택한 권한을 확인하세요.",
    "enrollment_pending": "운영자의 가입 승인을 기다리고 있습니다.",
    "invalid_challenge": "가입 요청의 소유 증명을 확인할 수 없습니다.",
    "unknown_node": "등록된 노드를 찾을 수 없습니다.",
    "renewal_pending": "이 노드에 확인을 기다리는 새 인증서가 있습니다.",
}


class ClusterError(Exception):
    def __init__(self, reason, status=400, **details):
        self.reason = reason
        self.status = status
        self.details = details
        super().__init__(MESSAGES.get(reason, "클러스터 요청을 처리할 수 없습니다."))

    def payload(self):
        return {**self.details, "error": str(self), "reason": self.reason}
