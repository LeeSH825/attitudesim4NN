(() => {
  "use strict";

  const entries = {
    "cv-prev": {"screen": "실험 비교", "item": "이전 창", "text": "현재 목록에서 앞의 평가 창을 엽니다. 통과 창만 골랐다면 그 목록을 따릅니다."},
    "cv-next": {"screen": "실험 비교", "item": "다음 창", "text": "현재 목록에서 다음 평가 창을 엽니다. 보는 값과 선택한 조건을 유지합니다."},
    "cv-range-event": {"screen": "실험 비교", "item": "교란 주변", "text": "교란 시작 180초 전부터 끝난 뒤 420초까지 봅니다. 처음 60초에 교란이 걸치면 처음 900초를 봅니다."},
    "cv-range-pass": {"screen": "실험 비교", "item": "통과 주변", "text": "첫 지상국 통과 시작 180초 전부터 마지막 통과 종료 180초 뒤까지 봅니다."},
    "cv-range-all": {"screen": "실험 비교", "item": "창 전체", "text": "선택한 평가 창의 전체 시간 범위를 봅니다."},
    "cv-download": {"screen": "실험 비교", "item": "요약 표 CSV", "text": "현재 시드의 조건별 요약 값과 창 수, 수렴 제외 시간, 짝 실험 이름을 내려받습니다."},
    "cv-view": {"screen": "실험 비교", "item": "보는 값", "text": "비교할 물리량을 고릅니다. 선택한 조건은 물리량마다 따로 기억합니다."},
    "cv-axis": {"screen": "실험 비교", "item": "축", "text": "선택한 물리량의 성분을 고릅니다."},
    "cv-seed": {"screen": "실험 비교", "item": "학습 시드", "text": "체크포인트 학습 설정이 같은 조건끼리 시드를 바꿉니다. 시드가 하나인 계열은 그 조건을 계속 표시합니다."},
    "cv-version": {"screen": "실험 비교", "item": "교란", "text": "조건과 평가 창의 참값이 같은 실험 사이를 전환합니다. 같은 생성 시드에서 교란만 바꿔 데이터를 만들고 같은 조건으로 평가하면 짝을 만들 수 있습니다."},
    "cv-cutoff": {"screen": "실험 비교", "item": "수렴 제외 시간", "text": "교란 구간과 통과 안팎을 비교할 때 제외할 창 시작 후 시간을 초 단위로 입력하세요."},
    "cv-scale": {"screen": "실험 비교", "item": "세로축", "text": "선형 또는 로그 눈금을 고릅니다. 로그 눈금에는 양수만 표시합니다."},
    "cv-pass-only": {"screen": "실험 비교", "item": "지상국 통과가 든 창만", "text": "창 목록을 지상국 통과가 있는 창으로 좁힙니다. 요약 표에는 실험 전체의 창이 쓰입니다."},
    "cv-window": {"screen": "실험 비교", "item": "평가 창", "text": "창 시작 시각, 첫 교란, 통과 구간 수를 보고 비교할 창을 고릅니다."},
    "dist-record-zip": {"screen": "데이터셋 결과", "item": "교란 기록 내려받기", "text": "교란 설정과 실현 기록, CSV 목록, 창별 교란 배열과 매니페스트의 교란 요약을 ZIP으로 내려받습니다."},
    "login-code": {"screen": "노드 · 로그인과 참가", "item": "일회용 로그인 주소 또는 코드", "text": "Windows 설치본은 실행기로 앱을 열면 자동으로 로그인합니다. 로그인이 풀렸으면 실행 중인 앱을 실행기로 다시 여세요. Windows 설치본의 로그인 파일은 설치 폴더(기본 %LOCALAPPDATA%\\OrbitStudio)의 state\\cluster-keys\\operator-login.txt이고, 소스 실행과 Linux 노드에서는 각각 실행 환경과 node.env의 ORBIT_STUDIO_CLUSTER_KEY_DIR로 지정한 폴더에 있습니다. 파일의 주소를 브라우저 주소창이나 아래 입력란에 붙여 넣으세요. 서버가 시작될 때마다 파일을 새로 쓰고, 로그인하면 파일의 주소가 바뀝니다."},
    "login": {"screen": "노드 · 로그인과 참가", "item": "로그인", "text": "입력한 일회용 코드로 이 브라우저에서 노드 네트워크를 관리합니다."},
    "network-name": {"screen": "노드 · 로그인과 참가", "item": "네트워크 이름", "text": "참가한 PC에 표시할 네트워크 이름을 입력하세요. 예를 들어 연구실 이름을 쓸 수 있습니다."},
    "pc-label": {"screen": "노드 · 로그인과 참가", "item": "이 PC의 표시명", "text": "다른 사람이 목록에서 이 PC를 알아볼 수 있는 이름을 입력하세요."},
    "advertise": {"screen": "노드 · 로그인과 참가", "item": "광고 주소", "text": "다른 PC가 이 조정자에 접속할 주소입니다. 조정자 인증서에 들어가므로 참가할 때 쓰는 주소와 정확히 같아야 합니다. 예를 들어 192.168.0.10 또는 lab-pc.example.org를 입력하세요."},
    "bind": {"screen": "노드 · 로그인과 참가", "item": "바인드 주소", "text": "이 PC에서 접속을 받을 주소로, 127.0.0.1은 이 PC 안에서만, 0.0.0.0은 모든 네트워크에서, 특정 IP는 그 주소에서만 접속을 받습니다. 광고 주소로 들어오는 접속을 받을 수 있어야 합니다. 예를 들어 광고 주소가 192.168.0.10이면 0.0.0.0 또는 192.168.0.10을 넣으세요."},
    "control-port": {"screen": "노드 · 로그인과 참가", "item": "제어 포트", "text": "다른 PC가 조정자에 접속할 포트입니다. 기본값은 8443입니다. 방화벽에서 이 포트의 인바운드 TCP를 네트워크에 참가할 PC의 주소에만 허용하세요."},
    "create": {"screen": "노드 · 로그인과 참가", "item": "네트워크 만들기", "text": "입력한 이름과 주소로 이 PC를 조정자로 설정합니다. 다른 PC에 건넬 초대는 만든 뒤 발급하세요."},
    "join-endpoint": {"screen": "노드 · 로그인과 참가", "item": "조정자 주소", "text": "조정자가 알려 준 광고 주소와 제어 포트를 함께 입력하세요. 예를 들어 192.168.0.10:8443처럼 씁니다."},
    "join-ca": {"screen": "노드 · 로그인과 참가", "item": "별도로 받은 CA SHA-256 지문", "text": "접속할 조정자가 맞는지 확인하는 값입니다. 네트워크를 만든 PC에 표시된 지문을 전화나 직접 보기 등 초대 코드와 다른 경로로 받아 그대로 넣으세요."},
    "join-code": {"screen": "노드 · 로그인과 참가", "item": "초대 코드", "text": "조정자가 발급한 일회용 가입 코드입니다. 한 번 쓰거나 유효 시간이 지나면 다시 쓸 수 없습니다. 지문과 같은 메시지로 보내지 마세요."},
    "join": {"screen": "노드 · 로그인과 참가", "item": "참가 요청", "text": "이 PC의 가입을 조정자에게 요청합니다. 관리자가 공개 키 지문을 대조하고 승인할 때까지 기다리세요."},
    "rejoin": {"screen": "노드 · 로그인과 참가", "item": "다시 참가 요청", "text": "새 초대와 별도로 확인한 지문을 사용해 다시 가입을 요청합니다. 관리자는 이전 노드를 확인한 뒤 같은 노드 ID로 재승인할 수 있습니다."},
    "memo": {"screen": "노드 · 초대와 권한", "item": "표시용 메모", "text": "어느 PC에 보낸 초대인지 알아볼 수 있도록 짧은 설명을 입력하세요."},
    "ttl": {"screen": "노드 · 초대와 권한", "item": "유효 시간", "text": "초대를 사용할 수 있는 시간을 초 단위로 입력하세요. 3600초는 한 시간입니다."},
    "issue": {"screen": "노드 · 초대와 권한", "item": "초대 발급", "text": "한 PC가 가입에 쓸 일회용 초대를 만듭니다. 발급된 코드는 이 화면에서 확인하세요."},
    "invited": {"screen": "노드 · 초대와 권한", "item": "발급한 초대 코드", "text": "가입을 요청할 사람에게 이 코드를 전달하세요. 조정자 지문은 별도의 경로로 알려 주세요."},
    "copy-code": {"screen": "노드 · 초대와 권한", "item": "코드 복사", "text": "지금 발급한 초대 코드를 클립보드에 복사합니다."},
    "join-fingerprint": {"screen": "노드 · 초대와 권한", "item": "공개 키 SHA-256 지문", "text": "승인할 PC의 노드 화면에서 가입 공개 키 지문을 따로 확인하세요. 이 요청의 지문과 일치할 때 승인하세요."},
    "read": {"screen": "노드 · 초대와 권한", "item": "읽기", "text": "네트워크의 공유 목록과 작업 정보를 조회하는 권한입니다."},
    "submit": {"screen": "노드 · 초대와 권한", "item": "제출", "text": "대상 노드를 골라 네트워크에 작업을 제출하는 권한입니다."},
    "execute": {"screen": "노드 · 초대와 권한", "item": "실행", "text": "이 노드에 배정된 작업을 받아 실행하는 권한입니다."},
    "serve": {"screen": "노드 · 초대와 권한", "item": "파일 제공", "text": "허가된 전송 요청에 원본이나 검증된 사본의 파일을 제공하는 권한입니다."},
    "admin": {"screen": "노드 · 초대와 권한", "item": "관리", "text": "다른 노드가 제출한 작업에도 취소나 재시도를 요청할 수 있는 권한입니다. 가입 승인과 권한 변경은 조정자의 노드 화면에서 합니다."},
    "approve": {"screen": "노드 · 초대와 권한", "item": "가입 승인", "text": "별도로 확인한 공개 키 지문과 대조한 뒤 선택한 권한으로 이 PC를 등록합니다."},
    "reject": {"screen": "노드 · 초대와 권한", "item": "가입 거절", "text": "이 가입 요청을 거절합니다. 다시 참가하려면 새 초대가 필요합니다."},
    "reuse": {"screen": "노드 · 초대와 권한", "item": "기존 노드 재승인", "text": "다시 참가한 PC의 지문과 이전 노드를 확인하세요. 선택한 권한과 새 인증서를 이전 노드 ID에 연결합니다."},
    "prior-permissions": {"screen": "노드 · 초대와 권한", "item": "이전 권한", "text": "재가입 전에 부여했던 권한입니다. 현재 필요한 권한을 다시 선택하세요."},
    "save-permissions": {"screen": "노드 · 초대와 권한", "item": "권한 저장", "text": "선택한 권한을 이 노드에 적용합니다."},
    "revoke": {"screen": "노드 · 초대와 권한", "item": "노드 폐기", "text": "이 노드의 인증서를 폐기합니다. 대상 PC의 이름과 노드 ID를 확인하세요. 조정자 자신의 노드(1번)는 폐기할 수 없어 이 버튼이 없습니다."},
    "clear-conflict": {"screen": "노드 · 초대와 권한", "item": "경고 지우기", "text": "같은 노드가 중복 실행된 원인을 확인한 뒤 세션 충돌 경고를 지웁니다."},
    "admin-stop": {"screen": "노드 · 초대와 권한", "item": "관리자 신규 접수 중지", "text": "조정자에서 이 노드에 새 작업 시도를 배정하지 않도록 합니다."},
    "admin-resume": {"screen": "노드 · 초대와 권한", "item": "관리자 접수 중지 해제", "text": "조정자가 설정한 접수 중지를 해제합니다. 이 PC에서도 중지했다면 그 설정도 해제해야 합니다."},
    "renew": {"screen": "노드 · 초대와 권한", "item": "인증서 갱신", "text": "이 PC가 네트워크에서 신원을 증명하는 노드 인증서를 갱신합니다."},
    "leave": {"screen": "노드 · 초대와 권한", "item": "이 PC를 네트워크에서 빼기", "text": "이 PC의 노드 신원과 네트워크 기록을 보관 폴더(상태 폴더 옆 cluster-retired-…, 키 폴더 안 retired-…)로 옮기고, 네트워크에 들지 않은 상태로 다시 시작합니다. 그 뒤 새 네트워크를 만들거나 참가할 수 있습니다. 네트워크 작업을 실행하고 있으면 뺄 수 없습니다. 보고하지 못한 결과나 끝나지 않은 전송이 있으면 한 번 더 물어본 뒤 버리고 뺄 수 있습니다. 다른 노드에서 가져온 묶음은 목록에서 빠지고, 가져온 모델은 남습니다. 조정자를 빼면 그 네트워크가 없어집니다."},
    "role": {"screen": "노드 · 이 PC와 등록 노드", "item": "역할", "text": "이 PC가 네트워크를 관리하는 조정자인지, 참가한 에이전트인지 보여 줍니다."},
    "name": {"screen": "노드 · 이 PC와 등록 노드", "item": "네트워크 이름", "text": "이 PC가 참가한 네트워크의 이름입니다."},
    "coordinator": {"screen": "노드 · 이 PC와 등록 노드", "item": "이 PC의 조정자 주소", "text": "다른 PC가 가입할 때 입력할 조정자 주소와 제어 포트입니다."},
    "ca": {"screen": "노드 · 이 PC와 등록 노드", "item": "CA SHA-256 지문", "text": "조정자 신뢰를 확인할 때 대조하는 지문입니다. 참가할 사람에게 초대 코드와 다른 경로로 알려 주세요."},
    "local-state": {"screen": "노드 · 이 PC와 등록 노드", "item": "이 PC의 상태", "text": "이 PC의 가입과 승인 상태를 보여 줍니다."},
    "local-id": {"screen": "노드 · 이 PC와 등록 노드", "item": "이 PC의 노드 ID", "text": "네트워크에서 이 PC를 식별하는 고정 번호입니다."},
    "public-key": {"screen": "노드 · 이 PC와 등록 노드", "item": "가입 공개 키 SHA-256 지문", "text": "이 PC가 가입을 요청할 때 사용한 공개 키의 지문입니다. 관리자가 승인하기 전에 별도로 알려 주세요."},
    "state-path": {"screen": "노드 · 이 PC와 등록 노드", "item": "클러스터 상태 경로", "text": "이 PC가 네트워크 상태와 기록을 보관하는 폴더입니다."},
    "key-path": {"screen": "노드 · 이 PC와 등록 노드", "item": "개인 키 폴더", "text": "이 PC의 신원을 증명하는 개인 키를 보관하는 폴더입니다. 다른 PC에 복사하거나 공유하지 마세요."},
    "node-id": {"screen": "노드 · 이 PC와 등록 노드", "item": "고정 노드 ID", "text": "표시명이 바뀌어도 같은 노드를 구별할 수 있는 번호입니다."},
    "connection": {"screen": "노드 · 이 PC와 등록 노드", "item": "연결 상태", "text": "조정자가 최근 연락을 받았는지와 노드의 등록 상태를 보여 줍니다."},
    "last-seen": {"screen": "노드 · 이 PC와 등록 노드", "item": "조정자 마지막 수신", "text": "이 노드가 보낸 상태 보고를 조정자가 마지막으로 받은 시각입니다."},
    "permissions": {"screen": "노드 · 이 PC와 등록 노드", "item": "권한", "text": "이 노드에 허용된 읽기, 제출, 실행, 파일 제공, 관리 권한을 보여 줍니다."},
    "versions": {"screen": "노드 · 이 PC와 등록 노드", "item": "앱 · 프로토콜 버전", "text": "이 노드가 보고한 앱 버전과 통신 규약 버전입니다."},
    "job-kinds": {"screen": "노드 · 이 PC와 등록 노드", "item": "지원 작업", "text": "이 노드가 받아서 실행할 수 있다고 보고한 작업 종류입니다."},
    "generate-slots": {"screen": "노드 · 이 PC와 등록 노드", "item": "생성 슬롯", "text": "동시에 실행할 수 있는 생성 작업 수와 현재 사용량입니다."},
    "train-slots": {"screen": "노드 · 이 PC와 등록 노드", "item": "학습 슬롯", "text": "동시에 실행할 수 있는 학습 작업 수와 현재 사용량입니다."},
    "eval-workers": {"screen": "노드 · 이 PC와 등록 노드", "item": "평가 워커", "text": "현재 사용 중인 평가 워커 수와 예약된 수입니다."},
    "cpu-budget": {"screen": "노드 · 이 PC와 등록 노드", "item": "CPU 예산", "text": "계산 작업에 예약한 CPU 수와 이 노드의 전체 CPU 예산입니다."},
    "memory-budget": {"screen": "노드 · 이 PC와 등록 노드", "item": "메모리 예산", "text": "작업에 예약한 메모리와 이 노드의 전체 작업용 메모리 예산입니다."},
    "train-wait": {"screen": "노드 · 이 PC와 등록 노드", "item": "학습 수령 대기", "text": "이 노드가 새 학습을 받기 위해 기다리는 이유입니다."},
    "training-environment": {"screen": "노드 · 이 PC와 등록 노드", "item": "학습 실행 환경", "text": "노드가 학습 작업을 지원하는지 표시합니다. 학습 프로세스를 시작할 수 없으면 노드가 확인한 원인을 보여 줍니다."},
    "resource-wait": {"screen": "노드 · 이 PC와 등록 노드", "item": "계산 자원 대기", "text": "대기 중인 작업에 필요한 CPU와 메모리를 현재 여유분과 비교합니다."},
    "cpu": {"screen": "노드 · 이 PC와 등록 노드", "item": "논리 CPU · 사용률", "text": "운영체제가 보고한 논리 CPU 수와 사용률입니다."},
    "ram": {"screen": "노드 · 이 PC와 등록 노드", "item": "사용 가능 메모리", "text": "이 노드에서 현재 사용할 수 있는 메모리 용량입니다."},
    "disk": {"screen": "노드 · 이 PC와 등록 노드", "item": "디스크 여유", "text": "이 노드가 보고한 남은 저장 공간입니다."},
    "references": {"screen": "노드 · 이 PC와 등록 노드", "item": "참조 데이터", "text": "작업에 필요한 참조 자료가 이 노드에 준비되어 있는지 보여 줍니다."},
    "witness-seq": {"screen": "노드 · 이 PC와 등록 노드", "item": "보고한 원장 순번", "text": "이 노드가 확인해 조정자에 보고한 보안 원장의 순번입니다."},
    "witness-warning": {"screen": "노드 · 이 PC와 등록 노드", "item": "증인 경고", "text": "노드가 보관한 원장과 조정자의 기록을 대조했을 때 발견한 차이입니다."},
    "app-version": {"screen": "노드 · 운영과 복구", "item": "앱 버전", "text": "이 PC에서 실행 중인 앱의 버전입니다."},
    "protocol": {"screen": "노드 · 운영과 복구", "item": "프로토콜", "text": "노드끼리 통신할 때 사용하는 규약 버전입니다."},
    "coord-schema": {"screen": "노드 · 운영과 복구", "item": "조정자 DB 스키마", "text": "조정자 데이터베이스가 사용하는 저장 형식의 버전입니다."},
    "agent-schema": {"screen": "노드 · 운영과 복구", "item": "에이전트 DB 스키마", "text": "에이전트 데이터베이스가 사용하는 저장 형식의 버전입니다."},
    "cache-path": {"screen": "노드 · 운영과 복구", "item": "캐시 폴더", "text": "다른 노드에서 내려받아 검증한 사본을 보관하는 폴더입니다."},
    "backup-path": {"screen": "노드 · 운영과 복구", "item": "백업 폴더", "text": "조정자 데이터베이스 백업과 확인 자료를 보관하는 폴더입니다."},
    "accepting": {"screen": "노드 · 운영과 복구", "item": "신규 접수", "text": "이 노드에 새 작업을 배정할 수 있는지 보여 줍니다."},
    "remaining": {"screen": "노드 · 운영과 복구", "item": "남은 작업", "text": "현재 실행 중인 시도와 전송 건수입니다. 재시작 전에는 두 수가 모두 0인지 확인하세요."},
    "node-expiry": {"screen": "노드 · 운영과 복구", "item": "노드 인증서 만료", "text": "이 노드의 인증서가 만료되는 시각입니다. 만료 전에 노드 인증서를 갱신하세요."},
    "tls-expiry": {"screen": "노드 · 운영과 복구", "item": "조정자 TLS 인증서 만료", "text": "다른 노드가 조정자에 접속할 때 확인하는 인증서의 만료 시각입니다."},
    "ca-expiry": {"screen": "노드 · 운영과 복구", "item": "CA 인증서 만료", "text": "네트워크 신뢰의 기준인 인증 기관 인증서가 만료되는 시각입니다."},
    "compatibility": {"screen": "노드 · 운영과 복구", "item": "조정자 기준 호환", "text": "조정자가 이 노드의 버전과 작업 종류를 확인한 결과입니다."},
    "local-stop": {"screen": "노드 · 운영과 복구", "item": "이 PC의 신규 접수 중지", "text": "이 PC가 새 작업을 받지 않게 합니다. 업데이트나 재시작은 실행과 전송이 모두 0건이 된 뒤 하세요."},
    "local-resume": {"screen": "노드 · 운영과 복구", "item": "이 PC의 신규 접수 재개", "text": "이 PC에서 설정한 접수 중지를 해제합니다. 조정자도 접수를 허용해야 새 작업을 받습니다."},
    "backup": {"screen": "노드 · 운영과 복구", "item": "조정자 백업", "text": "조정자의 상태와 원장을 백업 폴더에 저장합니다. CA 개인 키가 있는 키 폴더는 별도로 보호해 보관하세요."},
    "renew-tls": {"screen": "노드 · 운영과 복구", "item": "조정자 TLS 인증서 갱신", "text": "다른 노드가 조정자를 확인할 때 사용하는 서버 인증서를 갱신합니다."},
    "recovery-state": {"screen": "노드 · 운영과 복구", "item": "복구 상태", "text": "백업 복원 뒤 원장과 노드 보고를 대조하는 중인지 보여 줍니다."},
    "restored-seq": {"screen": "노드 · 운영과 복구", "item": "복원 원장 순번", "text": "백업에서 되살린 원장의 마지막 순번입니다. 노드가 보고한 순번과 함께 확인하세요."},
    "chain": {"screen": "노드 · 운영과 복구", "item": "체인 판정", "text": "복원한 원장의 연속성과 확인 결과를 보여 줍니다."},
    "witness": {"screen": "노드 · 운영과 복구", "item": "증인", "text": "노드가 보관한 원장 순번과 지문으로 복원한 기록이 최신인지 대조합니다."},
    "missing": {"screen": "노드 · 운영과 복구", "item": "미보고 노드", "text": "복원한 원장에 등록되어 있으나 아직 확인 보고가 없는 노드입니다."},
    "revoke-missing": {"screen": "노드 · 운영과 복구", "item": "미보고 노드 폐기", "text": "복구 중인 조정자에서 이 미보고 노드의 인증서를 폐기합니다. 대상 노드를 먼저 확인하세요."},
    "receipt": {"screen": "노드 · 운영과 복구", "item": "영수증", "text": "저장된 요청과 실제 실행 근거를 대조한 작업별 복구 상태입니다."},
    "discard": {"screen": "노드 · 운영과 복구", "item": "버림", "text": "근거가 부족한 이 작업을 복구 대상에서 제외합니다."},
    "allow-resubmit": {"screen": "노드 · 운영과 복구", "item": "재제출 허용", "text": "기존 작업의 실행 여부를 확인한 뒤 이 요청을 새로 제출할 수 있게 합니다."},
    "resume-trust": {"screen": "노드 · 운영과 복구", "item": "기존 신뢰로 재개", "text": "원장과 노드 보고를 대조한 결과가 맞으면 기존 인증 기관을 계속 사용해 운영을 재개합니다."},
    "reset-trust": {"screen": "노드 · 운영과 복구", "item": "신뢰 재설정", "text": "새 인증 기관으로 네트워크의 신뢰를 다시 설정합니다. 모든 노드는 새 초대와 지문으로 다시 참가해야 합니다."},
    "new-identity": {"screen": "노드 · 운영과 복구", "item": "새 노드로 재가입", "text": "복사된 상태 폴더를 사용 중이라면 기존 신원을 보관하고 새 초대로 등록을 시작하세요."},
    "original": {"screen": "노드 · 운영과 복구", "item": "옮긴 원래 노드로 확인", "text": "같은 원래 노드를 옮긴 경우에만 선택하세요. 조정자가 이 설치의 실행 세션을 확인합니다."},
    "catalog-kind": {"screen": "공유 목록", "item": "종류", "text": "데이터셋, 묶음, 결과 등 살펴볼 자료의 종류를 고르세요."},
    "catalog-node": {"screen": "공유 목록", "item": "보유 노드", "text": "선택한 노드가 사본을 보유한 자료만 봅니다."},
    "catalog-origin": {"screen": "공유 목록", "item": "원본 노드", "text": "선택한 노드에서 처음 등록한 자료만 봅니다."},
    "catalog-state": {"screen": "공유 목록", "item": "상태", "text": "온라인, 확인됨 등 선택한 상태에 해당하는 항목만 봅니다."},
    "catalog-hash": {"screen": "공유 목록", "item": "자산 ID 접두사", "text": "찾으려는 자산 ID의 앞부분을 입력하세요. 같은 이름의 서로 다른 버전을 구별할 수 있습니다."},
    "catalog-time": {"screen": "공유 목록", "item": "확인 시각 이후", "text": "입력한 시각 이후 확인된 항목을 찾습니다."},
    "copy-id": {"screen": "공유 목록", "item": "전체 ID 복사", "text": "화면에 줄여 표시한 자산 ID 전체를 클립보드에 복사합니다."},
    "share-all": {"screen": "공유 목록", "item": "이 종류 전체", "text": "이 종류의 자료 전체를 공유 대상으로 선택합니다. 개별 항목도 따로 선택할 수 있습니다."},
    "share-one": {"screen": "공유 목록", "item": "개별 항목 공유", "text": "이 자료를 공유 목록에 올릴지 선택하세요. 공유 선택을 해제해도 원본 파일은 보존됩니다."},
    "share-save": {"screen": "공유 목록", "item": "선택 저장", "text": "선택한 공유 범위를 이 PC에 저장합니다."},
    "rescan": {"screen": "공유 목록", "item": "다시 스캔", "text": "공유하도록 선택한 자료의 파일과 변경 사항을 다시 검사합니다."},
    "inventory-state": {"screen": "공유 목록", "item": "공유 목록 동기화", "text": "조정자에 전달한 변경 순번, 해시 검사 진행 상황과 마지막 스캔 시각을 보여 줍니다."},
    "catalog-asset": {"screen": "공유 목록", "item": "공유 자산", "text": "이름, 자료 종류, 파일 수와 크기로 같은 자산의 여러 사본을 확인하세요."},
    "catalog-record": {"screen": "공유 목록", "item": "공유 기록", "text": "공유하기로 선택한 원본 노드의 생성·학습 이력이나 자료 항목입니다."},
    "queue": {"screen": "작업 · 목록과 상세", "item": "큐", "text": "이 PC에서 작업을 시작할 수 있는지와 이전 기록을 대조하는 상태를 보여 줍니다."},
    "worker": {"screen": "작업 · 목록과 상세", "item": "이전 워커", "text": "재시작 전에 실행한 것으로 식별된 프로세스입니다. 작업과 실행 번호를 확인하세요."},
    "unowned": {"screen": "작업 · 목록과 상세", "item": "소유 미확인", "text": "원래 실행한 서버를 확정할 수 없는 워커입니다."},
    "terminate": {"screen": "작업 · 목록과 상세", "item": "이전 워커 종료", "text": "이전 실행으로 확인된 워커를 종료합니다. 해당 작업과 프로세스 번호를 확인하세요."},
    "inbox": {"screen": "작업 · 목록과 상세", "item": "로컬 실행 기록", "text": "이 PC가 수령한 작업의 현지 실행 ID와 진행 단계를 보여 줍니다."},
    "request-id": {"screen": "작업 · 목록과 상세", "item": "요청 ID", "text": "접수 여부를 다시 확인할 요청의 ID를 입력하거나 저장된 목록에서 고르세요."},
    "check-request": {"screen": "작업 · 목록과 상세", "item": "확인", "text": "이 PC에 저장된 제출 영수증에서 해당 요청의 작업 ID를 확인합니다."},
    "resend": {"screen": "작업 · 목록과 상세", "item": "저장한 요청 재전송", "text": "응답을 받지 못한 요청을 원래 내용과 요청 ID로 다시 보냅니다."},
    "job-id": {"screen": "작업 · 목록과 상세", "item": "작업 ID", "text": "네트워크 전체에서 같은 작업을 찾을 때 쓰는 ID입니다. 목록의 ID를 선택하면 상세 기록이 열립니다."},
    "job-kind": {"screen": "작업 · 목록과 상세", "item": "종류", "text": "데이터 생성, 단일 필터 학습 또는 여러 필터 학습 중 어느 작업인지 보여 줍니다."},
    "issuer": {"screen": "작업 · 목록과 상세", "item": "제출 노드", "text": "이 작업을 조정자에 제출한 노드입니다."},
    "target": {"screen": "작업 · 목록과 상세", "item": "대상 노드", "text": "이 작업을 실행하도록 지정한 노드입니다."},
    "training-options": {"screen": "작업 · 목록과 상세", "item": "학습 옵션", "text": "자이로·자력계 보정 방식과 시드를 표시합니다. 전달 특징·대조군·정규화·전달 방식 조합은 같은 묶음의 FiLM 학습 작업으로 들어가며 공통 센서를 함께 씁니다."},
    "job-state": {"screen": "작업 · 목록과 상세", "item": "상태", "text": "조정자가 마지막으로 확인한 작업이나 학습의 상태입니다."},
    "wait": {"screen": "작업 · 목록과 상세", "item": "대기 원인", "text": "대상 노드의 연결, 작업 슬롯, 계산 자원 등 작업이 시작되기를 기다리는 이유입니다."},
    "attempt": {"screen": "작업 · 목록과 상세", "item": "시도", "text": "이 작업을 실행하려 한 횟수와 현재 시도 번호입니다."},
    "method": {"screen": "작업 · 목록과 상세", "item": "방법", "text": "이 행의 학습 기법을 보여 줍니다."},
    "dependency": {"screen": "작업 · 목록과 상세", "item": "의존 전용", "text": "선택한 필터를 학습하는 데 필요한 선행 학습으로 추가된 행인지 보여 줍니다."},
    "parent": {"screen": "작업 · 목록과 상세", "item": "부모", "text": "이 학습에 필요한 선행 학습의 현지 실행 ID입니다."},
    "steps": {"screen": "작업 · 목록과 상세", "item": "스텝 / 라운드", "text": "대상 노드가 보고한 학습 스텝 또는 라운드입니다."},
    "chosen": {"screen": "작업 · 목록과 상세", "item": "선택 스텝 / 라운드", "text": "저장한 모델을 선택한 학습 스텝 또는 라운드입니다."},
    "weights": {"screen": "작업 · 목록과 상세", "item": "체크포인트 SHA", "text": "선택한 모델 가중치 파일을 식별하는 해시입니다."},
    "result-id": {"screen": "작업 · 목록과 상세", "item": "결과 자산 ID", "text": "검증된 결과 파일 묶음을 구별하는 자산 ID입니다."},
    "error": {"screen": "작업 · 목록과 상세", "item": "오류", "text": "대상 노드가 보고한 학습 실패 이유입니다."},
    "request-hash": {"screen": "작업 · 목록과 상세", "item": "요청 해시", "text": "확정한 작업 요청 내용을 식별하는 해시입니다."},
    "orbit": {"screen": "작업 · 목록과 상세", "item": "궤도 · 기간", "text": "확정한 생성 설정의 궤도 입력 방식과 모의 실행 시간입니다."},
    "batch-runs": {"screen": "작업 · 목록과 상세", "item": "실행 수", "text": "묶음 생성에서 만들 실행 수와, 대상 노드가 마지막으로 보고한 완료·실패 수입니다. 묶음 전체는 대상 노드 한 대에서 순서대로 생성됩니다."},
    "attempt-id": {"screen": "작업 · 목록과 상세", "item": "시도 ID", "text": "이 작업의 개별 실행 시도에 붙은 ID입니다. 재시도하면 새 ID를 받습니다."},
    "fence": {"screen": "작업 · 목록과 상세", "item": "노드 · fence", "text": "실행 노드와 시도의 순번입니다. 이전 시도의 늦은 보고를 현재 실행과 구별하는 데 사용합니다."},
    "phase": {"screen": "작업 · 목록과 상세", "item": "상태 · 단계", "text": "입력 확인, 다운로드, 실행 등 이 시도의 현재 단계를 보여 줍니다."},
    "lease": {"screen": "작업 · 목록과 상세", "item": "임대 만료", "text": "조정자가 이 시도에 준 실행 임대의 만료 시각입니다."},
    "run-id": {"screen": "작업 · 목록과 상세", "item": "로컬 ID", "text": "대상 노드의 로컬 기록에서 이 실행을 찾을 때 쓰는 ID입니다."},
    "progress": {"screen": "작업 · 목록과 상세", "item": "진행률 · 이유", "text": "대상 노드가 보고한 진행률과 대기 또는 실패 이유입니다."},
    "result-location": {"screen": "작업 · 목록과 상세", "item": "결과 위치", "text": "결과를 만든 노드와 그 노드에서의 실행 ID입니다."},
    "attempt-asset": {"screen": "작업 · 목록과 상세", "item": "결과 자산", "text": "이 시도에서 게시한 결과나 입력 자료의 자산 ID입니다."},
    "published": {"screen": "작업 · 목록과 상세", "item": "공유 목록", "text": "생성한 자료를 공유 목록에서 확인할 수 있는지 보여 줍니다."},
    "cancel-job": {"screen": "작업 · 목록과 상세", "item": "취소", "text": "이 작업의 취소를 요청합니다. 대상 노드에서 실제로 종료했는지 상태를 확인하세요."},
    "retry": {"screen": "작업 · 목록과 상세", "item": "재시도", "text": "같은 작업에 새 시도를 만듭니다. 이전 실행이 중단되었는지 먼저 확인하세요."},
    "confirm-ended": {"screen": "작업 · 목록과 상세", "item": "이전 실행 종료 확인", "text": "미확정 시도를 다시 시작하기 전에 이전 실행이 실제로 끝났는지 확인하고 선택하세요."},
    "event": {"screen": "작업 · 목록과 상세", "item": "최근 이벤트", "text": "대상 노드가 보고한 사건의 순번과 당시 작업 단계를 보여 줍니다."},
    "home-copy": {"screen": "작업 · 목록과 상세", "item": "이 PC로 가져오기", "text": "대상 노드에 보관한 생성 자료의 원본 사본을 이 PC로 가져옵니다. 가져오기에 실패했으면 다시 시도합니다."},
    "open-result": {"screen": "작업 · 목록과 상세", "item": "결과 열기", "text": "이 작업의 마지막 확정 상태, 결과 사본의 공급 상태와 열 수 있는 파일을 봅니다."},
    "summary": {"screen": "작업 · 결과", "item": "중앙 요약", "text": "조정자가 마지막으로 확인한 작업 상태와 시도 기록입니다. 조정자에 연결할 수 없으면 마지막으로 저장한 요약을 표시합니다."},
    "result-state": {"screen": "작업 · 결과", "item": "마지막 확정 상태", "text": "조정자가 마지막으로 확인해 기록한 작업 상태입니다."},
    "result-event": {"screen": "작업 · 결과", "item": "최근 사건", "text": "작업에 관해 조정자가 마지막으로 기록한 사건의 시각입니다."},
    "stale": {"screen": "작업 · 결과", "item": "조정자 연결 대기", "text": "이전에 저장한 요약을 표시하고 있습니다. 마지막으로 응답을 저장한 시각을 확인하세요."},
    "last-progress": {"screen": "작업 · 결과", "item": "마지막 진행", "text": "최근 시도가 보고한 단계와 진행률입니다."},
    "supply": {"screen": "작업 · 결과", "item": "공급 가능 상태", "text": "이 결과의 검증 사본이 있는 노드와 마지막 확인 시각을 보여 줍니다. 공급 노드가 온라인이고 제공 권한이 있어야 원격 파일을 열 수 있습니다."},
    "body": {"screen": "작업 · 결과", "item": "결과 본문", "text": "열어 볼 설정이나 그래프, 내려받을 결과 파일을 선택하세요."},
    "pick-step": {"screen": "작업 · 결과", "item": "선택 스텝", "text": "모델을 선택한 센서 사전학습 스텝입니다."},
    "pick-round": {"screen": "작업 · 결과", "item": "선택 라운드", "text": "모델을 선택한 학습 라운드입니다."},
    "result-sha": {"screen": "작업 · 결과", "item": "가중치 SHA-256", "text": "저장한 모델 파일을 대조하는 데 쓰는 전체 해시입니다."},
    "result-step": {"screen": "작업 · 결과", "item": "최근 스텝 / 라운드", "text": "마지막 보고 시점까지 진행된 스텝이나 라운드입니다."},
    "settings": {"screen": "작업 · 결과", "item": "생성 설정", "text": "이 결과를 만든 데이터 생성 설정을 엽니다."},
    "graph": {"screen": "작업 · 결과", "item": "생성 그래프", "text": "생성 결과의 미리보기 자료로 시간에 따른 그래프를 엽니다."},
    "zip": {"screen": "작업 · 결과", "item": "생성 ZIP 다운로드", "text": "생성 결과를 압축 파일로 내려받습니다."},
    "model": {"screen": "작업 · 결과", "item": "모델 다운로드", "text": "선택한 학습의 모델 가중치 파일을 내려받습니다."},
    "config": {"screen": "작업 · 결과", "item": "학습 설정", "text": "이 모델을 학습하는 데 사용한 설정을 엽니다."},
    "curve": {"screen": "작업 · 결과", "item": "학습 곡선", "text": "저장된 학습 기록에서 TRAIN 손실의 변화를 봅니다."},
    "asset-id": {"screen": "전송", "item": "자산 SHA-256", "text": "받을 자료의 자산 ID 전체를 입력하세요. 공유 목록에서 전체 ID를 복사할 수 있습니다."},
    "receive": {"screen": "전송", "item": "받기", "text": "입력한 자산을 요청하고 파일을 검증해 이 PC의 캐시에 저장합니다."},
    "transfer": {"screen": "전송", "item": "자산별 진행", "text": "자산의 수신·검증 상태와 지금까지 받은 바이트를 확인하세요."},
    "peer": {"screen": "전송", "item": "상대 노드", "text": "이 PC와 파일 또는 전송 명세를 주고받은 노드입니다."},
    "direction": {"screen": "전송", "item": "방향", "text": "이 PC가 상대 노드에 보낸 바이트인지 받은 바이트인지 보여 줍니다."},
    "transfer-kind": {"screen": "전송", "item": "종류", "text": "전송한 데이터가 파일, 결과 열람 또는 전송 명세인지 보여 줍니다."},
    "bytes": {"screen": "전송", "item": "본문 바이트", "text": "해당 상대 노드와 이 방향으로 주고받은 본문의 누적 크기입니다."},
    "cache-max": {"screen": "전송", "item": "캐시 상한", "text": "검증 사본을 보관할 최대 크기를 바이트로 입력하세요. 빈칸으로 두면 크기를 제한하지 않습니다."},
    "auto-clean": {"screen": "전송", "item": "임대 없는 검증 사본 자동 정리", "text": "캐시 정리가 필요할 때 사용하지 않는 검증 사본을 자동으로 제거합니다. 작업이나 전송에 사용 중인 사본은 보존합니다."},
    "save-cache": {"screen": "전송", "item": "캐시 설정 저장", "text": "입력한 크기 상한과 자동 정리 설정을 이 PC에 적용합니다."},
    "remove-cache": {"screen": "전송", "item": "제거", "text": "검증 캐시에서 이 사본을 제거합니다. 사용 중인 사본은 제거할 수 없습니다."},
    "disturbance-record": {"screen": "전송", "item": "센서 교란 기록 보기", "text": "이 데이터셋에 넣은 센서 교란의 종류, 시각과 크기를 아래에 보여 줍니다. 교란 없이 생성한 데이터셋이면 기록이 없다고 표시합니다."},
    "provider-host": {"screen": "전송", "item": "다른 노드에 알릴 주소", "text": "다른 PC가 이 PC의 파일을 받으러 접속할 주소입니다. 네트워크에 참가한 PC에서 도달할 수 있는 주소를 입력하세요."},
    "provider-bind": {"screen": "전송", "item": "수신 주소", "text": "파일 요청을 받을 이 PC의 주소입니다. 127.0.0.1은 이 PC 안에서만, 0.0.0.0은 모든 네트워크에서 요청을 받습니다."},
    "provider-port": {"screen": "전송", "item": "수신 포트", "text": "다른 PC가 파일을 받으러 접속하는 포트입니다. 기본값은 8444입니다. 방화벽에서 이 포트의 인바운드 TCP를 네트워크 PC의 주소에만 허용하세요."},
    "save-provider": {"screen": "전송", "item": "공급자 설정 저장", "text": "다른 노드가 이 PC에서 허가된 파일을 받을 수 있도록 주소와 포트를 적용합니다."},
    "stop-provider": {"screen": "전송", "item": "공급 중지", "text": "이 PC에서 다른 노드의 파일 요청을 받는 서비스를 중지합니다."},
    "provider-state": {"screen": "전송", "item": "공급자 상태", "text": "이 PC가 파일 요청을 받고 있는지와 수신 주소를 보여 줍니다."},
    "cache-free": {"screen": "전송", "item": "캐시 가용 공간", "text": "검증 사본을 보관하는 디스크에 남은 공간입니다."},
    "placement": {"screen": "실행 위치와 제출 전 확인", "item": "실행 위치", "text": "이 작업을 실행할 PC를 선택하세요. 기본값은 이 PC입니다. 원격 노드의 연결 상태와 대기 이유를 확인하세요."},
    "confirm-target": {"screen": "실행 위치와 제출 전 확인", "item": "대상 노드", "text": "작업을 보낼 PC의 표시명과 ID입니다. 의도한 대상인지 확인하세요."},
    "confirm-home-copy": {"screen": "실행 위치와 제출 전 확인", "item": "이 PC로 가져오기", "text": "생성 자료는 대상 노드에 보관합니다. 켜면 생성이 끝난 뒤 원본 사본을 이 PC로 가져옵니다."},
    "confirm-input": {"screen": "실행 위치와 제출 전 확인", "item": "입력 버전", "text": "실행할 때 사용할 입력 자료입니다. 자료 이름, 원본 노드와 자산 ID로 선택한 버전을 확인하세요."},
    "estimate": {"screen": "실행 위치와 제출 전 확인", "item": "다운로드 예상 크기", "text": "대상 PC에 확인된 사본이 없는 입력과 의존 자료의 전체 파일 크기를 합한 값입니다. 같은 자료는 한 번만 셉니다."},
    "confirm-generate": {"screen": "실행 위치와 제출 전 확인", "item": "생성 설정", "text": "제출할 생성 작업의 궤도 입력 방식과 모의 실행 시간입니다. 묶음 생성이면 실행 수도 함께 표시합니다."},
    "confirm-method": {"screen": "실행 위치와 제출 전 확인", "item": "선택 기법", "text": "실행할 학습 방법과 센서 프로파일입니다. 필요한 선행 학습도 함께 표시됩니다."},
    "confirm-options": {"screen": "실행 위치와 제출 전 확인", "item": "학습 옵션과 묶음", "text": "보정 방식과 시드 조합마다 묶음 하나를 제출합니다. 묶음별 필터 학습 수와 같은 센서로 비교할 FiLM 전달 특징·대조군·정규화·전달 방식 조합을 확인하세요."},
    "confirm-budget": {"screen": "실행 위치와 제출 전 확인", "item": "학습 예산", "text": "이번 제출에 적용할 반복 횟수, CPU 스레드 수와 메모리 설정을 확인하세요."},
    "confirm-cancel": {"screen": "실행 위치와 제출 전 확인", "item": "취소", "text": "작업을 보내기 전에 대화 상자를 닫고 설정으로 돌아갑니다."},
    "confirm-submit": {"screen": "실행 위치와 제출 전 확인", "item": "제출", "text": "확인한 대상 노드와 입력, 설정으로 작업을 제출합니다."}
  };

  let sequence = 0;
  let pinned, transient;
  const pairs = new WeakMap();

  function mark(node, key) {
    if (!Object.hasOwn(entries, key)) {
      console.error("등록되지 않은 도움말 키", key);
      throw new Error("등록되지 않은 도움말 키: " + key);
    }
    node.dataset.helpKey = key;
    return node;
  }
  function place(icon) {
    const tip = pairs.get(icon);
    const box = icon.getBoundingClientRect();
    const width = document.documentElement.clientWidth, height = window.innerHeight;
    const left = Math.max(8, Math.min(width - tip.offsetWidth - 8, box.left));
    const top = box.bottom + tip.offsetHeight + 12 <= height ? box.bottom + 6 : box.top - tip.offsetHeight - 6;
    Object.assign(tip.style, {left: left + "px", top: Math.max(8, Math.min(height - tip.offsetHeight - 8, top)) + "px"});
  }
  function position() {
    if (pinned) place(pinned);
    if (transient && transient !== pinned) place(transient);
  }
  function dismiss(icon) {
    if (!icon) return;
    if (transient === icon) transient = null;
    if (pinned === icon) pinned = null;
    pairs.get(icon).hidden = true;
    icon.setAttribute("aria-expanded", "false");
  }
  function leave(icon) {
    if (transient === icon) {
      transient = null;
      if (pinned !== icon) pairs.get(icon).hidden = true;
    }
  }
  function show(icon) {
    if (transient && transient !== icon) leave(transient);
    transient = icon;
    pairs.get(icon).hidden = false;
    place(icon);
  }
  function decorate(node) {
    if (node.matches(".cluster-help-icon") || pairs.has(node)) return;
    const key = node.dataset.helpKey, entry = entries[key];
    const icon = document.createElement("button");
    icon.type = "button";
    icon.className = "cluster-help-icon";
    icon.dataset.helpKey = key;
    icon.setAttribute("aria-label", entry.item + " 도움말");
    icon.setAttribute("aria-expanded", "false");
    const tip = document.createElement("span");
    tip.id = "cluster-help-" + ++sequence;
    tip.className = "cluster-help-text";
    tip.setAttribute("role", "tooltip");
    tip.hidden = true;
    tip.textContent = entry.text;
    (node.closest("dialog") || document.body).append(tip);
    pairs.set(node, icon);
    pairs.set(icon, tip);
    for (const item of [node, icon]) {
      const ids = [item.getAttribute("aria-describedby"), tip.id].filter(Boolean);
      item.setAttribute("aria-describedby", ids.join(" "));
    }

    // Keep the help button outside native labels and other interactive controls.
    const label = node.closest("label");
    if (label?.classList.contains("field")) {
      const field = document.createElement("div");
      field.className = "field";
      const caption = document.createElement("span");
      caption.className = "cluster-help-caption";
      label.replaceWith(field);
      node.id ||= tip.id + "-field";
      label.htmlFor = node.id;
      label.classList.remove("field");
      caption.append(label, icon);
      field.append(caption, node);
    } else if (node.matches("p")) {
      const row = document.createElement("div");
      row.className = "cluster-help-row";
      node.replaceWith(row);
      row.append(node, icon);
    } else if (label || node.matches("button, a, input, select, textarea, code, progress")) {
      const action = label || node;
      const pair = document.createElement("span");
      pair.className = "cluster-help-pair";
      action.replaceWith(pair);
      pair.append(action, icon);
    } else {
      if (node.matches("h2, h3")) node.setAttribute("aria-label", node.textContent);
      node.append(icon);
    }
    icon.addEventListener("mouseenter", () => show(icon));
    icon.addEventListener("mouseleave", () => {
      if (document.activeElement !== icon) leave(icon);
    });
    icon.addEventListener("focus", () => show(icon));
    icon.addEventListener("blur", () => {
      if (!icon.matches(":hover")) leave(icon);
    });
    icon.addEventListener("click", event => {
      event.stopPropagation();
      if (pinned === icon) dismiss(icon);
      else {
        dismiss(pinned);
        pinned = icon;
        icon.setAttribute("aria-expanded", "true");
        show(icon);
      }
    });
  }
  function walk(node, selector, fn) {
    if (node.nodeType !== 1) return;
    if (node.matches(selector)) fn(node);
    node.querySelectorAll(selector).forEach(fn);
  }
  new MutationObserver(records => {
    for (const record of records) {
      for (const node of record.removedNodes) {
        if (node.isConnected) continue;
        walk(node, ".cluster-help-icon", icon => {
          dismiss(icon);
          pairs.get(icon)?.remove();
        });
      }
      for (const node of record.addedNodes) {
        if (node.isConnected) walk(node, "[data-help-key]", decorate);
      }
    }
  }).observe(document.body, {childList: true, subtree: true});
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && (pinned || transient)) {
      dismiss(transient);
      dismiss(pinned);
      event.preventDefault();
      event.stopPropagation();
    }
  }, true);
  document.addEventListener("scroll", position, true);
  window.addEventListener("resize", position);
  function networkNotice(target) {
    const link = document.createElement("a");
    link.textContent = "노드 탭으로 이동";
    link.href = "#cluster";
    target.replaceChildren("노드 네트워크를 만들거나 참가하면 쓸 수 있습니다. ", link);
  }
  function reading(root) {
    return [pinned, transient].some(icon => icon && root.contains(icon));
  }
  // Preserve keyboard focus and the note being read while other cards continue polling.
  function refreshContents(root, ...children) {
    if (!reading(root)) root.replaceChildren(...children);
  }
  window.ClusterHelp = {entries, mark, networkNotice, reading, refreshContents};
})();
