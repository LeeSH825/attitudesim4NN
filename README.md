# Orbit Studio

Orbit Studio는 위성의 궤도·자세와 센서 측정값을 시뮬레이션하고, 같은 입력에서 자세 추정 필터를 학습·비교하는 로컬 웹앱입니다.

## 다른 Windows PC에 설치

1. 64비트 Python 3.13과 Windows용 Python Launcher를 설치합니다.
2. 최신 릴리스의 **Assets**에서 **Install-OrbitStudio.pyz**를 내려받아 실행합니다. [최신 릴리스](https://github.com/LeeSH825/attitudesim4NN/releases/latest)
3. 설치기가 앱, 초기 모델, Python 패키지를 준비한 뒤 브라우저에서 Orbit Studio를 엽니다. 이후에는 Windows 시작 메뉴의 **Orbit Studio**를 사용하세요. 설치 폴더의 `Start.cmd`로도 실행할 수 있습니다.

설치 파일을 더블 클릭해도 열리지 않으면 파일을 받은 폴더의 PowerShell에서 실행하세요.

```powershell
py -3.13 .\Install-OrbitStudio.pyz
```

기본 설치 위치는 `%LOCALAPPDATA%\OrbitStudio`입니다. 다른 드라이브에 설치하려면 최초 실행 시 `--install-dir "D:\OrbitStudio"`를 붙이세요. 설치와 업데이트, Basilisk의 최초 환경 모델 다운로드에는 인터넷 연결이 필요합니다.

## 앱 업데이트

앱은 화면을 열 때와 사용 중 15분마다 GitHub의 최신 정식 릴리스를 확인합니다. **업데이트 확인**으로 직접 조회할 수도 있습니다. 새 버전이 보이면 **다음 실행 때 업데이트**를 누르세요. 진행 중인 시뮬레이션이나 학습이 끝난 뒤 서버 터미널에서 Ctrl+C를 누르고, 시작 메뉴에서 Orbit Studio를 다시 엽니다.

실행기는 선택한 버전의 앱 파일을 다운로드하고 SHA-256과 실행 환경을 확인한 뒤 전환합니다. 다운로드나 설치 검사가 실패하면 기존 버전으로 시작합니다. 모델은 최초 설치 때 한 번 받고, Python 패키지 목록이 같으면 기존 가상환경을 재사용합니다.

학습 모델은 설치 폴더의 `state/runs/`, 실행 기록과 실험 결과는 `state/runtime/`, 직접 추가한 위성·지상국은 `state/config/`에 보관합니다. 생성된 학습·시뮬레이션 데이터는 배포 파일에서 제외했습니다. 기본 TLE 이력과 비콘 수신 기준 파일은 앱에 포함되어 있습니다. [데이터 생성과 필터 사용법](stage2_web/README.md)

## 개발 및 새 버전 배포

소스에서 실행하려면 프로젝트 루트에서 다음 명령을 사용합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m stage2_web
```

관리자는 변경 사항을 커밋하고 기본 브랜치에 푸시한 뒤, 새 정식 버전 태그를 푸시합니다. 예를 들어 최신 배포가 `v1.0.1`이면 다음 패치 버전은 다음과 같이 게시합니다.

```powershell
git push origin main
git tag v1.0.2
git push origin v1.0.2
```

GitHub Actions가 태그의 소스로 설치 파일을 빌드하고 검증한 뒤 Release를 공개합니다. 최초 모델 파일은 `v1.0.0`의 `my_filter-models.zip`에서 제공합니다. 공개된 릴리스의 태그와 첨부 파일은 그대로 유지하고, 수정 사항은 새 태그로 배포하세요. [배포 워크플로](.github/workflows/release.yml)
