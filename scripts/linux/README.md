# Linux 실행 노드 배치

Ubuntu의 systemd 사용자 관리자, cgroup v2, 홈에 설치한 uv와 Python 3.13을 사용한다. 사용자가 소유한 파일만 들어 있는 새 배치 폴더를 준비한다.

네트워크를 만들거나 참가하기 전에는 서비스 단위 밖에서 실행해도 보호 경고와 함께 이 PC의 작업을 실행할 수 있다.

1. 저장소에서 배치할 커밋을 고른 뒤 아래 명령을 Bash에서 실행한다. JSON 큰따옴표를 비롯한 메타데이터가 아카이브 안에 그대로 들어간다.

   ```bash
   commit=$(git rev-parse HEAD)
   metadata=$(printf '{"format":"orbit-studio-build/1","commit":"%s"}' "$commit")
   git archive --format=tar.gz --add-virtual-file="orbit-build.json:$metadata" \
       -o "orbit-${commit:0:12}.tar.gz" "$commit"
   ```

2. 서버로 아카이브를 복사한다. 아래에서 `revision`에는 파일 이름의 커밋 12자를 넣는다. 새 폴더에 압축을 풀고 그 폴더에서 CPU 환경을 만든다.

   ```bash
   revision='여기에_커밋_12자'
   base="$HOME/orbit_studio_node"
   mkdir -p "$base"
   mkdir "$base/$revision"
   tar -xzf "orbit-$revision.tar.gz" -C "$base/$revision"
   cd "$base/$revision"
   uv venv --python 3.13 .venv
   uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
   uv pip install -r requirements.txt
   uv pip check
   ln -sfn "$revision" "$base/current"
   ```

3. `umask 077`을 설정하고 `scripts/linux/node.env.example`을 `$base/node.env`로 복사한다. 예시의 `/home/<user>`를 실제 홈의 절대 경로로 바꾼다. EnvironmentFile의 값에는 `%h`나 셸 변수를 쓸 수 없다. `BSK_SUPPORT_DATA_CACHE`에는 준비한 Basilisk 지원 자료를 둔다. 키 폴더는 배치 사본 밖에 둔다.

4. `scripts/linux/node.sh install-unit`과 `scripts/linux/node.sh start`를 차례로 실행한다. `scripts/linux/node.sh status`와 `scripts/linux/node.sh logs 50`으로 확인한다. 자동 시작은 사용자가 `systemctl --user enable orbit-studio-node.service`로 설정한다. 로그아웃 후에도 실행하려면 사용자가 서버 정책에 따라 `loginctl enable-linger "$USER"`를 설정한다.

5. 2대 시험 드라이버는 이 PC에서 `ssh -L 8013:127.0.0.1:8012 <서버>`로 전달한 터널을 사용한다. 일반 브라우저는 서버의 Host·Origin 검사 때문에 양쪽 포트 번호가 같아야 한다. 이 PC가 이미 8012를 쓰면 서버 `node.env`의 포트를 8013으로 바꾸고 단위를 재시작한다. `ssh -L 8013:127.0.0.1:8013 <서버>`로 연결한 뒤 `http://127.0.0.1:8013/`을 연다. 분산 실행 상태가 열린 뒤 가입·승인을 진행한다. 공급자 TCP 8444의 방화벽 허용 범위와 조정자까지의 연결은 사용자가 설정한다.

서비스를 제거할 때 `scripts/linux/node.sh uninstall-unit`을 실행한다. 완전히 폐기하려면 보관할 실행 기록과 키를 확인한 뒤 사용자가 `current` 링크, 해당 배치 사본, `node.env`, 상태·키·지원 자료 폴더를 지운다.
