"""Check and stage GitHub Releases without changing the running application."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import http.client
import json
import ntpath
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import stat
import subprocess
import tempfile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zipfile
import zlib


APP_ASSET = "my_filter-release.zip"
MODELS_ASSET = "my_filter-models.zip"
MODEL_RECEIPT = ".orbit-model-release.json"
MAX_DOWNLOAD = 2 * 1024**3
MAX_EXTRACTED = 4 * 1024**3
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
VERSION = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
DOWNLOAD_HOSTS = {"api.github.com", "release-assets.githubusercontent.com",
                  "objects.githubusercontent.com", "github-releases.githubusercontent.com"}


class UpdateError(ValueError):
    """An update was not staged. The current version can still be used."""


def _version(tag):
    match = VERSION.fullmatch(tag) if isinstance(tag, str) and len(tag) < 100 else None
    if not match:
        raise UpdateError("릴리스 태그는 v1.2.3 형식이어야 합니다.")
    return tuple(int(n) for n in match.groups())


def _repository(repo):
    if (not isinstance(repo, str) or len(repo) > 150 or not REPOSITORY.fullmatch(repo)
            or repo.rsplit("/", 1)[1] in (".", "..")):
        raise UpdateError("GitHub 저장소를 소유자/저장소 형식으로 지정하세요.")
    return repo


def _read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise UpdateError(f"{path.name} 파일을 읽을 수 없습니다.") from exc
    if not isinstance(data, dict):
        raise UpdateError(f"{path.name} 파일의 JSON 형식을 확인하세요.")
    return data


def _token():
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        if value := os.environ.get(key):
            return value.strip()
    gh = shutil.which("gh")
    if gh:
        try:
            result = subprocess.run([gh, "auth", "token", "--hostname", "github.com"],
                                    stdin=subprocess.DEVNULL, capture_output=True,
                                    timeout=5, check=False)
            if result.returncode == 0:
                return result.stdout.decode("ascii").strip()
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            pass
    return ""


class _ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if dest.scheme != "https" or dest.netloc.lower() not in DOWNLOAD_HOSTS:
            raise UpdateError("GitHub 릴리스 다운로드 주소를 확인할 수 없습니다.")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and dest.hostname != "api.github.com":
            redirected.remove_header("Authorization")
        return redirected


@contextmanager
def _api(path, *, binary=False):
    headers = {"User-Agent": "Orbit-Studio-updater", "X-GitHub-Api-Version": "2022-11-28",
               "Accept": "application/octet-stream" if binary else "application/vnd.github+json"}
    if token := _token():
        headers["Authorization"] = f"Bearer {token}"
    try:
        req = Request("https://api.github.com" + path, headers=headers)
        with build_opener(_ReleaseRedirect()).open(req, timeout=40) as response:
            yield response
    except HTTPError as exc:
        status = exc.code
        exc.close()
        raise UpdateError(f"GitHub 요청이 실패했습니다 (HTTP {status}). 저장소와 릴리스 접근 권한을 확인하세요.") from exc
    except (URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
        raise UpdateError(f"GitHub에 연결할 수 없습니다. {_connection_cause(exc)}") from exc


def _connection_cause(exc):
    """Say why no GitHub response arrived, so a certificate or DNS failure is not read as being offline."""
    reason = exc.reason if isinstance(exc, URLError) else exc
    # A proxy address may carry a user name and password.
    detail = re.sub(r"//[^/@\s]+@", "//", " ".join(str(reason).split()))[:160]
    if isinstance(reason, ssl.SSLCertVerificationError):
        return (f"HTTPS 인증서를 확인하지 못했습니다 ({getattr(reason, 'verify_message', None) or detail}). "
                "이 컴퓨터의 날짜·시각과 Windows 루트 인증서를 확인하세요.")
    if isinstance(reason, socket.gaierror):
        return "GitHub 주소를 찾지 못했습니다 (DNS). 네트워크와 DNS 설정을 확인하세요."
    if isinstance(reason, TimeoutError):
        return "응답 시간이 초과되었습니다. 방화벽, 프록시, 네트워크 상태를 확인하세요."
    if "Tunnel connection failed" in detail:
        return f"프록시가 연결을 거부했습니다 ({detail.removeprefix('Tunnel connection failed: ')}). 프록시 설정을 확인하세요."
    if isinstance(reason, ssl.SSLError):
        return f"HTTPS 연결을 맺지 못했습니다 ({detail}). 프록시나 보안 프로그램의 HTTPS 검사를 확인하세요."
    if isinstance(reason, (ConnectionError, http.client.HTTPException)):
        return "연결이 거부되었거나 도중에 끊겼습니다. 네트워크 상태를 확인하고 다시 시도하세요."
    if getattr(reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return "네트워크에 연결되어 있지 않거나 GitHub까지 가는 경로가 없습니다. 인터넷 연결을 확인하세요."
    return f"인터넷 연결을 확인하세요 ({type(reason).__name__}: {detail})."


def _release(repo, tag=None):
    repo = _repository(repo)
    if tag is not None:
        _version(tag)
    endpoint = "latest" if tag is None else f"tags/{tag}"
    with _api(f"/repos/{repo}/releases/{endpoint}") as response:
        limit = 4 * 1024**2
        data = response.read(limit + 1)
    if len(data) > limit:
        raise UpdateError("GitHub 릴리스 정보가 너무 큽니다.")
    try:
        info = json.loads(data)
    except ValueError as exc:
        raise UpdateError("GitHub 릴리스 정보를 해석할 수 없습니다.") from exc
    if not isinstance(info, dict) or info.get("draft") is not False or info.get("prerelease") is not False:
        raise UpdateError("게시된 정식 릴리스를 찾을 수 없습니다.")
    _version(info.get("tag_name"))
    if tag is not None and info["tag_name"] != tag:
        raise UpdateError("요청한 버전과 GitHub 릴리스 태그가 다릅니다.")
    return info


def _asset(release, name):
    assets = release.get("assets")
    items = [a for a in assets if isinstance(a, dict) and a.get("name") == name] if isinstance(assets, list) else []
    if len(items) != 1 or items[0].get("state") != "uploaded":
        raise UpdateError(f"릴리스에서 {name} 파일을 찾을 수 없습니다.")
    asset = items[0]
    digest = asset.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise UpdateError(f"GitHub에서 {name}의 SHA-256을 확인할 수 없습니다.")
    if (type(asset.get("size")) is not int or not 0 < asset["size"] <= MAX_DOWNLOAD
            or type(asset.get("id")) is not int or asset["id"] < 1):
        raise UpdateError(f"{name}의 다운로드 정보를 확인하세요.")
    return asset


def _download(repo, asset, target):
    checksum = hashlib.sha256()
    count = 0
    with _api(f"/repos/{repo}/releases/assets/{asset['id']}", binary=True) as response, target.open("xb") as out:
        while chunk := response.read(1024**2):
            count += len(chunk)
            if count > asset["size"]:
                raise UpdateError("다운로드한 파일이 GitHub에 기록된 크기를 초과했습니다.")
            checksum.update(chunk)
            out.write(chunk)
    if count != asset["size"] or "sha256:" + checksum.hexdigest() != asset["digest"]:
        raise UpdateError("릴리스 파일의 크기 또는 SHA-256이 일치하지 않습니다. 다운로드를 다시 시도하세요.")


def _entries(archive, prefix):
    infos = archive.infolist()
    if len(infos) > 30000 or sum(info.file_size for info in infos) > MAX_EXTRACTED:
        raise UpdateError("릴리스 압축 해제 한도를 초과했습니다.")
    seen = {}
    for info in infos:
        name = info.orig_filename.removesuffix("/")
        parts = name.split("/")
        if (parts[0] != prefix or (len(parts) == 1 and not info.is_dir())
                or any(p in ("", ".", "..") or p.endswith((".", " "))
                       or re.search(r'[<>:"\\|?*\x00-\x1f]', p)
                       or ntpath.isreserved(p) for p in parts)):
            raise UpdateError("릴리스 ZIP에 허용되지 않는 파일 경로가 있습니다.")
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (mode not in (0, stat.S_IFREG, stat.S_IFDIR) or info.external_attr & 0x400
                or info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise UpdateError("릴리스 ZIP에 지원하지 않는 파일 형식이 있습니다.")
        for i in range(1, len(parts) + 1):
            entry = "/".join(parts[:i])
            previous = seen.get(entry.casefold())
            is_dir = i < len(parts) or info.is_dir()
            if previous and (previous != (entry, True) or not is_dir):
                raise UpdateError("릴리스 ZIP 파일 경로가 서로 충돌합니다.")
            seen[entry.casefold()] = (entry, is_dir)
        yield info, Path(*parts)


def _extract(archive, destination, prefix):
    destination.mkdir()
    with zipfile.ZipFile(archive) as zipped:
        for info, path in _entries(zipped, prefix):
            output = destination / path
            if info.is_dir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(info) as src, output.open("xb") as out:
                    shutil.copyfileobj(src, out, 1024**2)


def _validate_app(version_dir, tag):
    app = version_dir / "my_filter"
    if (_read_json(app / "release.json").get("tag") != tag
            or not (app / "stage2_web/__main__.py").is_file()
            or not (app / "requirements.txt").is_file()):
        raise UpdateError("앱 파일 또는 버전 정보가 올바르지 않습니다.")


def _is_published(folder, tag, asset):
    if folder.is_symlink() or (hasattr(folder, "is_junction") and folder.is_junction()):
        raise UpdateError("버전 경로는 일반 폴더여야 합니다.")
    if not folder.exists():
        return False
    _validate_app(folder, tag)
    if _read_json(folder / ".github-asset.json").get("digest") != asset["digest"]:
        raise UpdateError("같은 태그로 저장된 기존 릴리스의 SHA-256이 다릅니다.")
    return True


def _rename_payload(payload, target):
    # A Windows scanner can briefly hold a file inside the extracted directory.
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0):
        try:
            payload.rename(target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or target.exists():
                raise
            sleep(delay)
    payload.rename(target)


def _publish(root, repo, release):
    tag = release["tag_name"]
    asset = _asset(release, APP_ASSET)
    versions = root / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    if versions.resolve() != root / "versions":
        raise UpdateError("버전 저장소는 설치 폴더 안의 일반 디렉터리여야 합니다.")
    target = versions / tag
    if not _is_published(target, tag, asset):
        with tempfile.TemporaryDirectory(dir=versions, prefix=".update-") as scratch:
            workspace = Path(scratch)
            archive, payload = workspace / "release.zip", workspace / "payload"
            _download(repo, asset, archive)
            _extract(archive, payload, "my_filter")
            _validate_app(payload, tag)
            (payload / ".github-asset.json").write_text(json.dumps({"digest": asset["digest"]}), encoding="utf-8")
            try:
                _rename_payload(payload, target)
            except OSError:
                # A concurrent stage may have published the exact same release.
                if not _is_published(target, tag, asset):
                    raise
    return {"tag": tag, "staged": True}


@contextmanager
def _update_errors():
    try:
        yield
    except (OSError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise UpdateError("릴리스 파일을 읽거나 저장할 수 없습니다. 파일과 설치 폴더의 여유 공간·권한을 확인하세요.") from exc


def install_release(install_root, repository, tag):
    """Download and stage a pinned version, including on first install."""
    _version(tag)
    with _update_errors():
        return _publish(Path(install_root).resolve(), repository, _release(repository, tag))


def install_models(repository, tag, destination):
    """Install optional initial model files into a fresh runs directory."""
    _version(tag)
    with _update_errors():
        destination = Path(destination).absolute()
        if (destination.is_symlink() or (hasattr(destination, "is_junction") and destination.is_junction())
                or (destination.exists() and not destination.is_dir())):
            raise UpdateError("기존 모델이 있는 폴더에 릴리스 모델을 설치할 수 없습니다.")
        asset = _asset(_release(repository, tag), MODELS_ASSET)
        receipt = {"repository": repository.casefold(), "tag": tag, "asset": MODELS_ASSET,
                   "id": asset["id"], "digest": asset["digest"]}
        marker = destination / MODEL_RECEIPT
        if destination.is_dir() and any(destination.iterdir()):
            if marker.is_file() and not marker.is_symlink() and _read_json(marker) == receipt:
                return {"tag": tag, "staged": True}
            raise UpdateError("기존 모델이 있는 폴더에 릴리스 모델을 설치할 수 없습니다.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".models-") as temp:
            archive, payload = Path(temp) / "models.zip", Path(temp) / "payload"
            _download(repository, asset, archive)
            _extract(archive, payload, "runs")
            models = payload / "runs"
            if not any(p.is_file() for p in models.rglob("*.pt")):
                raise UpdateError("릴리스에 모델 체크포인트가 없습니다.")
            # Publish the receipt with the models so an interrupted first install can resume.
            with (models / MODEL_RECEIPT).open("x", encoding="utf-8") as out:
                json.dump(receipt, out)
            if destination.exists():
                destination.rmdir()  # Succeeds only when still empty.
            models.rename(destination)
        return {"tag": tag, "staged": True}


def _update(install_root, *, stage_files, tag=None):
    root = Path(install_root).resolve()
    with _update_errors():
        repo = _repository(_read_json(root / "install.json").get("repository"))
        current = _read_json(root / "current.json").get("tag")
        current_version = _version(current)
        release = _release(repo, tag)
        latest = release["tag_name"]
        available = _version(latest) > current_version
        if available:
            _asset(release, APP_ASSET)
        result = {"current": current, "tag": latest, "available": available}
        if stage_files:
            result["staged"] = available
            if available:
                _publish(root, repo, release)
        return result


def check(install_root):
    """Return installed tag, latest tag and whether a newer stable version exists."""
    return _update(install_root, stage_files=False)


def stage(install_root, tag=None):
    """Stage a newer stable release. The launcher activates it separately."""
    return _update(install_root, stage_files=True, tag=tag)


def main():
    parser = argparse.ArgumentParser(description="Orbit Studio GitHub Release 업데이트")
    parser.add_argument("--install-root", required=True, type=Path)
    parser.add_argument("command", choices=("check", "stage"))
    parser.add_argument("--tag", help="준비할 릴리스 버전")
    args = parser.parse_args()
    if args.command == "check" and args.tag is not None:
        parser.error("--tag는 stage에서 사용할 수 있습니다.")
    try:
        result = check(args.install_root) if args.command == "check" else stage(args.install_root, args.tag)
    except UpdateError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True))
        raise SystemExit(1) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
