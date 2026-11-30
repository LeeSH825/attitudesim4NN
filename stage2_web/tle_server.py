"""Read the local TLE server setting, including catalogs from earlier installations."""

import re
from urllib.parse import urlsplit

from srcs.configs.catalog_io import _publish_catalog, read_catalog_document
from srcs.configs.paths import STATE_ROOT
from srcs.scenario.tle_catalog import TLE_CATALOG_PATH


SETTINGS_PATH = STATE_ROOT / "settings" / "tle_server.json"
URL_ERROR = "호스트와 경로가 있는 HTTP(S) 주소를 공백 없이 ASCII 2048자 이내로 입력하세요. 포트는 1~65535이며 사용자 정보·쿼리·프래그먼트는 사용할 수 없습니다."
HOST_LABEL = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?")


def validate_url(value):
    url = value.strip() if isinstance(value, str) else ""
    if len(url) > 2048 or not re.fullmatch(r"[!-~]+", url) or any(c in url for c in "?#\\"):
        raise ValueError(URL_ERROR)
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError(URL_ERROR) from None
    if (parts.scheme not in ("http", "https") or not host or not parts.path.startswith("/")
            or "@" in parts.netloc or parts.netloc.endswith(":") or port == 0):
        raise ValueError(URL_ERROR)
    if parts.netloc.startswith("["):
        # urlsplit checks the IPv6 address. Also reject trailing text after the bracket.
        if ":" not in host or not re.fullmatch(r"\[[0-9a-fA-F:.]+\](?::[0-9]+)?", parts.netloc):
            raise ValueError(URL_ERROR)
    elif not all(HOST_LABEL.fullmatch(label) for label in host.removesuffix(".").split(".")):
        raise ValueError(URL_ERROR)
    return url


def get_tle_server():
    try:
        settings = read_catalog_document(SETTINGS_PATH)
    except FileNotFoundError:
        url = read_catalog_document(TLE_CATALOG_PATH).get("sync_api_url")
        if isinstance(url, str) and url.strip():
            return {"server_url": validate_url(url), "source": "catalog"}
        return {"server_url": None, "source": None}
    if not isinstance(settings, dict) or settings.keys() != {"server_url"}:
        raise ValueError("TLE 서버 주소 설정 형식을 확인하세요.")
    if settings["server_url"] is None:
        return {"server_url": None, "source": None}
    return {"server_url": validate_url(settings["server_url"]), "source": "user"}


def set_tle_server(value):
    url = None if value is None else validate_url(value)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _publish_catalog(SETTINGS_PATH, {"server_url": url})
    return {"server_url": url, "source": "user" if url else None}
