"""읽기 전용 L1B 압축 묶음을 대조하고 준비 폴더에 날짜별로 펼친다."""

from datetime import date
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic


ARCHIVE = re.compile(r"gracefo_1B_(\d{4}-\d{2}-\d{2})_RL04\.ascii\.noLRI\.tgz")
BUFFER_SIZE = 1024 * 1024


def _local_spelling(text, label):
    windows = text.replace("/", "\\")
    if re.match(r"^\\\\\?\\[A-Za-z]:\\", windows):
        windows = windows[4:]
        text = windows
    if (windows.startswith(("\\\\", "\\??\\")) or
            re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", text) and not re.match(r"^[A-Za-z]:", text)):
        raise ValueError(f"{label}에는 이 PC의 로컬 경로를 입력하세요.")
    if os.name == "nt":
        import ctypes
        drive = Path(text).absolute().drive
        if drive and ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4:
            raise ValueError(f"{label}에는 이 PC의 로컬 경로를 입력하세요.")
    return text


def local_input_path(value, label="입력", *, preserve_launch_path=False):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{label} 경로를 입력하세요.")
    if "\x00" in str(value):
        raise ValueError(f"{label} 경로의 형식을 확인하세요.")
    text = _local_spelling(str(value).strip(), label)
    try:
        expanded = Path(text).expanduser()
        path = Path(_local_spelling(str(expanded), label)).absolute()
        target = Path(_local_spelling(str(path.resolve()), label))
    except (OSError, RuntimeError):
        raise ValueError(f"{label} 경로를 확인하세요.") from None
    return path if preserve_launch_path else target


def _path(value, label, *, directory=False):
    path = local_input_path(value, label)
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{label} 경로와 종류를 확인하세요.")
    return str(path)


def validate_source(inputs):
    listing = inputs.get("sha_list")
    interpreter = local_input_path(inputs.get("python"), "원자료 처리 Python", preserve_launch_path=True)
    if os.name == "nt":
        executable = all(p.suffix.lower() == ".exe" for p in (interpreter, interpreter.resolve()))
    else:
        executable = os.access(interpreter, os.X_OK)
    if not interpreter.is_file() or not executable:
        raise ValueError("원자료 처리 Python에는 실행 가능한 Python 프로그램을 지정하세요.")
    return dict(archives=_path(inputs.get("archives"), "L1B 압축 파일 폴더", directory=True),
                sha_list="" if listing is None or isinstance(listing, str) and not listing.strip()
                else _path(listing, "기대 SHA-256 목록 파일"),
                python=str(interpreter))


def validate_field(inputs):
    return _path(inputs.get("field_inputs"), "기준 자기장 입력 폴더", directory=True)


def _iso_day(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _expected(path):
    """목록 전체의 해시는 원래 바이트로 구하되 날짜·크기·해시만 해석한다."""
    if not path:
        return None, "목록 없음"
    digest = hashlib.sha256()
    expected = {}
    with Path(path).open("rb") as stream:
        for index, raw in enumerate(stream, 1):
            digest.update(raw)
            line = raw.strip()
            if index == 1:
                line = line.removeprefix(b"\xef\xbb\xbf")
            if not line:
                continue
            fields = line.split(None, 3)
            if len(fields) < 3:
                raise ValueError(f"기대 목록 {index}행의 날짜, 크기, SHA-256을 확인하세요.")
            day = fields[0].decode("ascii", errors="replace")
            if (not _iso_day(day) or not fields[1].isdigit()
                    or not re.fullmatch(rb"[a-fA-F0-9]{64}", fields[2])):
                raise ValueError(f"기대 목록 {index}행의 날짜, 크기, SHA-256을 확인하세요.")
            identity = (int(fields[1]), fields[2].lower().decode("ascii"))
            if day in expected and expected[day] != identity:
                raise ValueError(f"기대 목록 {index}행의 날짜가 서로 다른 크기 또는 SHA-256으로 중복됩니다.")
            expected[day] = identity
    return expected, digest.hexdigest()


class _Meter:
    """대용량 파일을 읽는 동안에도 취소를 확인하고 진행률을 갱신한다."""

    def __init__(self, total, progress):
        self.total = max(1, total)
        self.done = 0
        self.report = progress
        self.last = -1.

    def advance(self, count, message, *, force=False):
        self.done += count
        now = monotonic()
        if self.report is not None and (force or now - self.last >= 0.5):
            self.report(min(99, self.done * 100 // self.total), message)
            self.last = now


def inspect_archives(source, progress=None):
    root = Path(source["archives"])
    expected, list_hash = _expected(source["sha_list"])
    archives = []
    for file in sorted(root.glob("gracefo_1B_*_RL04.ascii.noLRI.tgz")):
        match = ARCHIVE.fullmatch(file.name)
        if match and file.is_file() and _iso_day(match[1]):
            archives.append((match[1], file))
    if not archives:
        raise ValueError("폴더에서 날짜가 있는 GRACE-FO L1B 압축 파일을 찾지 못했습니다.")
    meter = _Meter(sum(file.stat().st_size for _, file in archives), progress)
    rows = []
    for day, file in archives:
        digest = hashlib.sha256()
        size = 0
        with file.open("rb") as stream:
            while block := stream.read(BUFFER_SIZE):
                digest.update(block)
                size += len(block)
                meter.advance(len(block), f"{day} SHA-256 확인 중")
        actual = digest.hexdigest()
        if expected is None:
            status = "목록 없음"
        elif day not in expected:
            status = "목록에 없음"
        else:
            status = "일치" if expected[day] == (size, actual) else "불일치"
        rows.append(dict(date=day, size=size, sha256=actual, match=status,
                         accepted=status in ("목록 없음", "일치")))
    return dict(dates=rows, sha_list_sha256=list_hash)


def _checksum(path, hashes):
    remaining = hashes.copy()
    with path.open(encoding="ascii") as stream:
        for line in stream:
            match = re.fullmatch(r"\s*([a-fA-F0-9]{32})\s+\*?(?:\./)?(\S+)\s*", line)
            if match and match[2] in hashes:
                name = match[2]
                if match[1].lower() != hashes[name]:
                    raise ValueError(f"{name}의 MD5가 압축 파일의 checksum과 다릅니다.")
                remaining.pop(name, None)
    if remaining:
        raise ValueError(f"압축 파일의 checksum에 {next(iter(remaining))} MD5가 없습니다.")


def _product_groups(day):
    return {f"{product}_{day}_{satellite}_04.txt": "gnv" if product == "GNV1B" else "l1b"
            for product in ("SCA1B", "IMU1B", "MAG1B", "GNI1B", "GNV1B") for satellite in "CD"}


def _extract_day(archive, row, temp, meter):
    day = row["date"]
    folders = {name: temp / name for name in ("l1b", "gnv")}
    for folder in folders.values():
        folder.mkdir()
    products = _product_groups(day)
    checksum = folders["l1b"] / "checksum"
    digest = hashlib.sha256()
    hashes = {}
    # 동일한 파일 핸들에서 SHA-256을 확인한 뒤 TAR을 읽는다.
    with archive.open("rb") as source:
        before = os.fstat(source.fileno())
        while block := source.read(BUFFER_SIZE):
            digest.update(block)
            meter.advance(len(block), f"{day} 압축 파일 재확인 중")
        if before.st_size != row["size"] or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"{day} 압축 파일이 확인 뒤에 바뀌었습니다. 원자료 확인을 다시 실행하세요.")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r|gz") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                win = PureWindowsPath(member.name)
                if (not member.isfile() or path.is_absolute() or win.anchor or ".." in path.parts
                        or "\\" in member.name or ":" in member.name):
                    raise ValueError(f"{day} 압축 파일에 허용되지 않는 경로 또는 파일 종류가 있습니다.")
                name = path.name
                if name == "checksum":
                    target = checksum
                elif name in products:
                    target = folders[products[name]] / name
                else:
                    continue
                if target.exists():
                    raise ValueError(f"{day} 압축 파일에 {name}이 두 번 들어 있습니다.")
                md5 = hashlib.md5(usedforsecurity=False)
                with tar.extractfile(member) as entry, target.open("xb") as output:
                    while block := entry.read(BUFFER_SIZE):
                        md5.update(block)
                        output.write(block)
                        meter.advance(0, f"{day} 자료 추출 중")
                if name != "checksum":
                    hashes[name] = md5.hexdigest()
        if os.fstat(source.fileno()).st_mtime_ns != before.st_mtime_ns:
            raise ValueError(f"{day} 압축 파일이 추출 중에 바뀌었습니다.")
    if set(hashes) != set(products) or not checksum.is_file():
        raise ValueError(f"{day} 압축 파일에서 필요한 제품 또는 checksum이 누락되었습니다.")
    _checksum(checksum, hashes)
    shutil.copyfile(checksum, folders["gnv"] / "checksum")


def _plain_output(path, directory):
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return
    if (stat.S_ISLNK(entry.st_mode)
            or getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("추출 저장 위치에 다른 파일이나 폴더로 이어지는 연결이 있습니다.")
    if not (stat.S_ISDIR(entry.st_mode) if directory else stat.S_ISREG(entry.st_mode)):
        raise ValueError("추출 저장 파일 또는 폴더의 종류를 확인하세요.")


def _check_outputs(root, rows):
    """부모 폴더부터 검사하여 다른 위치로 연결된 경로 밑으로 들어가지 않는다."""
    _plain_output(root, True)
    for group in ("l1b", "gnv", "extracted_days"):
        _plain_output(root / group, True)
    for row in rows:
        day = row["date"]
        if not _iso_day(day):
            raise ValueError("추출할 날짜 형식이 올바르지 않습니다.")
        _plain_output(root / "extracted_days" / day, False)
        for group in ("gnv", "l1b"):
            folder = root / group / day
            _plain_output(folder, True)
            _plain_output(folder / "checksum", False)
        for name, group in _product_groups(day).items():
            _plain_output(root / group / day / name, False)


def extract_archives(root, source, inspection, progress=None):
    root = Path(root).absolute()
    archive_root = Path(source["archives"]).resolve()
    if root.resolve() != root:
        raise ValueError("준비 폴더가 다른 위치에 연결되어 있습니다.")
    if root.is_relative_to(archive_root) or archive_root.is_relative_to(root):
        raise ValueError("준비 폴더와 L1B 압축 파일 폴더를 분리하세요.")
    rows = [row for row in inspection["dates"] if row["accepted"]]
    if not rows:
        raise ValueError("추출할 수 있는 날짜가 없습니다. 원자료 확인 결과를 확인하세요.")
    _check_outputs(root, rows)
    meter = _Meter(sum(row["size"] for row in rows), progress)
    marks = root / "extracted_days"
    for parent in (root / "l1b", root / "gnv", marks):
        parent.mkdir(exist_ok=True, parents=True)
    for row in rows:
        day = row["date"]
        marker = marks / day
        targets = [root / name / day for name in ("l1b", "gnv")]
        required = [root / group / day / name for name, group in _product_groups(day).items()]
        required.extend(path / "checksum" for path in targets)
        if (marker.is_file() and marker.read_text(encoding="ascii") == row["sha256"]
                and all(path.is_file() for path in required)):
            meter.advance(row["size"], f"{day} 완료 표지 확인", force=True)
            continue
        archive = archive_root / f"gracefo_1B_{day}_RL04.ascii.noLRI.tgz"
        with TemporaryDirectory(dir=root, prefix="unpack-") as temporary:
            temp = Path(temporary)
            try:
                _extract_day(archive, row, temp, meter)
            except (tarfile.TarError, EOFError, UnicodeError) as exc:
                raise ValueError(f"{day} 압축 파일 또는 checksum 형식을 확인하세요.") from exc
            marker.unlink(missing_ok=True)
            for destination in targets:
                name = destination.parent.name
                if destination.exists():
                    destination.rename(temp / (name + "-previous"))
                (temp / name).rename(destination)
            marker.write_text(row["sha256"], encoding="ascii")
    return {"dates": [row["date"] for row in rows]}
