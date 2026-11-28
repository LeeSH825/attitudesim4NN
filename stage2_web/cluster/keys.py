"""전용 폴더 및 파일의 실제 소유자와 접근 권한을 비밀 사용 전에 확인한다."""

import ctypes
from ctypes import wintypes
from functools import lru_cache
import os
from pathlib import Path
import stat


class PrivateAccessError(ValueError):
    """이 PC의 경로와 ACL 진단만 담는다. 인증된 로컬 화면에 표시할 수 있다."""


class SecurityAttributes(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("descriptor", ctypes.c_void_p),
                ("inherit_handle", wintypes.BOOL)]


@lru_cache(maxsize=1)
def _windows():
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ptr, dword, wide = ctypes.c_void_p, wintypes.DWORD, wintypes.LPCWSTR
    out = ctypes.POINTER(ptr)
    signatures = (
        (kernel.GetCurrentProcess, ptr, []),
        (kernel.CloseHandle, wintypes.BOOL, [ptr]),
        (kernel.LocalFree, ptr, [ptr]),
        (kernel.CreateDirectoryW, wintypes.BOOL, [wide, ctypes.POINTER(SecurityAttributes)]),
        (adv.OpenProcessToken, wintypes.BOOL, [ptr, dword, out]),
        (adv.GetTokenInformation, wintypes.BOOL, [ptr, dword, ptr, dword, ctypes.POINTER(dword)]),
        (adv.ConvertSidToStringSidW, wintypes.BOOL, [ptr, out]),
        (adv.ConvertStringSecurityDescriptorToSecurityDescriptorW, wintypes.BOOL, [wide, dword, out, ptr]),
        (adv.GetNamedSecurityInfoW, dword, [wide, dword, dword, out, out, out, out, out]),
        (adv.GetAce, wintypes.BOOL, [ptr, dword, out]),
    )
    for func, result, args in signatures:
        func.restype, func.argtypes = result, args
    return adv, kernel


def _ok(value):
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())


def _sid_string(sid):
    adv, kernel = _windows()
    buffer = ctypes.c_void_p()
    _ok(adv.ConvertSidToStringSidW(sid, ctypes.byref(buffer)))
    try:
        return ctypes.wstring_at(buffer)
    finally:
        kernel.LocalFree(buffer)


def _user_sid():
    adv, kernel = _windows()
    token, needed = ctypes.c_void_p(), wintypes.DWORD()
    _ok(adv.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)))
    try:
        adv.GetTokenInformation(token, 1, None, 0, ctypes.byref(needed))
        buffer = ctypes.create_string_buffer(needed.value)
        _ok(adv.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(needed)))
        return _sid_string(ctypes.c_void_p.from_buffer(buffer).value)
    finally:
        kernel.CloseHandle(token)


def _create_windows(path):
    adv, kernel = _windows()
    sddl = f"D:P(A;OICI;FA;;;{_user_sid()})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    sd = ctypes.c_void_p()
    _ok(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None))
    try:
        attrs = SecurityAttributes(ctypes.sizeof(SecurityAttributes), sd, False)
        if not kernel.CreateDirectoryW(str(path), ctypes.byref(attrs)):
            if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
                _ok(False)
    finally:
        kernel.LocalFree(sd)


def _check_windows(path):
    adv, kernel = _windows()
    owner, dacl, sd = (ctypes.c_void_p() for _ in range(3))
    result = adv.GetNamedSecurityInfoW(str(path), 1, 5, ctypes.byref(owner), None,
                                       ctypes.byref(dacl), None, ctypes.byref(sd))
    if result:
        raise ctypes.WinError(result)
    try:
        user = _user_sid()
        allowed = {user, "S-1-5-18", "S-1-5-32-544"}
        actual_owner = _sid_string(owner)
        if actual_owner not in allowed:
            raise PrivateAccessError(f"키 경로 {path}의 소유자 SID {actual_owner}는 허용되지 않습니다.")
        if actual_owner in (user, "S-1-5-32-544"):
            allowed.update(("S-1-3-4", "S-1-3-0"))
        if not dacl.value:
            raise PrivateAccessError(f"키 경로 {path}에 DACL이 없습니다 (NULL DACL).")
        # ACL.AceCount and ACE_HEADER use fixed-width Windows data layouts.
        count = ctypes.c_uint16.from_address(dacl.value + 4).value
        for i in range(count):
            ace = ctypes.c_void_p()
            _ok(adv.GetAce(dacl, i, ctypes.byref(ace)))
            kind = ctypes.c_ubyte.from_address(ace.value).value
            if kind in (1, 6, 10, 12):  # Deny ACEs never grant access.
                continue
            if kind not in (0, 5, 9, 11):
                raise PrivateAccessError(f"키 경로 {path}에 확인할 수 없는 ACE 종류 {kind}가 있습니다.")
            offset = 8
            if kind in (5, 11):  # ACCESS_ALLOWED_[CALLBACK_]OBJECT_ACE, optional GUIDs
                flags = ctypes.c_uint32.from_address(ace.value + 8).value
                offset = 12 + 16 * ((flags & 1 != 0) + (flags & 2 != 0))
            sid = _sid_string(ace.value + offset)
            if sid not in allowed:
                raise PrivateAccessError(f"키 경로 {path}에 허용되지 않은 접근 SID {sid}가 있습니다.")
    finally:
        kernel.LocalFree(sd)


def check_private(path, *, directory=False):
    path = Path(path)
    try:
        info = path.lstat()
        correct_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
        if not correct_type or path.resolve() != path.absolute() or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ) or (not directory and info.st_nlink != 1):
            raise PrivateAccessError(f"키 저장 위치의 파일 종류 또는 연결 경로를 확인하세요 ({path}).")
        if os.name == "nt":
            _check_windows(path)
        elif info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != (0o700 if directory else 0o600):
            raise PrivateAccessError(f"키 경로 {path}의 소유자와 전용 접근 권한을 확인하세요.")
    except OSError as exc:
        raise PrivateAccessError(f"키 경로 {path}의 접근 권한을 확인할 수 없습니다 (오류 {exc.errno}).") from None


def ensure_key_dir(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            _create_windows(path)
        else:
            path.mkdir(mode=0o700, exist_ok=True)
    check_private(path, directory=True)
    return path


def read_secret(path):
    path = Path(path)
    check_private(path.parent, directory=True)
    check_private(path)
    return path.read_bytes()


def write_secret(path, data):
    path = Path(path)
    check_private(path.parent, directory=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            check_private(path)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        check_private(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
