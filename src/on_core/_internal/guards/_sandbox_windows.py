"""Windows MXC shell sandbox backend (``wxc-exec.exe``, ProcessContainer).

Pure stdlib, Windows-only. Kept separate from the macOS Seatbelt and Linux
Bubblewrap backends so Windows binary lookup, ``--probe`` JSON parsing,
``MXC_CONFIG_BASE64`` request construction, and standalone installation stay
completely isolated.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..primitives.confined_fs import PinnedRoot, RootInput, verify_pinned_root
from ..primitives.persistence import user_dir

WXC_EXEC_ENV_VAR = "ON_HARNESS_WXC_EXEC"
MXC_CONFIG_ENV_VAR = "MXC_CONFIG_BASE64"
DEFAULT_MXC_VERSION = "v1.3.0"

_PROBE_TIMEOUT_S = 3.0
_MXC_SCHEMA_VERSION = "1.0.0"
_WXC_FILENAME = "wxc-exec.exe"
_GITHUB_API_TAG = "https://api.github.com/repos/microsoft/mxc/releases/tags/{tag}"
_GITHUB_API_LATEST = "https://api.github.com/repos/microsoft/mxc/releases/latest"
_USER_AGENT = "OnHarness-fetch-mxc"
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)
_TAIL_CACHE_BYTES = 128 * 1024
_READ_CHUNK_BYTES = 256 * 1024


# ---------------------------------------------------------------------------
# 1. Path & binary discovery
# ---------------------------------------------------------------------------


def _dedupe_strings(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return tuple(result)


def _normalize_win_path(raw: RootInput) -> str:
    if isinstance(raw, PinnedRoot):
        verified = verify_pinned_root(raw)
        text = str(verified).strip()
        if any(ch in text for ch in ("\0", "\n", "\r")):
            raise ValueError(f"unsupported control character in sandbox path: {raw!r}")
        return text
    text = str(raw).strip()
    if not text:
        return ""
    if any(ch in text for ch in ("\0", "\n", "\r")):
        raise ValueError(f"unsupported control character in sandbox path: {text!r}")
    if os.name == "nt":
        try:
            return str(Path(text).expanduser().resolve())
        except OSError:
            return text
    return text


def _bundled_wxc_candidates() -> tuple[Path, ...]:
    """Candidate locations where ``wxc-exec.exe`` may be bundled or cached."""
    here = Path(__file__).resolve()
    app_root = next(
        (parent for parent in here.parents if (parent / "pyproject.toml").is_file()),
        here.parents[3],
    )
    return (
        app_root / "bin" / _WXC_FILENAME,
        user_dir() / "bin" / _WXC_FILENAME,
    )


def resolve_wxc_exec() -> str | None:
    """Locate ``wxc-exec.exe`` via an absolute env override or bundled/cached bin.

    Never searches ``PATH`` or the current working directory: on Windows both
    are attacker-influenced (e.g. a cloned repo shipping its own
    ``wxc-exec.exe``), and a pre-existing binary found there is not
    signature-verified. Relative overrides are rejected for the same reason.
    """
    override = os.environ.get(WXC_EXEC_ENV_VAR, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_absolute():
            return None
        return str(candidate) if candidate.is_file() else None
    for candidate in _bundled_wxc_candidates():
        if candidate.is_file():
            return str(candidate)
    return None


def windows_temp_writable_dirs() -> tuple[str, ...]:
    """Canonical Windows temp directories needed by shells and dev tools."""
    candidates = [tempfile.gettempdir()]
    candidates.extend(val for var in ("TEMP", "TMP") if (val := os.environ.get(var, "").strip()))
    return _dedupe_strings([_normalize_win_path(item) for item in candidates])


def _drive_root(path_text: str) -> str:
    """Extract a Windows drive root like ``C:\\`` from an absolute path."""
    if len(path_text) >= 2 and path_text[1] == ":" and path_text[0].isalpha():
        return f"{path_text[0].upper()}:\\"
    return ""


def _windows_readonly_roots(writable_paths: Sequence[str], cwd: str) -> tuple[str, ...]:
    """Build drive-level read-only roots so host tools and reads stay accessible."""
    roots: list[str] = []
    if sys_drive := os.environ.get("SystemDrive", "").strip():
        roots.append(_drive_root(sys_drive + "\\"))
    roots.extend(_drive_root(p) for p in (*writable_paths, cwd))
    if os.name == "nt":
        # Include other mounted local drives so read-only inspection works across drives.
        try:
            import ctypes

            bitmask = int(ctypes.windll.kernel32.GetLogicalDrives())
            roots.extend(f"{chr(ord('A') + i)}:\\" for i in range(26) if bitmask & (1 << i))
        except Exception:  # noqa: BLE001 - best-effort drive enumeration
            pass
    return _dedupe_strings(roots) or ("C:\\",)


# ---------------------------------------------------------------------------
# 2. Probe, request builder, and command wrap
# ---------------------------------------------------------------------------


def _probe_payload_error(stdout: str) -> str | None:
    """Inspect ``wxc-exec.exe --probe`` JSON stdout and return a block reason if any."""
    text = stdout.strip()
    if not text:
        return "wxc-exec.exe probe returned empty output"
    try:
        payload: Any = json.loads(text)
    except ValueError:
        return "wxc-exec.exe probe returned invalid JSON"
    if not isinstance(payload, dict):
        return "wxc-exec.exe probe returned non-object JSON"
    if payload.get("needsDaclAugmentation"):
        return "Windows host requires one-time MXC DACL setup"
    probes = payload.get("probes")
    if not isinstance(probes, dict) or probes.get("baseContainerApiPresent") is not True:
        return "Windows ProcessContainer API unavailable"
    return None


def probe_mxc() -> tuple[bool, str, str | None, bool]:
    """Probe Windows MXC ``wxc-exec.exe --probe``: ``(enabled, reason, exe, installable)``.

    Verifies the Authenticode signature of the resolved binary before running
    ``--probe`` or returning it as enabled, so a tampered pre-existing binary
    (or an unsigned ``ON_HARNESS_WXC_EXEC`` override) fails closed.
    """
    exe = resolve_wxc_exec()
    if exe is None:
        if os.environ.get(WXC_EXEC_ENV_VAR, "").strip():
            return False, f"{WXC_EXEC_ENV_VAR} not found", None, False
        return False, "MXC (wxc-exec.exe) is not installed", None, True
    try:
        verify_wxc_signature(Path(exe))
    except RuntimeError as exc:
        return False, str(exc), None, False
    try:
        completed = subprocess.run(
            [exe, "--probe"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, "wxc-exec.exe unavailable", None, False
    if completed.returncode != 0:
        return False, "wxc-exec.exe probe failed", None, False
    if error := _probe_payload_error(completed.stdout or ""):
        return False, error, None, False
    return True, "", exe, False


def mxc_request(
    command: str,
    cwd: RootInput,
    writable_dirs: Sequence[RootInput],
    *,
    comspec: str | None = None,
) -> dict[str, Any]:
    """Build a verified MXC v1.0.0 ``processcontainer`` request dictionary.

    Semantics mirror macOS Seatbelt and Linux bwrap: host filesystem reads and
    outbound network are allowed, while writes stay in ``writable_dirs`` + temp.
    """
    if "\0" in command:
        raise ValueError("NUL byte is not allowed in shell command")
    shell_exe = (comspec or os.environ.get("COMSPEC") or r"C:\Windows\System32\cmd.exe").strip()
    cwd_str = _normalize_win_path(cwd)
    rw_paths = _dedupe_strings(
        [*(_normalize_win_path(item) for item in writable_dirs), *windows_temp_writable_dirs()]
    )
    ro_paths = _windows_readonly_roots(rw_paths, cwd_str)
    # `/d` disables AutoRun registry commands; `/s` strips exactly the outer
    # quote pair so inner quotes in `command` pass through verbatim.
    return {
        "version": _MXC_SCHEMA_VERSION,
        "containment": "processcontainer",
        "process": {
            "commandLine": f'{shell_exe} /d /s /c "{command}"',
            "cwd": cwd_str,
            "inheritDefaultEnv": True,
        },
        "processContainer": {
            "capabilities": ["internetClient", "privateNetworkClientServer"],
        },
        "network": {
            "egress": {"default": "allow"},
        },
        "filesystem": {
            "readwritePaths": list(rw_paths),
            "readonlyPaths": list(ro_paths),
        },
    }


def wrap_mxc(
    executable: str,
    command: str,
    cwd: RootInput,
    writable_dirs: Sequence[RootInput],
    *,
    comspec: str | None = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Build ``(argv, extra_env)`` for ``wxc-exec.exe --config-env`` (no temp file)."""
    request = mxc_request(command, cwd, writable_dirs, comspec=comspec)
    encoded = base64.b64encode(
        json.dumps(request, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    return (executable, "--config-env"), {MXC_CONFIG_ENV_VAR: encoded}


# ---------------------------------------------------------------------------
# 3. Standalone wxc-exec.exe installer (HTTP Range partial ZIP + fallback)
# ---------------------------------------------------------------------------


def default_wxc_install_path() -> Path:
    """Default per-environment destination for ``wxc-exec.exe``."""
    return user_dir() / "bin" / _WXC_FILENAME


def detect_windows_arch() -> str:
    machine = (platform.machine() or os.environ.get("PROCESSOR_ARCHITECTURE") or "").lower()
    return "arm64" if ("arm64" in machine or "aarch64" in machine) else "x64"


def _resolve_mxc_asset_url(version: str) -> tuple[str, str, int]:
    url = _GITHUB_API_LATEST if version == "latest" else _GITHUB_API_TAG.format(tag=version)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))
    tag = str(release.get("tag_name") or version)
    for asset in release.get("assets") or ():
        name = str(asset.get("name") or "").lower()
        if "binaries" in name and name.endswith(".zip"):
            return tag, str(asset["browser_download_url"]), int(asset.get("size") or 0)
    raise RuntimeError(f"No binaries zip asset found in MXC release {tag}")


def _probe_range_support(url: str) -> tuple[str, int] | None:
    """Resolve redirects and return ``(final_url, total_size)`` if HTTP Range works."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status != 206:
            return None
        match = _CONTENT_RANGE_RE.match(resp.headers.get("Content-Range") or "")
        if not match:
            return None
        return resp.geturl() or url, int(match.group(1))


class _HttpRangeReader(io.RawIOBase):
    """Minimal seekable HTTP Range reader for ``zipfile.ZipFile`` partial extraction.

    Caches the tail window so ZIP central-directory parsing takes one request,
    then fetches only the target entry bytes instead of the entire archive.
    """

    def __init__(self, url: str, size: int) -> None:
        self._url = url
        self._size = size
        self._pos = 0
        self._tail_start = max(0, size - _TAIL_CACHE_BYTES)
        self._tail_buf: bytes | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}.get(whence)
        if base is None:
            raise ValueError(f"unsupported whence: {whence}")
        target = base + offset
        if target < 0:
            raise ValueError("negative seek position")
        self._pos = min(target, self._size)
        return self._pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(
            self._url,
            headers={"User-Agent": _USER_AGENT, "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status != 206:
                raise OSError(f"HTTP Range request returned status {status}")
            return resp.read()

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size or size == 0:
            return b""
        remaining = self._size - self._pos
        want = remaining if size < 0 else min(size, remaining)
        start = self._pos
        if start >= self._tail_start:
            if self._tail_buf is None:
                self._tail_buf = self._fetch_range(self._tail_start, self._size - 1)
            rel = start - self._tail_start
            data = self._tail_buf[rel : rel + want]
        else:
            data = self._fetch_range(start, start + want - 1)
        self._pos += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _copy_stream(
    src: Any,
    dst: Any,
    total_bytes: int,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    written = 0
    while chunk := src.read(_READ_CHUNK_BYTES):
        dst.write(chunk)
        written += len(chunk)
        if on_progress is not None:
            on_progress(written, total_bytes)


def _find_wxc_entry(zf: zipfile.ZipFile, arch: str, source_label: object) -> str:
    target_suffix = f"{arch.lower()}/{_WXC_FILENAME}"
    for name in zf.namelist():
        if name.replace("\\", "/").lower().endswith(target_suffix):
            return name
    raise RuntimeError(f"{target_suffix!r} not found in {source_label}")


# Authenticode verification runs in-process through wintrust.dll/crypt32.dll:
# no PowerShell or other helper binary is launched, so nothing can be spoofed
# via CWD/PATH/PSModulePath. A binary is accepted only when WinVerifyTrust
# reports a valid code-signing chain, the leaf certificate's CN is exactly
# ``Microsoft Corporation``, and the chain terminates at a pinned Microsoft root.
_MICROSOFT_SIGNER_CN = "Microsoft Corporation"
# SHA-256 of "Microsoft Root Certificate Authority 2011" (valid until 2036-03-22),
# the root of the MXC release chain (leaf -> Microsoft Code Signing PCA 2024 -> root).
_PINNED_ROOT_SHA256 = frozenset(
    {"847df6a78497943f27fc72eb93f9a637320a02b561d0a91b09e87a7807ed7c61"}
)

_WTD_UI_NONE = 2
_WTD_REVOKE_NONE = 0
_WTD_CHOICE_FILE = 1
_WTD_STATEACTION_VERIFY = 1
_WTD_STATEACTION_CLOSE = 2
_WTD_REVOCATION_CHECK_NONE = 0x10
_WTD_CACHE_ONLY_URL_RETRIEVAL = 0x1000
_CERT_NAME_ATTR_TYPE = 3
_SZ_OID_COMMON_NAME = b"2.5.4.3"
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800


def _authenticode_signer(path: Path) -> tuple[int, str, str]:
    """Run ``WinVerifyTrust`` on ``path`` and return ``(status, leaf_cn, root_sha256)``.

    ``status`` is the raw WinVerifyTrust result (``0`` means a valid, trusted
    code-signing chain). ``leaf_cn``/``root_sha256`` are read from the chain
    WinVerifyTrust itself built, so they describe exactly what was verified.
    Offline and deterministic: no revocation or URL retrieval.
    """
    if os.name != "nt":
        raise RuntimeError("Authenticode verification is only available on Windows")
    import ctypes
    import hashlib
    from ctypes import wintypes

    class _Guid(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _WintrustFileInfo(ctypes.Structure):
        _fields_ = [
            ("cbStruct", wintypes.DWORD),
            ("pcwszFilePath", wintypes.LPCWSTR),
            ("hFile", wintypes.HANDLE),
            ("pgKnownSubject", ctypes.POINTER(_Guid)),
        ]

    class _WintrustData(ctypes.Structure):
        _fields_ = [
            ("cbStruct", wintypes.DWORD),
            ("pPolicyCallbackData", ctypes.c_void_p),
            ("pSIPClientData", ctypes.c_void_p),
            ("dwUIChoice", wintypes.DWORD),
            ("fdwRevocationChecks", wintypes.DWORD),
            ("dwUnionChoice", wintypes.DWORD),
            ("pFile", ctypes.POINTER(_WintrustFileInfo)),
            ("dwStateAction", wintypes.DWORD),
            ("hWVTStateData", wintypes.HANDLE),
            ("pwszURLReference", wintypes.LPWSTR),
            ("dwProvFlags", wintypes.DWORD),
            ("dwUIContext", wintypes.DWORD),
        ]

    class _CertContext(ctypes.Structure):
        _fields_ = [
            ("dwCertEncodingType", wintypes.DWORD),
            ("pbCertEncoded", ctypes.POINTER(ctypes.c_ubyte)),
            ("cbCertEncoded", wintypes.DWORD),
            ("pCertInfo", ctypes.c_void_p),
            ("hCertStore", wintypes.HANDLE),
        ]

    class _ProviderCert(ctypes.Structure):  # CRYPT_PROVIDER_CERT (leading fields only)
        _fields_ = [("cbStruct", wintypes.DWORD), ("pCert", ctypes.POINTER(_CertContext))]

    class _ProviderSigner(ctypes.Structure):  # CRYPT_PROVIDER_SGNR (leading fields only)
        _fields_ = [
            ("cbStruct", wintypes.DWORD),
            ("sftVerifyAsOf", wintypes.FILETIME),
            ("csCertChain", wintypes.DWORD),
            ("pasCertChain", ctypes.c_void_p),
        ]

    wintrust = ctypes.WinDLL(  # type: ignore[attr-defined]
        "wintrust.dll", use_last_error=True, winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32
    )
    crypt32 = ctypes.WinDLL(  # type: ignore[attr-defined]
        "crypt32.dll", use_last_error=True, winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32
    )
    wintrust.WinVerifyTrust.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Guid), ctypes.c_void_p]
    wintrust.WinVerifyTrust.restype = wintypes.LONG
    wintrust.WTHelperProvDataFromStateData.argtypes = [wintypes.HANDLE]
    wintrust.WTHelperProvDataFromStateData.restype = ctypes.c_void_p
    wintrust.WTHelperGetProvSignerFromChain.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    wintrust.WTHelperGetProvSignerFromChain.restype = ctypes.POINTER(_ProviderSigner)
    wintrust.WTHelperGetProvCertFromChain.argtypes = [
        ctypes.POINTER(_ProviderSigner),
        wintypes.DWORD,
    ]
    wintrust.WTHelperGetProvCertFromChain.restype = ctypes.POINTER(_ProviderCert)
    crypt32.CertGetNameStringW.argtypes = [
        ctypes.POINTER(_CertContext),
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    crypt32.CertGetNameStringW.restype = wintypes.DWORD

    # WINTRUST_ACTION_GENERIC_VERIFY_V2 {00AAC56B-CD44-11D0-8CC2-00C04FC295EE}
    action = _Guid(
        0x00AAC56B,
        0xCD44,
        0x11D0,
        (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE),
    )
    file_info = _WintrustFileInfo(ctypes.sizeof(_WintrustFileInfo), str(path), None, None)
    data = _WintrustData()
    data.cbStruct = ctypes.sizeof(_WintrustData)
    data.dwUIChoice = _WTD_UI_NONE
    data.fdwRevocationChecks = _WTD_REVOKE_NONE
    data.dwUnionChoice = _WTD_CHOICE_FILE
    data.pFile = ctypes.pointer(file_info)
    data.dwStateAction = _WTD_STATEACTION_VERIFY
    data.dwProvFlags = _WTD_REVOCATION_CHECK_NONE | _WTD_CACHE_ONLY_URL_RETRIEVAL
    no_ui = wintypes.HANDLE(-1)  # INVALID_HANDLE_VALUE: no interactive user

    status = int(wintrust.WinVerifyTrust(no_ui, ctypes.byref(action), ctypes.byref(data)))
    try:
        if status != 0:
            return status, "", ""
        prov = wintrust.WTHelperProvDataFromStateData(data.hWVTStateData)
        signer = wintrust.WTHelperGetProvSignerFromChain(prov, 0, False, 0) if prov else None
        if not signer or signer.contents.csCertChain < 1:
            raise RuntimeError("wxc-exec.exe signature has no certificate chain")
        leaf = wintrust.WTHelperGetProvCertFromChain(signer, 0)
        root = wintrust.WTHelperGetProvCertFromChain(signer, signer.contents.csCertChain - 1)
        if not leaf or not leaf.contents.pCert or not root or not root.contents.pCert:
            raise RuntimeError("wxc-exec.exe signature certificate chain is incomplete")
        name_buf = ctypes.create_unicode_buffer(256)
        name_len = int(
            crypt32.CertGetNameStringW(
                leaf.contents.pCert,
                _CERT_NAME_ATTR_TYPE,
                0,
                ctypes.c_char_p(_SZ_OID_COMMON_NAME),
                name_buf,
                len(name_buf),
            )
        )
        if name_len <= 1:
            raise RuntimeError("wxc-exec.exe signing certificate has no CN")
        root_cert = root.contents.pCert.contents
        if not root_cert.pbCertEncoded or root_cert.cbCertEncoded == 0:
            raise RuntimeError("wxc-exec.exe root certificate is empty")
        root_der = ctypes.string_at(root_cert.pbCertEncoded, root_cert.cbCertEncoded)
        return status, name_buf.value, hashlib.sha256(root_der).hexdigest()
    finally:
        data.dwStateAction = _WTD_STATEACTION_CLOSE
        wintrust.WinVerifyTrust(no_ui, ctypes.byref(action), ctypes.byref(data))


def verify_wxc_signature(path: Path) -> None:
    """Verify ``path`` carries a valid Microsoft Authenticode signature, or raise.

    Fails closed on any error. See ``_authenticode_signer`` for how the
    signature is checked without launching external programs.
    """
    try:
        status, leaf_cn, root_sha256 = _authenticode_signer(path)
    except OSError as exc:
        raise RuntimeError(f"Failed to verify wxc-exec.exe signature: {exc}") from exc
    if status != 0:
        raise RuntimeError(
            f"wxc-exec.exe signature rejected (WinVerifyTrust=0x{status & 0xFFFFFFFF:08X})"
        )
    if leaf_cn != _MICROSOFT_SIGNER_CN or root_sha256.lower() not in _PINNED_ROOT_SHA256:
        raise RuntimeError(
            f"wxc-exec.exe signature rejected (signer={leaf_cn!r}, root={root_sha256!r})"
        )


def _extract_entry_atomic(
    zf: zipfile.ZipFile,
    entry_name: str,
    output_path: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    verify_signature: bool = False,
) -> Path:
    """Stream one ZIP member to a unique ``.exe`` temp file, verify, and swap atomically."""
    info = zf.getinfo(entry_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}-",
            suffix=".tmp.exe",
            delete=False,
        ) as dst:
            tmp_path = Path(dst.name)
            with zf.open(info, "r") as src:
                _copy_stream(src, dst, info.file_size, on_progress=on_progress)
        if verify_signature:
            verify_wxc_signature(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def extract_wxc_exec(
    zip_path: Path,
    arch: str,
    output_path: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    verify_signature: bool = False,
) -> Path:
    """Extract only ``<arch>/wxc-exec.exe`` from ``zip_path`` into ``output_path``."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        return _extract_entry_atomic(
            zf,
            _find_wxc_entry(zf, arch, zip_path),
            output_path,
            on_progress=on_progress,
            verify_signature=verify_signature,
        )


def install_wxc_exec(
    output_path: Path | None = None,
    *,
    version: str = DEFAULT_MXC_VERSION,
    arch: str | None = None,
    zip_path: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Install standalone ``wxc-exec.exe`` using HTTP Range partial ZIP fetch.

    On Windows, verifies the Microsoft Authenticode signature before replacing
    ``output_path``. Falls back to a full-archive download only when the
    server/proxy does not support HTTP ``Range`` requests (HTTP 206).
    """
    target_path = (output_path or default_wxc_install_path()).expanduser().resolve()
    target_arch = arch or detect_windows_arch()
    should_verify = sys.platform == "win32"
    if zip_path is not None:
        local_zip = zip_path.expanduser().resolve()
        if not local_zip.is_file():
            raise FileNotFoundError(f"Zip file not found: {local_zip}")
        return extract_wxc_exec(
            local_zip,
            target_arch,
            target_path,
            on_progress=on_progress,
            verify_signature=should_verify,
        )

    _tag, download_url, size = _resolve_mxc_asset_url(version)
    if probed := _probe_range_support(download_url):
        final_url, total_zip_size = probed
        reader = io.BufferedReader(
            _HttpRangeReader(final_url, total_zip_size),
            buffer_size=1024 * 1024,
        )
        with zipfile.ZipFile(reader, "r") as zf:
            return _extract_entry_atomic(
                zf,
                _find_wxc_entry(zf, target_arch, final_url),
                target_path,
                on_progress=on_progress,
                verify_signature=should_verify,
            )

    # Fallback when a proxy strips HTTP Range support.
    with tempfile.TemporaryDirectory(prefix="onharness-mxc-") as tmp_dir:
        temp_zip = Path(tmp_dir) / "mxc-release-binaries.zip"
        req = urllib.request.Request(download_url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp, temp_zip.open("wb") as dst:
            _copy_stream(resp, dst, size, on_progress=on_progress)
        return extract_wxc_exec(
            temp_zip,
            target_arch,
            target_path,
            verify_signature=should_verify,
        )


# ---------------------------------------------------------------------------
# 4. CLI entry point (python -m on_core._internal.guards._sandbox_windows)
# ---------------------------------------------------------------------------


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch standalone wxc-exec.exe from microsoft/mxc releases."
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_MXC_VERSION,
        help=f"MXC release tag or 'latest' (default: {DEFAULT_MXC_VERSION})",
    )
    parser.add_argument(
        "--arch",
        choices=("x64", "arm64"),
        default=detect_windows_arch(),
        help="Target Windows architecture (default: auto-detected)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_wxc_install_path(),
        help="Destination file path (default: <user_dir>/bin/wxc-exec.exe)",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=None,
        help="Reuse an already downloaded mxc-release-binaries.zip",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite even if destination already exists",
    )
    args = parser.parse_args(argv)
    output_path: Path = args.output.expanduser().resolve()

    if output_path.is_file() and not args.force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Already present: {output_path} ({size_mb:.2f} MB). Use --force to overwrite.")
        return 0

    last_pct = -10

    def _print_progress(done: int, total: int) -> None:
        nonlocal last_pct
        if total <= 0:
            return
        pct = int(done * 100 / total)
        if pct >= last_pct + 10 or done >= total:
            last_pct = pct
            print(
                f"  {pct:3d}% ({done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)",
                flush=True,
            )

    if args.zip is None:
        print(f"Installing MXC {args.version} ({args.arch})...")
    install_wxc_exec(
        output_path,
        version=args.version,
        arch=args.arch,
        zip_path=args.zip,
        on_progress=_print_progress,
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Installed: {output_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
