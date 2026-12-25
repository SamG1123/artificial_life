"""Pure safety checks used by the ToolBox. Nothing here runs or opens anything.

  is_read_only(command)    may this shell command run without asking?
  reads_secrets(command)   does it touch files or variables that hold secrets?
  sensitive_path(path)     is this a file that usually holds secrets?
  launch_risk(target)      would opening this run code? ('' = no)
  is_terminal(title, cls)  would text typed here be run as a command?
  redact(text)             hide secrets before text goes to the remote model

They are deliberately strict: anything not recognised as harmless asks the user.
"""

from __future__ import annotations

import fnmatch
import ipaddress
import os
import re
from urllib.parse import unquote, urlsplit

# ── shell ────────────────────────────────────────────────────────

# Commands whose first word is in this set only read state, so they run
# without asking. Anything else needs confirmation; destructive patterns are
# blocked outright by SafetyValidator.
READ_ONLY_COMMANDS = {
    "dir", "ls", "get-childitem", "gci", "type", "cat", "get-content", "gc",
    "echo", "write-output", "get-date", "date", "whoami", "hostname",
    "ipconfig", "get-process", "tasklist", "systeminfo", "where", "where.exe",
    "get-command", "test-path", "get-item", "get-itemproperty", "select-string",
    "findstr", "ping", "get-location", "pwd", "resolve-path", "measure-object",
    "get-ciminstance", "get-wmiobject", "get-service", "get-volume", "get-psdrive",
    "get-netipaddress", "get-computerinfo", "get-clipboard", "nslookup", "git",
}
# Commands that may follow a pipe without changing anything.
PIPE_FILTERS = {
    "select-object", "select", "sort-object", "sort", "where-object", "where", "?",
    "format-table", "ft", "format-list", "fl", "format-wide", "measure-object", "measure",
    "out-string", "convertto-json", "convertto-csv", "group-object", "group", "findstr",
    "select-string",
}
# A Verb-Noun cmdlet anywhere in the command must use one of these verbs.
_READ_ONLY_VERBS = {"get", "select", "sort", "where", "format", "measure", "test", "resolve",
                    "convertto", "convertfrom", "compare", "group", "find", "search", "show"}
_READ_ONLY_CMDLETS = {"write-output", "out-string"}

_FORBIDDEN = re.compile(
    r"[;&<>`\r\n\x0b\x0c\x85\u2028\u2029]"     # chaining, new lines, redirects, escapes
    r"|[\u2018-\u201f]"                          # curly quotes: PowerShell treats them as quotes
    r"|::"                                       # .NET static calls
    r"|[\w\"'\])}]\("                            # method calls: x.Delete(
    r"|\$[\w:.{}]+\s*[-+*/%]?=(?!=)"             # assignments
)
# What may follow an opening ( or {: a value, not a command name.
_VALUE_START = re.compile(r"[$\d\"'(){}\[@,*-]|$")

# git is read-only only in these forms.
_GIT_READ_ONLY = re.compile(
    r"^git\s+(?:(?:status|log|diff|show|rev-parse|ls-files)\b(?!.*\s--(?:out|ext|textconv))"
    r"|branch(?:\s+(?:-a|-r|-v|-vv|--all|--list|--remotes|--show-current))*\s*$"
    r"|remote(?:\s+(?:-v|--verbose)|\s+(?:show|get-url)\s+[\w.-]+)?\s*$)",
    re.IGNORECASE)
_IPCONFIG_READ_ONLY = re.compile(r"^ipconfig(?:\s+/all)?\s*$", re.IGNORECASE)


def is_read_only(command: str) -> bool:
    """True only if every part of a (piped) command just reads state."""
    cmd = command.strip()
    if '"' not in cmd:      # inside double quotes an apostrophe is not a quote
        cmd = re.sub(r"'[^'\r\n]*'", "''", cmd)      # ignore single-quoted literals
    if not cmd or _FORBIDDEN.search(cmd):
        return False
    allowed_heads = READ_ONLY_COMMANDS | PIPE_FILTERS
    for i, segment in enumerate(cmd.split("|")):
        segment = segment.strip()
        words = segment.lstrip("(").split()
        if not words:
            return False
        head = words[0].lower()
        if head not in (READ_ONLY_COMMANDS if i == 0 else allowed_heads):
            return False
        if head == "git" and not _GIT_READ_ONLY.match(segment):
            return False
        if head == "ipconfig" and not _IPCONFIG_READ_ONLY.match(segment):
            return False
    for verb, noun in re.findall(r"(?<![\w$-])([A-Za-z]+)-([A-Za-z]{2,})", cmd):
        if verb.lower() not in _READ_ONLY_VERBS and f"{verb}-{noun}".lower() not in _READ_ONLY_CMDLETS:
            return False
    # Everything inside ( ), $( ), @( ) and { } is code too: `echo (rm x)` runs rm.
    for m in re.finditer(r"[({]\s*", cmd):
        rest = cmd[m.end():]
        word = re.match(r"[A-Za-z][\w.-]*", rest)
        if word:
            if word[0].lower() not in allowed_heads - {"git", "ipconfig"}:
                return False
        elif not _VALUE_START.match(rest):
            return False
    return True


# ── secrets ──────────────────────────────────────────────────────

_SECRET_FILE = re.compile(
    r"^(?:\.env(?:\..+)?|id_(?:rsa|dsa|ecdsa|ed25519)|.+\.(?:pem|key|pfx|p12|kdbx|ppk|jks)"
    r"|\.?credentials(?:\..+)?|\.git-credentials|[._]netrc|\.npmrc|\.pypirc|\.pgpass"
    r"|secrets?\.(?:json|ya?ml|toml|env|txt)|service[_-]account.*\.json|.*auth_token.*"
    r"|login data|cookies|local state|logins\.json|key[34]\.db)$", re.IGNORECASE)
_SECRET_DIRS = {".ssh", ".aws", ".gnupg", ".azure", ".kube"}
_SECRET_SAMPLES = (".env", ".env.local", "id_rsa", "id_ed25519", "credentials", ".git-credentials",
                   ".netrc", ".npmrc", ".pypirc", "secrets.json", "server.key", "server.pem")
_CONTENT_READERS = re.compile(r"\b(get-content|gc|cat|type|select-string|findstr)\b", re.IGNORECASE)
_SAFE_ENV = {"username", "userprofile", "computername", "temp", "tmp", "path", "appdata", "os",
             "localappdata", "programfiles", "programdata", "systemroot", "windir", "homepath",
             "homedrive", "number_of_processors", "processor_architecture", "systemdrive"}


def sensitive_path(path: str) -> bool:
    """True for files that usually hold keys, passwords or browser sessions."""
    raw = os.path.expanduser((path or "").strip().strip("\"'"))
    if not raw:
        return False
    candidates = {raw}
    try:
        candidates.add(os.path.realpath(raw))        # follow links and 8.3 short names
    except (OSError, ValueError):
        pass
    for cand in candidates:
        parts = [p.rstrip(" .").lower() for p in re.split(r"[\\/]", cand) if p]
        if _SECRET_DIRS & set(parts):
            return not parts[-1].endswith(".pub")
        # 'HEAD:.env' (git) and '.env::$DATA' (NTFS stream) name the same file
        for name in (parts[-1].split(":") if parts else []):
            name = name.rstrip(" .")
            if _SECRET_FILE.match(name) and not name.endswith((".example", ".sample", ".template", ".pub")):
                return True
    return False


def reads_secrets(command: str) -> bool:
    """True if a shell command names a secret file or variable, or might match one."""
    for name in re.findall(r"env:([\w*?]*)", command, re.IGNORECASE):
        if name.lower() not in _SAFE_ENV:
            return True
    reader = _CONTENT_READERS.search(command)
    if reader and "(" in re.sub(r"'[^']*'", "''", command):
        return True                                   # the file name is computed: can't tell
    for token in re.split(r"[\s,\"'(){}|=]+", command):
        if not token or token == "?":
            continue
        if sensitive_path(token):
            return True
        if reader and re.search(r"[*?\[]", token):
            pattern = re.split(r"[\\/]", token)[-1].lower()
            if any(fnmatch.fnmatchcase(s, pattern) for s in _SECRET_SAMPLES):
                return True
    return False


# Secrets that can show up in window titles, files or pages. Tool results go
# to a remote LLM, so these are masked first.
_SECRETS = re.compile(
    r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"                       # AWS access key IDs
    r"|\b(gsk|sk|sk-proj|sk-ant)[-_][A-Za-z0-9_\-]{20,}"  # Groq / OpenAI / Anthropic keys
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}\b"                    # GitHub tokens
    r"|\bgithub_pat_[A-Za-z0-9_]{30,}"
    r"|\bxox[abposr]-[A-Za-z0-9\-]{10,}"                   # Slack tokens
    r"|\bAIza[0-9A-Za-z_\-]{35}\b"                        # Google API keys
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)
# NAME_OF_KEY=value lines (.env files, shell profiles, configs).
_SECRET_ASSIGNMENT = re.compile(
    r"\b([A-Z0-9_]*(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*\s*[=:]\s*[\"']?)"
    r"[^\s\"'()]{8,}(?=[\"'\s]|$)")
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD", re.IGNORECASE)


def _env_secrets() -> list[str]:
    """Values of this process's own secret variables (GROQ_API_KEY and the like)."""
    return [v for k, v in os.environ.items()
            if _SECRET_NAME.search(k) and len(v) >= 12 and not re.search(r"[\\/ ]", v)]


def redact(text: str) -> str:
    text = _SECRETS.sub("[secret hidden]", text)
    for value in _env_secrets():
        text = text.replace(value, "[secret hidden]")
    return _SECRET_ASSIGNMENT.sub(r"\1[secret hidden]", text)


# ── opening things ───────────────────────────────────────────────

_RUNS_CODE = {
    ".exe", ".com", ".scr", ".pif", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse",
    ".wsf", ".wsh", ".hta", ".msi", ".msp", ".msc", ".cpl", ".reg", ".lnk", ".url", ".inf", ".jar",
    ".py", ".pyw", ".pyz", ".sh", ".gadget", ".application", ".appref-ms", ".appx", ".msix",
    ".docm", ".xlsm", ".pptm", ".dotm", ".xltm", ".xll", ".chm", ".scf", ".settingcontent-ms",
}
_SAFE_SCHEMES = {"http", "https", "mailto", "tel", "about", "ms-settings", "ms-windows-store", "ms-clock",
                 "ms-photos", "microsoft.windows.camera", "calculator", "spotify", "steam"}


def _scheme(target: str) -> str:
    m = re.match(r"^([A-Za-z][\w+.-]+):(?!\d)", target)      # 'C:' is a drive, 'host:80' a port
    return m[1].lower() if m else ""


def launch_risk(target: str) -> str:
    """Why opening *target* could run code, or '' if it is an app name, web page or document."""
    t = (target or "").strip().strip('"').strip()
    scheme = _scheme(t)
    if scheme == "file":
        t = re.sub(r"^/+(?=[A-Za-z]:)", "", unquote(t[5:]))
    elif scheme:
        return "" if scheme in _SAFE_SCHEMES else f"open the '{scheme}:' link {t[:100]}"
    path = os.path.expandvars(os.path.expanduser(t))
    if os.path.isdir(path):
        return ""
    is_path = bool(re.search(r"[\\/]", path)) or os.path.exists(path)
    name = re.split(r"[\\/]", path)[-1].split(":")[0].rstrip(" .")
    ext = os.path.splitext(name)[1].lower()
    # A bare 'notepad.exe' is an app name; a path to an .exe is a specific program.
    if ext in _RUNS_CODE and (is_path or ext not in (".exe", ".com")):
        return f"run the program or script {path}"
    # Windows tries .exe/.bat/... itself when the extension is missing.
    if (is_path and not ext) or any(os.path.exists(path + e) for e in (".bat", ".cmd", ".exe", ".com", ".lnk")):
        return f"open {path}, which may be a program or script"
    return ""


_AUTORUN = re.compile(r"[\\/](start menu|startup)[\\/]|profile\.ps1$|[\\/]\.git[\\/]hooks[\\/]"
                      r"|[\\/]\.ssh[\\/]", re.IGNORECASE)


def autorun_path(path: str) -> bool:
    """True for places whose files run by themselves later (Startup, shell profile, git hooks)."""
    return bool(_AUTORUN.search(path))


_TERMINAL_CLASSES = {"consolewindowclass", "cascadia_hosting_window_class", "pseudoconsolewindow",
                     "mintty", "virtualconsoleclass", "putty"}
_TERMINAL_TITLE = re.compile(
    r"powershell|command prompt|\bcmd(\.exe)?\b|\bterminal\b|git bash|\bmingw\d*\b|\bmsys\b|\bwsl\b"
    r"|^\s*(run|ubuntu|debian)\s*$|^\s*administrator:", re.IGNORECASE)


def is_terminal(title: str, class_name: str = "") -> bool:
    """True for consoles, terminals and the Run dialog."""
    return (class_name or "").lower() in _TERMINAL_CLASSES or bool(_TERMINAL_TITLE.search(title or ""))


# ── web addresses ────────────────────────────────────────────────

MAX_QUIET_URL = 500          # path + query longer than this could be carrying data out


def carries_secret(text: str) -> bool:
    decoded = unquote(unquote(text or ""))
    return redact(decoded) != decoded


def is_private_host(url: str) -> bool:
    try:
        host = urlsplit(url if "://" in url else "https://" + url).hostname or ""
    except ValueError:
        return True
    if host == "localhost" or host.endswith((".local", ".localhost", ".internal")) or \
            ("." not in host and ":" not in host):
        return True
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


def long_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return True
    return len(parts.path) + len(parts.query) + len(parts.fragment) > MAX_QUIET_URL
