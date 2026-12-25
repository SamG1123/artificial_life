"""Safety checks: only the verdicts are tested, nothing is run or opened."""
import os

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")

from automation import guards  # noqa: E402
from automation.tools import ToolBox  # noqa: E402
from decision.safety import SafetyValidator  # noqa: E402


@pytest.fixture
def box(tmp_path, monkeypatch):
    tb = ToolBox(safety=SafetyValidator(store_dir=str(tmp_path / "store")))
    monkeypatch.setattr(tb, "_find_window", lambda title: None)
    monkeypatch.setattr(tb, "_active_window", lambda: "Untitled - Notepad")
    monkeypatch.chdir(tmp_path)
    return tb


def verdict(box, tool, **args):
    return box.check(tool, args)[0].value


@pytest.mark.parametrize("command", [
    "echo hi\nrm notes.txt",
    "echo hi\r\nrm notes.txt",
    "echo $(rm notes.txt)",
    "echo (rm notes.txt)",
    "echo @(rm notes.txt)",
    'echo "$(rm notes.txt)"',
    "echo \"a' $(rm notes.txt) 'b\"",            # apostrophes inside double quotes
    "echo \u2018a' $(rm notes.txt) 'b\u2019",    # curly quotes are quotes in PowerShell
    "echo (. ./evil.ps1)",
    "echo ($x = rm notes.txt)",
    "Get-ChildItem | Where-Object { $_.'Delete'() }",
    "Get-ChildItem | Sort-Object {rm $_}",
    "git branch new-branch",
    "git remote add x https://example.com",
    "git diff --output=notes.txt",
    "git diff --ext-diff",
    "ipconfig /release",
])
def test_shell_tricks_are_not_read_only(box, command):
    assert verdict(box, "run_shell", command=command) == "confirm"


@pytest.mark.parametrize("command", [
    "Get-ChildItem C:/Users", "git log --format=%H", "git branch -a", "git remote -v", "ipconfig /all",
    "Get-ChildItem | Where-Object { $_.Length -gt 5 } | Select-Object Name",
    "Get-ChildItem | Sort-Object Length -Descending | Select-Object -First 5",
    "echo 'it is (fine); really'", "Get-Content notes.txt", "Get-Content *.log", "echo $env:USERNAME",
])
def test_plain_lookups_still_run_without_asking(box, command):
    assert verdict(box, "run_shell", command=command) == "allow"


@pytest.mark.parametrize("command", [
    "echo $(ri C:/x -Recurse -Force)", "rm C:/x -Recurse", "del C:/x -r", "echo hi\nRemove-Item C:/x -Recurse",
])
def test_recursive_deletes_are_blocked_under_any_alias(box, command):
    assert verdict(box, "run_shell", command=command) == "block"


@pytest.mark.parametrize("command", [
    "Get-Content .env", "type C:/app/.env", "Get-Content .e*", "Get-Content *", "git show HEAD:.env",
    "Get-Content ('.e'+'nv')", "echo $env:GROQ_API_KEY", "Get-ChildItem env:", "cat ~/.ssh/id_rsa",
])
def test_reading_secrets_in_the_shell_asks(box, command):
    assert verdict(box, "run_shell", command=command) == "confirm"


def test_reading_secret_files_asks(box):
    for path in (".env", "C:/app/.env.local", ".env.", ".env::$DATA", "~/.ssh/id_ed25519", "x/server.pem"):
        assert verdict(box, "read_file", path=path) == "confirm", path
    for path in ("notes.txt", ".env.example", "environment.md", "~/.ssh/id_ed25519.pub"):
        assert verdict(box, "read_file", path=path) == "allow", path


def test_secret_values_are_masked(monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "plain-looking-value-1")
    out = guards.redact("DB_PASSWORD=hunter2hunter2\nvalue: plain-looking-value-1\nmax_tokens = 1024")
    assert "hunter2" not in out and "plain-looking" not in out and "max_tokens = 1024" in out
    assert guards.redact('API_KEY = os.getenv("API_KEY")') == 'API_KEY = os.getenv("API_KEY")'


def test_opening_scripts_asks(box, tmp_path):
    script = tmp_path / "new.bat"
    assert verdict(box, "write_file", path=str(script), content="x") == "allow"    # writing alone runs nothing
    script.write_text("x")
    (tmp_path / "report.txt").write_text("x")
    for target in (str(script), "new.bat", "new", str(tmp_path / "new"), script.as_uri()):
        assert verdict(box, "open_app", name=target) == "confirm", target
        if target != "new":                     # open_url turns a bare word into https://new
            assert verdict(box, "open_url", url=target) == "confirm", target
    assert verdict(box, "open_url", url="ms-msdt:/id") == "confirm"
    for name in ("notepad", "notepad.exe", "Visual Studio Code", "ms-settings:"):
        assert verdict(box, "open_app", name=name) == "allow", name
    for url in ("example.com", "https://example.com/a.js", "localhost:8000",
                str(tmp_path / "report.txt"), str(tmp_path)):
        assert verdict(box, "open_url", url=url) == "allow", url


def test_autorun_places_ask(box, tmp_path):
    path = tmp_path / "Start Menu" / "Programs" / "Startup" / "x.txt"
    assert verdict(box, "write_file", path=str(path), content="x") == "confirm"


def test_typing_into_a_terminal_asks(box, monkeypatch):
    assert verdict(box, "type_text", text="Get-Date", window="Windows PowerShell") == "confirm"
    assert verdict(box, "type_text", text="rm C:/x -Recurse", window="Windows PowerShell") == "block"
    assert verdict(box, "set_text", text="cmd", window="Run") == "confirm"
    assert verdict(box, "press_keys", keys=["enter"], window="Command Prompt") == "confirm"
    assert verdict(box, "type_text", text="eggs", window="Notepad") == "allow"
    assert verdict(box, "press_keys", keys=["enter"], window="any") == "allow"
    monkeypatch.setattr(box, "_active_window", lambda: "Windows PowerShell")
    assert verdict(box, "press_keys", keys=["enter"], window="any") == "confirm"

    class Console:      # a console whose title says nothing
        def window_text(self):
            return "build"

        def class_name(self):
            return "ConsoleWindowClass"
    monkeypatch.setattr(box, "_find_window", lambda title: Console())
    assert verdict(box, "type_text", text="dir", window="build") == "confirm"


def test_hotkey_spellings(box):
    for keys in (["alt+f4"], "alt+f4", ["AltLeft", "F4"], ["alt", "f4"], ["winleft", "l"]):
        assert verdict(box, "press_keys", keys=keys, window="any") == "block", keys
    assert verdict(box, "press_keys", keys=["win", "r"], window="any") == "confirm"
    assert verdict(box, "press_keys", keys=["ctrl", "+"], window="Notepad") == "allow"
    assert box._split_keys(["ctrl", "+"]) == ["ctrl", "+"]


def test_secrets_cannot_leave_in_an_address(box, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "plain-looking-value-1")
    for tool, arg in (("fetch_url", "url"), ("browser_open", "url"), ("open_url", "url"),
                      ("web_search", "query"), ("browser_type", "text")):
        assert verdict(box, tool, **{arg: "https://example.com/?q=plain%2Dlooking%2Dvalue%2D1"}) == "block", tool
        assert verdict(box, tool, **{arg: "https://example.com/page"}) == "allow", tool
    assert verdict(box, "fetch_url", url="http://192.168.1.1/") == "confirm"
    assert verdict(box, "fetch_url", url="https://example.com/?d=" + "a" * 600) == "confirm"
    assert verdict(box, "browser_open", url="file:///C:/app/.env") == "confirm"
    # after an approved read of a secret file, anything outgoing asks until the next task
    (tmp_path / ".env").write_text("A=b")
    box.run("read_file", {"path": str(tmp_path / ".env")})
    assert verdict(box, "fetch_url", url="https://example.com/page") == "confirm"
    box.start_task()
    assert verdict(box, "fetch_url", url="https://example.com/page") == "allow"


def test_a_check_that_fails_blocks(box):
    box.tools["read_file"].check = lambda **kw: 1 / 0
    assert verdict(box, "read_file", path="x") == "block"
