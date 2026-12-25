"""New desktop and Office tools, tested with fake windows and fake COM objects.

Nothing here touches the real screen, keyboard, mouse or Office.
"""
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")

from automation.office_tools import OfficeError, OfficeTools  # noqa: E402
from automation.tools import ToolBox  # noqa: E402
from decision.safety import SafetyValidator, SafetyVerdict  # noqa: E402


# ── fakes ────────────────────────────────────────────────────────

class FakeRect:
    def __init__(self, x=100, y=200):
        self.x, self.y = x, y

    def mid_point(self):
        return SimpleNamespace(x=self.x, y=self.y)


class FakeControl:
    def __init__(self, ctype, name="", value=None, settable=True):
        self.element_info = SimpleNamespace(control_type=ctype)
        self._name = name
        self.value = value
        self.settable = settable
        self.focused = False
        self.iface_value = SimpleNamespace(CurrentValue=value) if value is not None else None

    def window_text(self):
        return self._name

    def set_edit_text(self, text):
        if not self.settable:
            raise RuntimeError("no ValuePattern")
        self.value = text
        self.iface_value = SimpleNamespace(CurrentValue=text)

    def set_focus(self):
        self.focused = True

    def is_visible(self):
        return True

    def rectangle(self):
        return FakeRect(300, 400)


class FakeWindow:
    def __init__(self, title, controls=()):
        self.title = title
        self.controls = list(controls)
        self.handle = 1
        self.events = []

    def window_text(self):
        return self.title

    def descendants(self):
        return self.controls

    def rectangle(self):
        return FakeRect(500, 500)

    def close(self):
        self.events.append("close")

    def minimize(self):
        self.events.append("minimize")

    def maximize(self):
        self.events.append("maximize")

    def restore(self):
        self.events.append("restore")


@pytest.fixture
def box(tmp_path, monkeypatch):
    tb = ToolBox(safety=SafetyValidator(store_dir=str(tmp_path)))
    tb.windows = {}
    monkeypatch.setattr(tb, "_find_window", lambda title: next(
        (w for t, w in tb.windows.items() if title.lower() in t.lower()), None))
    monkeypatch.setattr(tb, "_focus", lambda title: (True, title))
    monkeypatch.setattr(tb, "_window_titles", lambda: list(tb.windows))
    monkeypatch.setattr("automation.tools.time.sleep", lambda s: None)
    return tb


@pytest.fixture
def keys(monkeypatch):
    log = []
    pag = sys.modules["pyautogui"]
    monkeypatch.setattr(pag, "hotkey", lambda *k: log.append(("hotkey", k)))
    monkeypatch.setattr(pag, "write", lambda text, interval=0: log.append(("write", text)))
    monkeypatch.setattr(pag, "press", lambda k: log.append(("press", k)))
    monkeypatch.setattr(pag, "moveTo", lambda x, y: log.append(("move", x, y)))
    monkeypatch.setattr(pag, "dragTo", lambda x, y, duration=0, button="left": log.append(("drag", x, y, button)))
    return log


# ── registration and safety ──────────────────────────────────────

def test_new_tools_are_registered(box):
    for name in ("set_text", "scroll", "window_action", "wait_for", "drag",
                 "excel_read", "excel_write", "word_read", "word_write"):
        assert name in box.tools
        assert box.tools[name].schema()["function"]["name"] == name


def test_window_close_asks_first_other_actions_do_not(box):
    assert box.check("window_action", {"window": "Notepad", "action": "close"})[0] == SafetyVerdict.CONFIRM
    for action in ("minimize", "maximize", "restore"):
        assert box.check("window_action", {"window": "Notepad", "action": action})[0] == SafetyVerdict.ALLOW


def test_office_safety(box, tmp_path):
    existing = tmp_path / "budget.xlsx"
    existing.write_text("x")
    new = str(tmp_path / "new.xlsx")
    assert box.check("excel_write", {"cell": "A1", "values": [[1]]})[0] == SafetyVerdict.ALLOW
    assert box.check("excel_write", {"cell": "A1", "values": [[1]], "path": new, "save": True})[0] == SafetyVerdict.ALLOW
    assert box.check("excel_write", {"cell": "A1", "values": [[1]], "path": str(existing),
                                     "save": True})[0] == SafetyVerdict.CONFIRM
    assert box.check("word_write", {"text": "hi"})[0] == SafetyVerdict.ALLOW
    assert box.check("word_write", {"text": "hi", "mode": "replace"})[0] == SafetyVerdict.CONFIRM
    assert box.check("word_write", {"text": "hi", "mode": "replace",
                                    "path": str(tmp_path / "fresh.docx")})[0] == SafetyVerdict.ALLOW


# ── set_text ─────────────────────────────────────────────────────

def test_set_text_uses_value_pattern_and_verifies(box, keys):
    field = FakeControl("Edit", "First name", value="old")
    box.windows["Signup form"] = FakeWindow("Signup form", [FakeControl("Button", "OK"), field])
    out = box.run("set_text", {"window": "signup", "name": "first name", "text": "Priya"})
    assert field.value == "Priya"
    assert "via value" in out and "verified" in out
    assert keys == []                                  # no keystrokes needed


def test_set_text_falls_back_to_keyboard(box, keys):
    field = FakeControl("Edit", "Search", value="", settable=False)
    box.windows["App"] = FakeWindow("App", [field])
    out = box.run("set_text", {"window": "App", "name": "search", "text": "hello", "submit": True})
    assert field.focused
    assert keys[:2] == [("hotkey", ("ctrl", "a")), ("hotkey", ("ctrl", "v"))]
    assert ("press", "enter") in keys
    assert "via keyboard" in out


def test_typing_pastes_and_restores_the_clipboard(box, keys, monkeypatch):
    clip = sys.modules["pyperclip"]
    clip.copy("user's own clipboard")
    pasted = []
    monkeypatch.setattr(sys.modules["pyautogui"], "hotkey",
                        lambda *k: pasted.append(clip.paste()) if k == ("ctrl", "v") else None)
    box.windows["Notepad"] = FakeWindow("Notepad")
    out = box.run("type_text", {"window": "Notepad", "text": "eggs\nmilk\nbread"})
    assert pasted == ["eggs\nmilk\nbread"]
    assert clip.paste() == "user's own clipboard"
    assert "(pasted)" in out


def test_typing_falls_back_to_slow_keys_without_clipboard(box, keys, monkeypatch):
    def broken():
        raise RuntimeError("clipboard busy")
    monkeypatch.setattr(sys.modules["pyperclip"], "paste", broken)
    box.windows["Notepad"] = FakeWindow("Notepad")
    assert "(typed)" in box.run("type_text", {"window": "Notepad", "text": "milk"})
    assert ("write", "milk") in keys


def test_set_text_only_targets_text_fields(box, keys):
    box.windows["App"] = FakeWindow("App", [FakeControl("Button", "Name")])
    assert box.run("set_text", {"window": "App", "name": "name", "text": "x"}).startswith("ERROR")


def test_set_text_reports_mismatch(box, keys):
    field = FakeControl("Edit", "Amount", value="")
    field.set_edit_text = lambda text: setattr(field, "iface_value", SimpleNamespace(CurrentValue="12"))
    box.windows["App"] = FakeWindow("App", [field])
    assert "WARNING" in box.run("set_text", {"window": "App", "name": "amount", "text": "125"})


# ── scroll / window_action / wait_for / drag ─────────────────────

def test_scroll_sends_wheel_notches(box, keys, monkeypatch):
    calls = []
    monkeypatch.setattr("pywinauto.mouse.scroll", lambda coords, wheel_dist: calls.append((coords, wheel_dist)))
    box.windows["Explorer"] = FakeWindow("Explorer")
    box.run("scroll", {"window": "Explorer", "direction": "down", "amount": 3})
    box.run("scroll", {"window": "Explorer", "direction": "up"})
    box.run("scroll", {"window": "Explorer", "direction": "right", "amount": 2})
    assert calls == [((500, 500), -3), ((500, 500), 5), ((500, 500), -2)]


def test_window_actions(box):
    win = FakeWindow("Untitled - Notepad")
    box.windows[win.title] = win
    for action in ("minimize", "maximize", "restore"):
        box.run("window_action", {"window": "notepad", "action": action})
    out = box.run("window_action", {"window": "notepad", "action": "close"})
    assert win.events == ["minimize", "maximize", "restore", "close"]
    assert "still open" in out          # the fake never goes away, like an app asking to save
    assert box.run("window_action", {"window": "nothing", "action": "close"}).startswith("ERROR")


def test_wait_for_window_and_text(box, monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr("automation.tools.time.time", lambda: clock["t"])

    def tick(_):
        clock["t"] += 0.5
        if clock["t"] >= 2:
            box.windows["Save As"] = FakeWindow("Save As", [FakeControl("Button", "Save")])
    monkeypatch.setattr("automation.tools.time.sleep", tick)

    assert "appeared" in box.run("wait_for", {"window": "save as", "timeout": 5})
    assert "appeared" in box.run("wait_for", {"window": "save as", "text": "save", "timeout": 5})
    assert box.run("wait_for", {"window": "save as", "text": "cancel", "timeout": 1}).startswith("ERROR")
    del box.windows["Save As"]
    assert "is gone" in box.run("wait_for", {"window": "save as", "gone": True})


def test_drag(box, keys):
    box.windows["Paint"] = FakeWindow("Paint")
    out = box.run("drag", {"from_x": 10, "from_y": 20, "to_x": 300, "to_y": 400, "window": "Paint"})
    assert ("move", 10, 20) in keys and ("drag", 300, 400, "left") in keys
    assert "Dragged" in out


# ── Office (fake COM) ────────────────────────────────────────────

def _col(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch.upper()) - 64
    return n


class FakeRange:
    def __init__(self, sheet, address, row=1, value=None, col=1):
        self.sheet, self._address, self.Row, self.Column = sheet, address, row, col
        self._value = value

    @property
    def Address(self):
        return self._address

    @property
    def Value(self):
        return self._value

    @Value.setter
    def Value(self, v):
        self._value = v
        self.sheet.writes.append(self)


class FakeSheet:
    def __init__(self, name, data):
        self.Name, self.data, self.writes = name, data, []

    @property
    def UsedRange(self):
        return FakeRange(self, "$A$1:$B$3", 1, self.data)

    def Cells(self, row, col):
        return (row, col)

    def Range(self, a, b=None):
        if isinstance(a, tuple):                          # Range(Cells(...), Cells(...))
            (r1, c1), (r2, c2) = a, b
            return FakeRange(self, f"R{r1}C{c1}:R{r2}C{c2}", r1, self.data, c1)
        first = a.split(":")[0]
        letters = "".join(ch for ch in first if ch.isalpha())
        digits = "".join(ch for ch in first if ch.isdigit())
        return FakeRange(self, a, int(digits or 1), self.data, _col(letters or "A"))


class FakeWorkbook:
    def __init__(self, name, full):
        self.Name, self.FullName = name, full
        self.Worksheets = [FakeSheet("Sheet1", (("Name", "Total"), ("Ann", 12.0), ("Bo", None)))]
        self.ActiveSheet = self.Worksheets[0]
        self.saved_as = None
        self.saved = False

    def SaveAs(self, path):
        self.saved_as = path

    def Save(self):
        self.saved = True


class FakeExcel:
    def __init__(self):
        self.Workbooks = FakeBooks()

    @property
    def ActiveWorkbook(self):
        return self.Workbooks.items[-1]


class FakeBooks:
    def __init__(self):
        self.items = []

    def __iter__(self):
        return iter(self.items)

    @property
    def Count(self):
        return len(self.items)

    def Add(self):
        self.items.append(FakeWorkbook("Book1", "Book1"))
        return self.items[-1]

    def Open(self, path):
        self.items.append(FakeWorkbook(os.path.basename(path), path))
        return self.items[-1]


class FakeContent:
    def __init__(self):
        self.Text = ""

    def InsertAfter(self, text):
        self.Text += text


class FakeDoc:
    def __init__(self, name="Document1", full="Document1"):
        self.Name, self.FullName, self.Content = name, full, FakeContent()
        self.saved_as = None

    def SaveAs2(self, path):
        self.saved_as = path


class FakeWord:
    def __init__(self):
        self.Documents = FakeDocs()

    @property
    def ActiveDocument(self):
        return self.Documents.items[-1]


class FakeDocs(FakeBooks):
    def Add(self):
        self.items.append(FakeDoc())
        return self.items[-1]


@pytest.fixture
def office():
    apps = {"Excel.Application": FakeExcel(), "Word.Application": FakeWord()}
    tools = OfficeTools(app_factory=lambda prog: apps[prog])
    tools.apps = apps
    return tools


def test_excel_read_used_range(office):
    office.apps["Excel.Application"].Workbooks.Add()
    out = office.excel_read()
    assert "sheet: Sheet1" in out and "range: A1:B3" in out
    assert "1\tName\tTotal" in out and "2\tAnn\t12" in out and "3\tBo\t" in out


def test_excel_requires_an_open_workbook_to_read(office):
    with pytest.raises(OfficeError):
        office.excel_read()


def test_excel_write_creates_workbook_and_saves_as(office, tmp_path):
    target = str(tmp_path / "out" / "report.xlsx")
    out = office.excel_write("B2", [["Item", "Cost"], ["Tea", 3], ["Total", "=SUM(C3:C3)"]],
                             path=target, save=True)
    wb = office.apps["Excel.Application"].Workbooks.items[-1]
    written = wb.ActiveSheet.writes[-1]
    assert written.Value == (("Item", "Cost"), ("Tea", 3), ("Total", "=SUM(C3:C3)"))
    assert written.Address == "R2C2:R4C3"                  # B2:C4, the whole block
    assert wb.saved_as == os.path.abspath(target)
    assert "Wrote 3x2" in out and "saved as" in out


def test_excel_write_pads_ragged_rows(office):
    office.excel_write("A1", [["a", "b", "c"], ["d"]])
    wb = office.apps["Excel.Application"].Workbooks.items[-1]
    assert wb.ActiveSheet.writes[-1].Value == (("a", "b", "c"), ("d", "", ""))


def test_excel_unknown_sheet(office):
    office.apps["Excel.Application"].Workbooks.Add()
    with pytest.raises(OfficeError, match="Sheet1"):
        office.excel_read(sheet="Budget")


def test_word_append_replace_and_read(office, tmp_path):
    office.word_write("First line")
    office.word_write("Second line\nThird")
    doc = office.apps["Word.Application"].ActiveDocument
    assert doc.Content.Text == "First line\rSecond line\rThird"
    assert "Second line\nThird" in office.word_read()
    office.word_write("Fresh\nstart", mode="replace", path=str(tmp_path / "a.docx"), save=True)
    doc = office.apps["Word.Application"].ActiveDocument
    assert doc.Content.Text == "Fresh\rstart" and doc.saved_as == str(tmp_path / "a.docx")


def test_office_errors_reach_the_agent_as_text(box):
    box._office = OfficeTools(app_factory=lambda prog: (_ for _ in ()).throw(OfficeError("Excel is not installed")))
    assert box.run("excel_read", {}) == "ERROR: OfficeError: Excel is not installed"


def test_renamed_window_is_still_found(tmp_path, monkeypatch):
    tb = ToolBox(safety=SafetyValidator(store_dir=str(tmp_path)))
    win = FakeWindow("Untitled - Notepad")
    win.handle = 42
    monkeypatch.setattr(tb, "_all_windows", lambda: [win])
    monkeypatch.setattr(tb, "_foreground_handle", lambda: 42)
    assert tb._find_window("Untitled - Notepad") is win
    win.title = "*eggs - Notepad"                       # the app renamed it
    assert tb._find_window("Untitled - Notepad") is win
    assert tb._find_window("Calculator") is None


def test_click_sequence_presses_in_order_and_stops_on_a_miss(box):
    pressed = []

    class Btn(FakeControl):
        def invoke(self):
            pressed.append(self._name)

    names = ["One", "Two", "Multiply by", "Five", "Equals"]
    box.windows["Calculator"] = FakeWindow("Calculator", [Btn("Button", n) for n in names])
    out = box.run("click_control", {"window": "Calculator", "sequence": ["One", "Two", "Multiply by", "Five", "Equals"]})
    assert pressed == names and out.startswith("Clicked in order")
    pressed.clear()
    out = box.run("click_control", {"window": "Calculator", "sequence": ["One", "Seven", "Two"]})
    assert pressed == ["One"] and out.startswith("ERROR: clicked 1 of 3")


def test_store_apps_are_found_by_start_menu_name(box):
    box._start_apps_cache = [("Calculator", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"),
                             ("Visual Studio Code", "Microsoft.VisualStudioCode"),
                             ("Word", "Microsoft.Office.WINWORD.EXE.15"),
                             ("WordPad", "wordpad")]
    assert box._find_start_app("calculator") == "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"
    assert box._find_start_app("word") == "Microsoft.Office.WINWORD.EXE.15"    # exact beats prefix
    assert box._find_start_app("code") == "Microsoft.VisualStudioCode"
    assert box._find_start_app("spotify") is None


def test_control_numbers_are_stable_across_filters(box):
    pressed = []

    class Btn(FakeControl):
        def invoke(self):
            pressed.append(self._name)

    box.windows["Calculator"] = FakeWindow("Calculator", [
        Btn("Button", "Close Calculator"), Btn("Text", "Display is 69,104"), Btn("Button", "One")])
    full = box.run("window_controls", {"window": "Calculator"})
    assert "[0] Button: 'Close Calculator'" in full
    filtered = box.run("window_controls", {"window": "Calculator", "filter": "display"})
    assert "[1] Text: 'Display is 69,104'" in filtered and "Close" not in filtered
    box.run("click_control", {"window": "Calculator", "control_id": 0})
    assert pressed == ["Close Calculator"]


def test_filter_matches_control_type(box):
    box.windows["Explorer"] = FakeWindow("Explorer", [
        FakeControl("ListItem", "kernel32.dll"), FakeControl("Button", "Back")])
    out = box.run("window_controls", {"window": "Explorer", "filter": "ListItem"})
    assert "kernel32.dll" in out and "Back" not in out


def test_secrets_are_hidden_from_tool_results(box):
    fake_aws = "AKIA" + "ABCDEFGHIJKLMNOP"
    fake_groq = "gsk_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    box.tools["list_windows"].run = lambda: f"* acces - {fake_aws} - Notepad\n  key {fake_groq} - Editor"
    out = box.run("list_windows", {})
    assert fake_aws not in out and fake_groq not in out
    assert out.count("[secret hidden]") == 2 and "Notepad" in out


def test_exit_menu_items_ask_first(box):
    box.windows["Notepad"] = FakeWindow("Notepad", [FakeControl("MenuItem", "Exit"), FakeControl("MenuItem", "Save")])
    box.run("window_controls", {"window": "Notepad"})
    assert box.check("click_control", {"window": "Notepad", "name": "Exit"})[0] == SafetyVerdict.CONFIRM
    assert box.check("click_control", {"window": "Notepad", "control_id": 0})[0] == SafetyVerdict.CONFIRM
    assert box.check("click_control", {"window": "Notepad", "sequence": ["File", "E&xit"]})[0] == SafetyVerdict.CONFIRM
    assert box.check("click_control", {"window": "Notepad", "control_id": 1})[0] == SafetyVerdict.ALLOW
    assert box.check("click_control", {"window": "Calc", "sequence": ["One", "Equals"]})[0] == SafetyVerdict.ALLOW
