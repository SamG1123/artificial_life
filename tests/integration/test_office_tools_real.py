"""Excel/Word tools against real Microsoft Office (RUN_INTEGRATION=1, Windows).

Each test starts its own hidden Office instance (DispatchEx), so documents the
user has open are never touched, and quits it afterwards.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "nt" or os.getenv("RUN_INTEGRATION") != "1",
    reason="needs Windows, Microsoft Office and RUN_INTEGRATION=1",
)


@pytest.fixture
def private_office():
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    apps = {}

    def factory(prog_id):
        if prog_id not in apps:
            app = win32com.client.DispatchEx(prog_id)
            app.Visible = False
            app.DisplayAlerts = 0 if prog_id.startswith("Word") else False
            apps[prog_id] = app
        return apps[prog_id]

    from automation.office_tools import OfficeTools
    yield OfficeTools(app_factory=factory)
    for prog_id, app in apps.items():
        try:
            if prog_id.startswith("Excel"):
                for wb in list(app.Workbooks):
                    wb.Close(SaveChanges=False)
            else:
                for doc in list(app.Documents):
                    doc.Close(SaveChanges=0)
            app.Quit()
        except Exception:
            pass


def test_excel_block_write_formula_and_read_back(private_office, tmp_path):
    path = str(tmp_path / "budget.xlsx")
    out = private_office.excel_write(
        "A1", [["Item", "Cost"], ["Tea", 3], ["Coffee", 5], ["Cake", 7], ["Total", "=SUM(B2:B4)"]],
        path=path, save=True)
    assert "A1:B5" in out and os.path.exists(path)
    table = private_office.excel_read(path=path)
    assert "range: A1:B5" in table
    assert "5\tTotal\t15" in table
    assert private_office.excel_read(range="B5", path=path).endswith("5\t15")


def test_excel_write_at_an_offset(private_office, tmp_path):
    path = str(tmp_path / "offset.xlsx")
    private_office.excel_write("C3", [[1, 2], [3, 4]], path=path)
    assert "4\t3\t4" in private_office.excel_read(range="C3:D4", path=path)


def test_word_write_read_and_save(private_office, tmp_path):
    path = str(tmp_path / "note.docx")
    private_office.word_write("PCMDB notes\nIt recalls from partial cues.\nNo LLM inside.",
                              mode="replace", path=path, save=True)
    private_office.word_write("Appended line.", path=path, save=True)
    text = private_office.word_read(path=path)
    assert os.path.exists(path)
    for line in ("PCMDB notes", "It recalls from partial cues.", "No LLM inside.", "Appended line."):
        assert line in text
    assert text.index("No LLM inside.") < text.index("Appended line.")
