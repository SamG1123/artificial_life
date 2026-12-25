"""Excel and Word through their COM interface (Windows, Microsoft Office).

Much faster and more exact than clicking: the agent reads and writes cells
and document text directly. It attaches to the running Excel/Word when
there is one, otherwise starts it visibly, so the user sees what happens.
Nothing is saved unless the tool is called with save=true.
"""

from __future__ import annotations

import os

from decision.safety import SafetyVerdict

EXCEL, WORD = "Excel.Application", "Word.Application"


class OfficeError(RuntimeError):
    pass


def _com_app(prog_id: str):
    try:
        import pythoncom
        import win32com.client
    except ImportError as e:
        raise OfficeError("Office automation needs pywin32 on Windows") from e
    pythoncom.CoInitialize()           # each agent thread needs its own COM apartment
    try:
        app = win32com.client.GetActiveObject(prog_id)
    except Exception:
        try:
            app = win32com.client.Dispatch(prog_id)
        except Exception as e:
            raise OfficeError(f"{prog_id.split('.')[0]} is not installed or could not start: {e}") from e
    try:
        app.Visible = True
    except Exception:
        pass
    return app


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _to_rows(value) -> list[list]:
    if value is None:
        return []
    if not isinstance(value, (tuple, list)):
        return [[value]]
    return [list(r) if isinstance(r, (tuple, list)) else [r] for r in value]


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")


class OfficeTools:
    """Implementations of the excel_* and word_* tools."""

    def __init__(self, app_factory=_com_app):
        self._app = app_factory
        self._unsaved: dict[str, object] = {}     # path -> new workbook/document not saved yet

    def _remembered(self, full: str):
        obj = self._unsaved.get(os.path.normcase(full))
        if obj is None:
            return None
        try:
            obj.Name                                 # still open?
            return obj
        except Exception:
            self._unsaved.pop(os.path.normcase(full), None)
            return None

    # ── Excel ─────────────────────────────────────────────────────

    def _workbook(self, path: str = "", create: bool = False):
        excel = self._app(EXCEL)
        if path:
            full = os.path.abspath(os.path.expanduser(path))
            for wb in excel.Workbooks:
                if _same_file(wb.FullName, full):
                    return excel, wb, full
            if os.path.exists(full):
                return excel, excel.Workbooks.Open(full), full
            pending = self._remembered(full)
            if pending is not None:
                return excel, pending, full
            if create:
                wb = excel.Workbooks.Add()
                self._unsaved[os.path.normcase(full)] = wb
                return excel, wb, full
            raise OfficeError(f"no workbook at {full}")
        if excel.Workbooks.Count == 0:
            if create:
                return excel, excel.Workbooks.Add(), ""
            raise OfficeError("no workbook is open in Excel; pass `path`")
        return excel, excel.ActiveWorkbook, ""

    @staticmethod
    def _sheet(wb, sheet: str = ""):
        if not sheet:
            return wb.ActiveSheet
        for ws in wb.Worksheets:
            if ws.Name.lower() == sheet.lower():
                return ws
        names = ", ".join(ws.Name for ws in wb.Worksheets)
        raise OfficeError(f"no sheet '{sheet}' (sheets: {names})")

    def excel_read(self, range: str = "", sheet: str = "", path: str = "", max_rows: int = 200) -> str:
        _excel, wb, _ = self._workbook(path)
        ws = self._sheet(wb, sheet)
        rng = ws.Range(range) if range else ws.UsedRange
        rows = _to_rows(rng.Value)
        address = rng.Address.replace("$", "")
        lines = [f"Workbook: {wb.Name} | sheet: {ws.Name} | range: {address} "
                 f"({len(rows)} rows; tab-separated)"]
        first_row = rng.Row
        for n, row in enumerate(rows[: max(1, int(max_rows))]):
            lines.append(f"{first_row + n}\t" + "\t".join(_cell(v) for v in row))
        if len(rows) > max_rows:
            lines.append(f"... {len(rows) - max_rows} more rows (read a smaller range)")
        return "\n".join(lines)

    def excel_write(self, cell: str, values, sheet: str = "", path: str = "", save: bool = False) -> str:
        rows = values if isinstance(values, list) else [[values]]
        rows = [r if isinstance(r, list) else [r] for r in rows]
        if not rows or not rows[0]:
            return "ERROR: values is empty"
        width = max(len(r) for r in rows)
        rows = [list(r) + [""] * (width - len(r)) for r in rows]
        _excel, wb, full = self._workbook(path, create=True)
        ws = self._sheet(wb, sheet)
        start = ws.Range(cell)
        r0, c0 = start.Row, start.Column
        # Not start.Resize(rows, cols): through pywin32's late binding that reads as
        # Resize()(rows, cols), i.e. one cell, and every value lands in it.
        target = ws.Range(ws.Cells(r0, c0), ws.Cells(r0 + len(rows) - 1, c0 + width - 1))
        target.Value = tuple(tuple(r) for r in rows)   # strings starting with '=' become formulas
        result = (f"Wrote {len(rows)}x{width} values to {ws.Name}!{target.Address.replace('$', '')} "
                  f"in {wb.Name}")
        if save:
            result += self._save_workbook(wb, full)
        return result

    @staticmethod
    def _save_workbook(wb, full: str) -> str:
        if full and not _same_file(getattr(wb, "FullName", ""), full):
            os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
            wb.SaveAs(full)
            return f"; saved as {full}"
        wb.Save()
        return f"; saved {wb.FullName}"

    # ── Word ──────────────────────────────────────────────────────

    def _document(self, path: str = "", create: bool = False):
        word = self._app(WORD)
        if path:
            full = os.path.abspath(os.path.expanduser(path))
            for doc in word.Documents:
                if _same_file(doc.FullName, full):
                    return word, doc, full
            if os.path.exists(full):
                return word, word.Documents.Open(full), full
            pending = self._remembered(full)
            if pending is not None:
                return word, pending, full
            if create:
                doc = word.Documents.Add()
                self._unsaved[os.path.normcase(full)] = doc
                return word, doc, full
            raise OfficeError(f"no document at {full}")
        if word.Documents.Count == 0:
            if create:
                return word, word.Documents.Add(), ""
            raise OfficeError("no document is open in Word; pass `path`")
        return word, word.ActiveDocument, ""

    def word_read(self, path: str = "", max_chars: int = 8000) -> str:
        _word, doc, _ = self._document(path)
        text = (doc.Content.Text or "").replace("\r", "\n")
        head = f"Document: {doc.Name} ({len(text)} characters)\n"
        if len(text) > max_chars:
            return head + text[:max_chars] + f"\n... [{len(text) - max_chars} more characters]"
        return head + text

    def word_write(self, text: str, mode: str = "append", path: str = "", save: bool = False) -> str:
        _word, doc, full = self._document(path, create=True)
        content = doc.Content
        if mode == "replace":
            content.Text = text.replace("\n", "\r")     # Word paragraphs end in \r
        else:
            existing = content.Text or ""
            prefix = "" if not existing.strip() or existing.endswith("\r\r") else "\r"
            content.InsertAfter(prefix + text.replace("\n", "\r"))
        result = f"{'Replaced the text of' if mode == 'replace' else 'Appended to'} {doc.Name}"
        if save:
            if full and not _same_file(getattr(doc, "FullName", ""), full):
                os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
                doc.SaveAs2(full)
                result += f"; saved as {full}"
            else:
                doc.Save()
                result += f"; saved {doc.FullName}"
        return result

    # ── safety ────────────────────────────────────────────────────

    @staticmethod
    def check_save(path: str = "", save: bool = False, **_) -> tuple[SafetyVerdict, str]:
        if save and path and os.path.exists(os.path.abspath(os.path.expanduser(path))):
            return SafetyVerdict.CONFIRM, f"save changes to existing file {os.path.abspath(path)}"
        if save and not path:
            return SafetyVerdict.CONFIRM, "save the open document/workbook"
        return SafetyVerdict.ALLOW, ""

    @classmethod
    def check_word_write(cls, mode: str = "append", path: str = "", save: bool = False,
                         **kw) -> tuple[SafetyVerdict, str]:
        if mode == "replace":
            return SafetyVerdict.CONFIRM, f"replace all text in {path or 'the open Word document'}"
        return cls.check_save(path=path, save=save)
