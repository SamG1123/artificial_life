import sys
import os
import types
import pytest

# Ensure repo root on path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_create_presentation_com(monkeypatch):
    # Fake win32com.client.Dispatch -> returns a fake app with Presentations.Add
    fake_client = types.SimpleNamespace()

    class FakePres:
        def __init__(self):
            self.Slides = types.SimpleNamespace(Count=0)

    class FakePresentations:
        def __init__(self, owner):
            self.owner = owner

        def Add(self):
            pres = FakePres()
            # keep a reference on owner for inspection
            if not hasattr(self.owner, 'presentations'):
                self.owner.presentations = []
            self.owner.presentations.append(pres)
            return pres

    class FakeApp:
        def __init__(self):
            self.Visible = False
            self.Presentations = FakePresentations(self)

    def fake_dispatch(name):
        return FakeApp()

    fake_mod = types.SimpleNamespace(Dispatch=fake_dispatch)

    import action.office_control as office_mod
    # Inject fake client into the already-imported module
    monkeypatch.setattr(office_mod, 'win32com_client', fake_mod)
    from action.office_control import OfficeController
    ctrl = OfficeController()
    res = ctrl.create_presentation()
    assert res.startswith('SUCCESS')


def test_add_slide_ui(monkeypatch):
    # Force no COM and provide fake pyautogui
    # Ensure COM path is unavailable, and provide a fake pyautogui module.
    if 'win32com.client' in sys.modules:
        monkeypatch.delitem(sys.modules, 'win32com.client', raising=False)
    fake_pag = types.ModuleType('pyautogui')
    fake_pag.hotkey = lambda *a, **k: None
    fake_pag.write = lambda *a, **k: None
    fake_pag.press = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, 'pyautogui', fake_pag)

    import importlib
    import action.office_control as office_mod
    importlib.reload(office_mod)
    from action.office_control import OfficeController
    ctrl = OfficeController()
    res = ctrl.add_slide("Title", "Body")
    assert res.startswith('SUCCESS')
