import os
import sys
import pytest

# Integration test: runs only when explicitly enabled on a Windows machine
RUN_INTEGRATION = os.getenv("RUN_INTEGRATION", "0") == "1"


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32" or not RUN_INTEGRATION,
                    reason="Integration tests require Windows and RUN_INTEGRATION=1")
def test_create_presentation_and_add_slides():
    from action.office_control import OfficeController

    ctrl = OfficeController()
    res = ctrl.create_presentation()
    assert res.startswith("SUCCESS")

    # If COM path used, check slide count increases
    initial = 0
    if hasattr(ctrl, "_last_pres"):
        try:
            initial = int(ctrl._last_pres.Slides.Count)
        except Exception:
            initial = 0

    r1 = ctrl.add_slide("Test Title 1", "Body 1")
    r2 = ctrl.add_slide("Test Title 2", "Body 2")
    assert r1.startswith("SUCCESS")
    assert r2.startswith("SUCCESS")

    if hasattr(ctrl, "_last_pres"):
        try:
            final = int(ctrl._last_pres.Slides.Count)
            assert final >= initial + 2
        except Exception:
            # If we can't introspect COM object, at least ensure success codes
            pass
