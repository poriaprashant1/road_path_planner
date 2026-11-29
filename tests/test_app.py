from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def test_every_sample_scene_and_option_runs():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    frame = at.sidebar.selectbox[0]
    for name in frame.options:
        at.sidebar.selectbox[0].set_value(name).run()
        assert not at.exception, name
    at.sidebar.radio[1].set_value("8-connected").run()
    assert not at.exception
    at.sidebar.slider[1].set_value(4).run()
    assert not at.exception


def test_upload_mode_waits_for_a_file():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Upload annotation").run()
    assert not at.exception and at.info
