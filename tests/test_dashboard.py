from streamlit.testing.v1 import AppTest

from src.common import ROOT


def test_pages():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not app.exception
    app.selectbox[2].select("Ranker").run()
    assert not app.exception
    for page in [
        "Driver comparison",
        "Model performance",
        "Explainability",
        "Race forecast",
    ]:
        app.segmented_control[0].set_value(page).run()
        assert not app.exception, app.exception
