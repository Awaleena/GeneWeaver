"""Smoke tests for the GeneWeaver dashboard static serving and disclaimer (Phase 11)."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_dashboard_html_and_assets_served(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'dash.db').as_posix()}"
    app = create_app(database_url=db_url, data_dir=tmp_path / "data", num_workers=1)
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "GENEWEAVER" in index_resp.text
        assert "not validated" in index_resp.text.lower()
        assert "/static/app.js" in index_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "--bg:" in css_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "/backends" in js_resp.text
