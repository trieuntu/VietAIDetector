"""Check launch settings without opening a public tunnel."""
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("override", [None, "share.example.org:7001"])
def test_public_link_uses_explicit_server_and_https(monkeypatch, override):
    if override:
        monkeypatch.setenv("GRADIO_SHARE_SERVER_ADDRESS", override)
    else:
        monkeypatch.delenv("GRADIO_SHARE_SERVER_ADDRESS", raising=False)

    with patch("frontend.gradio_app.create_app") as create_app:
        runpy.run_path(str(Path(__file__).parents[1] / "app.py"), run_name="__main__")

    settings = create_app.return_value.launch.call_args.kwargs
    assert settings["share"] is True
    assert settings["share_server_address"] == (override or "gradio-live.com:7000")
    assert settings["share_server_protocol"] == "https"
