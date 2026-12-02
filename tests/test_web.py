import json
import threading
import urllib.request
from pathlib import Path

import pytest

from region_engine.config import load_config, with_overrides
from region_engine.web import make_server

CFG = Path(__file__).resolve().parent.parent / "configs" / "default.toml"


@pytest.fixture()
def base_url():
    cfg = with_overrides(load_config(CFG), duration=2.0, time_scale=100.0)
    server = make_server(cfg, port=0)   # port 0 = pick any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_page_and_scene(base_url):
    assert b"Region classifier" in urllib.request.urlopen(base_url + "/").read()
    scene = json.load(urllib.request.urlopen(base_url + "/api/scene"))
    assert [r["name"] for r in scene["regions"]] == ["A", "B"]


def test_stream_sends_ticks_then_done(base_url):
    body = urllib.request.urlopen(base_url + "/api/stream").read().decode()
    assert body.count("data: ") > 20
    assert "event: done" in body
    assert '"est": "Outside"' in body
