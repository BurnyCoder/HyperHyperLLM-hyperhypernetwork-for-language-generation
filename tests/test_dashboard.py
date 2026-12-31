"""Verify the actual dashboard HTTP responses without starting training."""
from http.client import HTTPConnection
from threading import Thread

from hyperhyperllm import cli


def test_snapshot_and_telemetry_share_a_connection(monkeypatch, tmp_path):
    """A full study file, an idle poll and a UTF-8 event each need an exact length."""
    monkeypatch.setattr(cli, "LOGS", tmp_path)
    with cli.dashboard_server(0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = HTTPConnection(*server.server_address, timeout=10)
        try:
            client.connect()
            connection = client.sock
            for path, expected in [
                ("/study.json", (cli.ROOT / "docs/study.json").read_bytes()),
                ("/social.png", (cli.ROOT / "docs/social.png").read_bytes()),
                ("/live.json", b"{}"),
                ("/live.json?refresh=1", '{"name":"θ"}'.encode()),
            ]:
                if "?" in path:
                    (tmp_path / "live.json").write_bytes(expected)
                client.request("GET", path)
                response = client.getresponse()
                assert response.status == 200 and response.version == 11
                assert response.getheader("Content-Length") == str(len(expected))
                assert response.read() == expected
                assert client.sock is connection
        finally:
            client.close()
            server.shutdown()
            worker.join(timeout=5)
