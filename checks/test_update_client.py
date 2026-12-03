import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request
from zipfile import ZipFile

from orbit_update import client


def archive(files):
    output = io.BytesIO()
    with ZipFile(output, "w") as zipped:
        for name, contents in files.items():
            zipped.writestr(name, contents)
    return output.getvalue()


class UpdateClientTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = "example/orbit-studio"
        self.tag = "v1.10.0"
        self.files = {"my_filter/release.json": json.dumps({"tag": self.tag}),
                      "my_filter/requirements.txt": "numpy",
                      "my_filter/stage2_web/__main__.py": ""}
        self.app = archive(self.files)
        self.models = archive({"runs/demo/best.pt": b"sample checkpoint"})
        self.digest = None
        self.downloads = []
        self.calls = []
        (self.root / "install.json").write_text(json.dumps({"repository": self.repo}))
        self.current = self.root / "current.json"
        self.current.write_text('{"tag":"v1.9.0"}')
        mocked = patch.object(client, "_api", self.serve)
        mocked.start()
        self.addCleanup(mocked.stop)

    def serve(self, path, *, binary=False):
        self.calls.append(path)
        if binary:
            self.downloads.append(path)
            return io.BytesIO(self.models if path.endswith("/2") else self.app)
        assets = []
        for i, (name, content) in enumerate(((client.APP_ASSET, self.app),
                                             (client.MODELS_ASSET, self.models)), 1):
            assets.append({"id": i, "name": name, "size": len(content), "state": "uploaded",
                           "digest": self.digest or "sha256:" + hashlib.sha256(content).hexdigest()})
        return io.BytesIO(json.dumps({"tag_name": self.tag, "assets": assets,
                                     "draft": False, "prerelease": False}).encode())

    def test_check_stage_and_retry_without_activating(self):
        result = client.check(self.root)
        self.assertEqual(result, {"tag": self.tag, "current": "v1.9.0", "available": True})
        self.assertEqual(self.downloads, [])
        self.assertFalse((self.root / "versions").exists())
        self.assertTrue(client.stage(self.root, self.tag)["staged"])
        client.stage(self.root, self.tag)
        self.assertEqual(self.downloads, ["/repos/example/orbit-studio/releases/assets/1"])
        self.assertTrue((self.root / "versions" / self.tag / "my_filter/requirements.txt").is_file())
        self.assertEqual(json.loads(self.current.read_bytes()), {"tag": "v1.9.0"})
        self.assertIn("/repos/example/orbit-studio/releases/tags/v1.10.0", self.calls)

    def test_newer_installed_version_never_downgrades(self):
        self.current.write_text('{"tag":"v2.0.0"}')
        self.assertFalse(client.stage(self.root)["staged"])
        self.assertFalse(self.downloads)

    def test_bad_digest_or_marker_keeps_existing_install(self):
        self.digest = "sha256:" + "0" * 64
        with self.assertRaises(client.UpdateError):
            client.stage(self.root)
        self.digest = None
        self.app = archive({**self.files, "my_filter/release.json": '{"tag":"v1.9.0"}'})
        with self.assertRaises(client.UpdateError):
            client.stage(self.root)
        self.assertEqual(list((self.root / "versions").iterdir()), [])
        self.assertEqual(json.loads(self.current.read_bytes())["tag"], "v1.9.0")

    def test_rejects_conflicting_or_nonportable_entries(self):
        for bad in ("my_filter/../other", "my_filter/C:/other", "my_filter/CON",
                    "my_filter/STAGE2_WEB/other.py", "outside.txt"):
            with self.subTest(bad=bad):
                self.app = archive({**self.files, bad: b"test"})
                with self.assertRaises(client.UpdateError):
                    client.stage(self.root)
                self.assertFalse((self.root / "versions" / self.tag).exists())

    def test_bootstrap_pins_version_and_installs_models_separately(self):
        new = self.root / "new installation"
        client.install_release(new, self.repo, self.tag)
        self.assertFalse((new / "current.json").exists())
        runs = new / "state/runs"
        runs.mkdir(parents=True)
        client.install_models(self.repo, self.tag, runs)
        self.assertEqual((runs / "demo/best.pt").read_bytes(), b"sample checkpoint")
        (runs / "custom.pt").write_bytes(b"local")
        client.install_models(self.repo, self.tag, runs)
        self.assertEqual((runs / "custom.pt").read_bytes(), b"local")
        self.assertEqual(len(self.downloads), 2)
        (runs / client.MODEL_RECEIPT).unlink()
        with self.assertRaises(client.UpdateError):
            client.install_models(self.repo, self.tag, runs)
        self.assertEqual((runs / "custom.pt").read_bytes(), b"local")

    def test_invalid_repository_and_tag_are_rejected_before_network(self):
        for repo, tag in (("https://example.org", self.tag), ("example/..", self.tag),
                          (self.repo, "v01.0.0"), (self.repo, "../v1.2.3")):
            with self.subTest(repo=repo, tag=tag), self.assertRaises(client.UpdateError):
                client.install_release(self.root, repo, tag)
        self.assertFalse(self.calls)

    def test_asset_redirect_has_no_credentials(self):
        req = Request("https://api.github.com/test", headers={"Authorization": "Bearer example"})
        redirect = client._ReleaseRedirect()
        url = "https://release-assets.githubusercontent.com/download"
        next_req = redirect.redirect_request(req, None, 302, "", {}, url)
        self.assertFalse(next_req.has_header("Authorization"))
        with self.assertRaises(client.UpdateError):
            redirect.redirect_request(req, None, 302, "", {}, "https://example.org/download")


class ConnectionCauseTests(unittest.TestCase):
    """Failures before any GitHub response name their cause instead of a generic offline message."""

    def setUp(self):
        token = patch.object(client, "_token", return_value="")
        token.start()
        self.addCleanup(token.stop)

    def message(self, error, *, during_read=False):
        class Response(io.BytesIO):
            def read(self, *args):
                raise error

        class Opener:
            def open(self, req, timeout):
                if during_read:
                    return Response()
                raise error

        with patch.object(client, "build_opener", return_value=Opener()), \
                self.assertRaises(client.UpdateError) as caught:
            if during_read:
                with tempfile.TemporaryDirectory() as temp:
                    client._download("example/orbit-studio", {"id": 2, "size": 9, "digest": ""}, Path(temp) / "m.zip")
            else:
                client._release("example/orbit-studio", "v1.1.2")
        text = str(caught.exception)
        self.assertTrue(text.startswith("GitHub에 연결할 수 없습니다. "), text)
        return text

    def test_each_cause_is_named(self):
        import errno
        import http.client
        import socket
        import ssl
        from urllib.error import URLError

        certificate = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        certificate.verify_message = "unable to get local issuer certificate"
        cases = [
            (URLError(certificate), "HTTPS 인증서를 확인하지 못했습니다 (unable to get local issuer certificate)"),
            (URLError(ssl.SSLCertVerificationError(1, "certificate has expired")), "certificate has expired"),
            (URLError(socket.gaierror(11001, "getaddrinfo failed")), "(DNS)"),
            (URLError(TimeoutError("timed out")), "응답 시간이 초과되었습니다"),
            (URLError(OSError("Tunnel connection failed: 407 Proxy Authentication Required")),
             "프록시가 연결을 거부했습니다 (407 Proxy Authentication Required)"),
            (URLError(ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number")), "HTTPS 연결을 맺지 못했습니다"),
            (URLError(ConnectionRefusedError(10061, "refused")), "연결이 거부되었거나 도중에 끊겼습니다"),
            (http.client.RemoteDisconnected("closed"), "연결이 거부되었거나 도중에 끊겼습니다"),
            (URLError(OSError(errno.ENETUNREACH, "Network is unreachable")), "네트워크에 연결되어 있지 않거나"),
        ]
        for error, expected in cases:
            with self.subTest(error=repr(error)):
                self.assertIn(expected, self.message(error))

    def test_a_stalled_download_is_a_timeout(self):
        import http.client

        self.assertIn("응답 시간이 초과되었습니다", self.message(TimeoutError("timed out"), during_read=True))
        self.assertIn("도중에 끊겼습니다", self.message(http.client.IncompleteRead(b"x", 8), during_read=True))

    def test_other_causes_show_their_type_without_proxy_credentials(self):
        from urllib.error import URLError

        text = self.message(URLError(OSError("proxy http://user:secret@proxy.example:8080 failed")))
        self.assertIn("인터넷 연결을 확인하세요 (OSError: proxy http://proxy.example:8080 failed)", text)
        self.assertNotIn("secret", text)


if __name__ == "__main__":
    unittest.main()
