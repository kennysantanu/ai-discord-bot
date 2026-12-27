"""Tests for panel self-signed TLS bundle management, runner wiring, and real-socket probes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import http.client
from http.cookies import SimpleCookie
import ipaddress
import os
from pathlib import Path
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

try:
    from cryptography import x509
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, ExtensionOID
    import uvicorn

    HAS_TLS_DEPS = True
except ModuleNotFoundError:
    HAS_TLS_DEPS = False

from aibot.core.config import Config
from aibot.core.db import connect
from aibot.core.migrate import migrate
from aibot.core.registry import MANIFESTS, seed_features
from aibot.panel.auth import set_credential
from aibot.panel.runner import run_panel
from aibot.panel.tls import PANEL_TLS_FILENAME, ensure_panel_tls_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_panel_healthcheck_script() -> str:
    compose_lines = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8").splitlines()
    in_panel = False
    in_healthcheck = False
    collecting = False
    block_indent: int | None = None
    collected: list[str] = []

    for line in compose_lines:
        if line.startswith("  panel:"):
            in_panel = True
            continue
        if in_panel and line.startswith("  ") and not line.startswith("    ") and line.strip():
            break
        if not in_panel:
            continue
        if line.strip() == "healthcheck:":
            in_healthcheck = True
            continue
        if not in_healthcheck:
            continue
        if not collecting:
            if line.strip() == "- >-":
                collecting = True
            continue
        if not line.strip():
            break
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is None:
            block_indent = indent
        if indent < block_indent:
            break
        collected.append(line.strip())

    if not collected:
        raise AssertionError("panel healthcheck command not found in docker-compose.yml")
    return " ".join(collected)


def _cert_fingerprint(bundle_path: Path) -> bytes:
    cert = x509.load_pem_x509_certificate(bundle_path.read_bytes())
    return cert.fingerprint(hashes.SHA256())


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _clean_aibot_env(overrides: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("AIBOT_") or key == "DISCORD_TOKEN":
            del env[key]
    env.update(overrides)
    return env


@unittest.skipUnless(HAS_TLS_DEPS, "panel TLS dependencies are not installed")
class TestPanelTlsBundleAndRunner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_loopback_runner_passes_no_tls_and_leaves_bundle_absent(self) -> None:
        db_path = self.data_dir / "panel.db"
        conn = connect(db_path)
        try:
            migrate(conn)
            seed_features(conn, MANIFESTS)
            cfg = Config(
                env="prod",
                db_path=db_path,
                guild_id=None,
                discord_token=None,
                log_level="WARNING",
                panel_host="0.0.0.0",
                panel_port=8080,
                panel_address="127.0.0.1",
            )
            self.assertFalse(cfg.panel_tls)

            captured: dict[str, object] = {}

            class _FakeServer:
                def __init__(self, uv_cfg: uvicorn.Config) -> None:
                    captured["uv_cfg"] = uv_cfg

                def run(self) -> None:
                    captured["ran"] = True

            with mock.patch.object(uvicorn, "Server", _FakeServer):
                rc = run_panel(cfg, conn)

            self.assertEqual(rc, 0)
            self.assertTrue(captured.get("ran"))
            uv_cfg = captured["uv_cfg"]
            assert isinstance(uv_cfg, uvicorn.Config)
            self.assertIsNone(uv_cfg.ssl_certfile)
            self.assertFalse((self.data_dir / PANEL_TLS_FILENAME).exists())

            # Loopback startup also leaves a pre-existing bundle untouched.
            existing_bundle = self.data_dir / PANEL_TLS_FILENAME
            existing_bundle.write_text("leave-me-alone", encoding="utf-8")
            with mock.patch.object(uvicorn, "Server", _FakeServer):
                self.assertEqual(run_panel(cfg, conn), 0)
            self.assertEqual(existing_bundle.read_text(encoding="utf-8"), "leave-me-alone")
        finally:
            conn.close()

    def test_generated_bundle_mode_loadable_extensions_sans_and_dates(self) -> None:
        with mock.patch("aibot.panel.tls.socket.gethostname", return_value="panel-host.local"):
            bundle = ensure_panel_tls_bundle(self.data_dir, "192.168.1.50", now=self.t0)

        self.assertEqual(bundle, self.data_dir / PANEL_TLS_FILENAME)
        self.assertEqual(stat.S_IMODE(bundle.stat().st_mode), 0o600)

        # OpenSSL / Python SSLContext can load the combined PEM directly.
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(bundle))

        raw = bundle.read_bytes()
        private_key = serialization.load_pem_private_key(raw, password=None)
        cert = x509.load_pem_x509_certificate(raw)
        self.assertIsInstance(private_key, ec.EllipticCurvePrivateKey)
        self.assertIsInstance(private_key.curve, ec.SECP256R1)
        self.assertLess(raw.index(b"BEGIN PRIVATE KEY"), raw.index(b"BEGIN CERTIFICATE"))

        # Validity window: not_before 5 minutes before now, not_after 365 days after now.
        self.assertEqual(cert.not_valid_before_utc, self.t0 - timedelta(minutes=5))
        self.assertEqual(cert.not_valid_after_utc, self.t0 + timedelta(days=365))

        # Extensions: critical BasicConstraints CA:FALSE, critical KeyUsage digitalSignature only,
        # ExtendedKeyUsage serverAuth, and SANs.
        bc_ext = cert.extensions.get_extension_for_class(x509.BasicConstraints)
        self.assertTrue(bc_ext.critical)
        self.assertFalse(bc_ext.value.ca)

        ku_ext = cert.extensions.get_extension_for_class(x509.KeyUsage)
        self.assertTrue(ku_ext.critical)
        self.assertTrue(ku_ext.value.digital_signature)
        self.assertFalse(ku_ext.value.content_commitment)
        self.assertFalse(ku_ext.value.key_encipherment)
        self.assertFalse(ku_ext.value.data_encipherment)
        self.assertFalse(ku_ext.value.key_agreement)
        self.assertFalse(ku_ext.value.key_cert_sign)
        self.assertFalse(ku_ext.value.crl_sign)

        eku_ext = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage)
        self.assertEqual(list(eku_ext.value), [ExtendedKeyUsageOID.SERVER_AUTH])

        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        dns_names = set(san_ext.get_values_for_type(x509.DNSName))
        ip_addrs = set(san_ext.get_values_for_type(x509.IPAddress))
        self.assertEqual(dns_names, {"localhost", "panel-host.local"})
        self.assertEqual(
            ip_addrs,
            {
                ipaddress.IPv4Address("127.0.0.1"),
                ipaddress.IPv6Address("::1"),
                ipaddress.IPv4Address("192.168.1.50"),
            },
        )

        # Wildcard 0.0.0.0 must not add 0.0.0.0 as an IP SAN.
        wildcard_dir = self.data_dir / "wildcard"
        wildcard_bundle = ensure_panel_tls_bundle(wildcard_dir, "0.0.0.0", now=self.t0)
        wc_cert = x509.load_pem_x509_certificate(wildcard_bundle.read_bytes())
        wc_ips = set(
            wc_cert.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value.get_values_for_type(x509.IPAddress)
        )
        self.assertEqual(
            wc_ips,
            {ipaddress.IPv4Address("127.0.0.1"), ipaddress.IPv6Address("::1")},
        )

    def test_reuse_hostname_change_mode_tighten_30_day_boundary_and_rotation(self) -> None:
        with mock.patch("aibot.panel.tls.socket.gethostname", return_value="host-one.local"):
            bundle = ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=self.t0)
        fp_initial = _cert_fingerprint(bundle)

        # Loosen permissions to 0644; reuse must tighten back to 0600 and keep fingerprint.
        os.chmod(bundle, 0o644)
        with mock.patch("aibot.panel.tls.socket.gethostname", return_value="host-two.local"):
            bundle_reused = ensure_panel_tls_bundle(
                self.data_dir,
                "0.0.0.0",
                now=self.t0 + timedelta(days=100),
            )
        self.assertEqual(stat.S_IMODE(bundle_reused.stat().st_mode), 0o600)
        self.assertEqual(_cert_fingerprint(bundle_reused), fp_initial)

        # Controlled clock at exact 30-day remaining boundary -> still reused.
        at_30_days = self.t0 + timedelta(days=365 - 30)
        ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=at_30_days)
        self.assertEqual(_cert_fingerprint(bundle), fp_initial)

        # 1 second inside the 30-day renewal window -> rotated.
        inside_window = at_30_days + timedelta(seconds=1)
        ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=inside_window)
        fp_renewed = _cert_fingerprint(bundle)
        self.assertNotEqual(fp_renewed, fp_initial)

        # Expired certificate -> rotated.
        ensure_panel_tls_bundle(
            self.data_dir,
            "0.0.0.0",
            now=inside_window + timedelta(days=400),
        )
        fp_after_expiry = _cert_fingerprint(bundle)
        self.assertNotEqual(fp_after_expiry, fp_renewed)

        # SAN-incompatible bind (concrete LAN IP missing from wildcard bundle) -> rotated.
        ensure_panel_tls_bundle(
            self.data_dir,
            "192.168.10.20",
            now=inside_window + timedelta(days=400),
        )
        fp_concrete = _cert_fingerprint(bundle)
        self.assertNotEqual(fp_concrete, fp_after_expiry)
        concrete_cert = x509.load_pem_x509_certificate(bundle.read_bytes())
        concrete_ips = set(
            concrete_cert.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value.get_values_for_type(x509.IPAddress)
        )
        self.assertIn(ipaddress.IPv4Address("192.168.10.20"), concrete_ips)

        # Malformed bundle -> rotated cleanly.
        bundle.write_bytes(b"not a valid pem")
        ensure_panel_tls_bundle(
            self.data_dir,
            "192.168.10.20",
            now=inside_window + timedelta(days=400),
        )
        fp_recovered = _cert_fingerprint(bundle)
        self.assertNotEqual(fp_recovered, fp_concrete)

        # Mismatched private key and certificate -> rotated cleanly.
        other_key = ec.generate_private_key(ec.SECP256R1()).private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        cert_only = x509.load_pem_x509_certificate(bundle.read_bytes()).public_bytes(
            serialization.Encoding.PEM
        )
        bundle.write_bytes(other_key + cert_only)
        ensure_panel_tls_bundle(
            self.data_dir,
            "192.168.10.20",
            now=inside_window + timedelta(days=400),
        )
        self.assertNotEqual(_cert_fingerprint(bundle), fp_recovered)

    def test_write_failure_preserves_existing_bundle_and_blocks_server_start(self) -> None:
        db_path = self.data_dir / "panel.db"
        conn = connect(db_path)
        try:
            migrate(conn)
            seed_features(conn, MANIFESTS)

            # First write a valid bundle, then fail replacement during renewal.
            bundle = ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=self.t0)
            original_bytes = bundle.read_bytes()

            with mock.patch("aibot.panel.tls.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    ensure_panel_tls_bundle(
                        self.data_dir,
                        "192.168.1.99",
                        now=self.t0,
                    )
            self.assertEqual(bundle.read_bytes(), original_bytes)
            tmp_files = [p for p in self.data_dir.iterdir() if p.name.startswith(".panel-tls.")]
            self.assertEqual(tmp_files, [])

            # When TLS preparation fails in run_panel, uvicorn.Server is never started.
            cfg = Config(
                env="prod",
                db_path=db_path,
                guild_id=None,
                discord_token=None,
                log_level="WARNING",
                panel_host="0.0.0.0",
                panel_port=8080,
                panel_address="0.0.0.0",
            )
            with (
                mock.patch(
                    "aibot.panel.runner.ensure_panel_tls_bundle",
                    side_effect=PermissionError("read-only data dir"),
                ),
                mock.patch.object(uvicorn, "Server") as server_cls,
            ):
                with self.assertRaises(PermissionError):
                    run_panel(cfg, conn)
            server_cls.assert_not_called()
        finally:
            conn.close()

    def test_unusable_bundle_errors_trigger_regeneration(self) -> None:
        bundle = ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=self.t0)
        fp_initial = _cert_fingerprint(bundle)

        with mock.patch(
            "cryptography.hazmat.primitives.serialization.load_pem_private_key",
            side_effect=UnsupportedAlgorithm("unsupported key"),
        ):
            ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=self.t0)
        fp_after_unsupported = _cert_fingerprint(bundle)
        self.assertNotEqual(fp_after_unsupported, fp_initial)

        for ext_exc in (
            x509.DuplicateExtension("duplicate SAN", ExtensionOID.SUBJECT_ALTERNATIVE_NAME),
            ValueError("malformed extension"),
        ):
            with self.subTest(exc=type(ext_exc).__name__):
                fp_before = _cert_fingerprint(bundle)
                fake_cert = mock.Mock()
                fake_cert.public_key.return_value = x509.load_pem_x509_certificate(
                    bundle.read_bytes()
                ).public_key()
                fake_cert.not_valid_before_utc = self.t0 - timedelta(minutes=5)
                fake_cert.not_valid_after_utc = self.t0 + timedelta(days=365)
                fake_cert.extensions.get_extension_for_class.side_effect = ext_exc
                with mock.patch(
                    "cryptography.x509.load_pem_x509_certificate",
                    return_value=fake_cert,
                ):
                    ensure_panel_tls_bundle(self.data_dir, "0.0.0.0", now=self.t0)
                self.assertNotEqual(_cert_fingerprint(bundle), fp_before)


@unittest.skipUnless(HAS_TLS_DEPS, "panel TLS dependencies are not installed")
class TestPanelRealListenerAndHealthcheck(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.raw_healthcheck = _extract_panel_healthcheck_script()
        self.assertIn("port = 8080;", self.raw_healthcheck)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _start_panel(
        self,
        *,
        db_path: Path,
        port: int,
        panel_address: str,
        app_env: str = "prod",
    ) -> subprocess.Popen[str]:
        env = _clean_aibot_env(
            {
                "AIBOT_ENV": app_env,
                "AIBOT_DB_PATH": str(db_path),
                "AIBOT_LOG_LEVEL": "INFO",
                "AIBOT_PANEL_LISTEN_HOST": "0.0.0.0",
                "AIBOT_PANEL_ADDRESS": panel_address,
                "AIBOT_PANEL_PORT": str(port),
            }
        )
        return subprocess.Popen(
            [sys.executable, "-m", "aibot", "run", "panel"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _stop_panel(self, proc: subprocess.Popen[str]) -> tuple[str, str]:
        if proc.poll() is None:
            proc.terminate()
            try:
                return proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.communicate(timeout=5)
        return proc.communicate(timeout=5)

    def _wait_ready(
        self,
        proc: subprocess.Popen[str],
        *,
        port: int,
        use_tls: bool,
        timeout_s: float = 15.0,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                self.fail(
                    f"panel exited early with code {proc.returncode}\n"
                    f"stdout:\n{out}\nstderr:\n{err}"
                )
            conn: http.client.HTTPConnection | None = None
            try:
                if use_tls:
                    conn = http.client.HTTPSConnection(
                        "127.0.0.1",
                        port,
                        timeout=1.5,
                        context=ssl._create_unverified_context(),
                    )
                else:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
                conn.request("GET", "/healthz")
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return
            except Exception as exc:
                last_err = exc
            finally:
                if conn is not None:
                    conn.close()
            time.sleep(0.1)

        out, err = self._stop_panel(proc)
        self.fail(
            f"panel did not become ready on port {port} (tls={use_tls}) within {timeout_s}s: "
            f"{last_err}\nstdout:\n{out}\nstderr:\n{err}"
        )

    def _run_healthcheck(self, *, port: int, panel_address: str, db_path: Path) -> subprocess.CompletedProcess[str]:
        script = self.raw_healthcheck.replace("port = 8080;", f"port = {port};", 1)
        env = _clean_aibot_env(
            {
                "AIBOT_ENV": "prod",
                "AIBOT_DB_PATH": str(db_path),
                "AIBOT_PANEL_LISTEN_HOST": "0.0.0.0",
                "AIBOT_PANEL_ADDRESS": panel_address,
            }
        )
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_real_uvicorn_loopback_http_and_extracted_healthcheck(self) -> None:
        try:
            port = _free_loopback_port()
        except PermissionError:
            self.skipTest("sandbox forbids local sockets")

        case_dir = self.root / "http_case"
        case_dir.mkdir()
        db_path = case_dir / "panel.db"

        proc = self._start_panel(
            db_path=db_path,
            port=port,
            panel_address="127.0.0.1",
            app_env="prod",
        )
        try:
            self._wait_ready(proc, port=port, use_tls=False)
            self.assertFalse((case_dir / PANEL_TLS_FILENAME).exists())

            ok_probe = self._run_healthcheck(
                port=port, panel_address="127.0.0.1", db_path=db_path
            )
            self.assertEqual(ok_probe.returncode, 0, msg=ok_probe.stderr)

            wrong_proto = self._run_healthcheck(
                port=port, panel_address="0.0.0.0", db_path=db_path
            )
            self.assertNotEqual(wrong_proto.returncode, 0)
        finally:
            self._stop_panel(proc)

        stopped_probe = self._run_healthcheck(
            port=port, panel_address="127.0.0.1", db_path=db_path
        )
        self.assertNotEqual(stopped_probe.returncode, 0)

    def test_real_uvicorn_lan_https_healthcheck_and_prod_secure_login(self) -> None:
        try:
            port = _free_loopback_port()
        except PermissionError:
            self.skipTest("sandbox forbids local sockets")

        case_dir = self.root / "https_case"
        case_dir.mkdir()
        db_path = case_dir / "panel.db"
        password = "real-socket-https-password-2026"

        init_conn = connect(db_path)
        try:
            migrate(init_conn)
            seed_features(init_conn, MANIFESTS)
            set_credential(init_conn, password, actor="test", overwrite=True)
        finally:
            init_conn.close()

        proc = self._start_panel(
            db_path=db_path,
            port=port,
            panel_address="0.0.0.0",
            app_env="prod",
        )
        try:
            self._wait_ready(proc, port=port, use_tls=True)
            bundle = case_dir / PANEL_TLS_FILENAME
            self.assertTrue(bundle.is_file())
            self.assertEqual(stat.S_IMODE(bundle.stat().st_mode), 0o600)

            ok_probe = self._run_healthcheck(
                port=port, panel_address="0.0.0.0", db_path=db_path
            )
            self.assertEqual(ok_probe.returncode, 0, msg=ok_probe.stderr)

            wrong_proto = self._run_healthcheck(
                port=port, panel_address="127.0.0.1", db_path=db_path
            )
            self.assertNotEqual(wrong_proto.returncode, 0)

            # Exercise production HTTPS login over the real socket.
            client = http.client.HTTPSConnection(
                "127.0.0.1",
                port,
                timeout=5,
                context=ssl._create_unverified_context(),
            )
            try:
                client.request(
                    "POST",
                    "/login",
                    body=f"password={password}",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                login_resp = client.getresponse()
                login_resp.read()
                self.assertEqual(login_resp.status, 303)
                set_cookie_header = login_resp.getheader("Set-Cookie") or ""
                self.assertIn("Secure", set_cookie_header)
                self.assertIn("HttpOnly", set_cookie_header)
                self.assertIn("SameSite=lax", set_cookie_header)
                self.assertIn("Path=/", set_cookie_header)
                self.assertNotIn("Domain=", set_cookie_header)

                jar = SimpleCookie()
                jar.load(set_cookie_header)
                cookie_names = list(jar.keys())
                self.assertEqual(len(cookie_names), 1)
                session_name = cookie_names[0]
                self.assertTrue(
                    session_name.startswith("__Host-aibot_session_"),
                    msg=f"unexpected cookie name: {session_name}",
                )
                session_val = jar[session_name].value

                client.request(
                    "GET",
                    "/api/status",
                    headers={"Cookie": f"{session_name}={session_val}"},
                )
                status_resp = client.getresponse()
                status_resp.read()
                self.assertEqual(status_resp.status, 200)
            finally:
                client.close()
        finally:
            self._stop_panel(proc)

        stopped_probe = self._run_healthcheck(
            port=port, panel_address="0.0.0.0", db_path=db_path
        )
        self.assertNotEqual(stopped_probe.returncode, 0)


if __name__ == "__main__":
    unittest.main()
