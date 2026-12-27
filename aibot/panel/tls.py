"""Self-signed TLS bundle management for non-loopback admin panel binds."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ipaddress
import os
from pathlib import Path
import socket
import ssl
import stat
import tempfile

PANEL_TLS_FILENAME = "panel-tls.pem"
CERT_VALIDITY_DAYS = 365
CERT_RENEW_THRESHOLD_DAYS = 30
CERT_NOT_BEFORE_SKEW_MINUTES = 5


def _now_utc(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _concrete_non_loopback_ip(
    panel_address: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if panel_address.lower() == "localhost":
        return None
    addr_text = panel_address
    if addr_text.startswith("[") and addr_text.endswith("]"):
        addr_text = addr_text[1:-1]
    try:
        addr = ipaddress.ip_address(addr_text)
    except ValueError:
        return None
    if addr.is_loopback or addr.is_unspecified:
        return None
    return addr


def _required_ip_sans(
    panel_address: str,
) -> set[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    required: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = {
        ipaddress.IPv4Address("127.0.0.1"),
        ipaddress.IPv6Address("::1"),
    }
    concrete = _concrete_non_loopback_ip(panel_address)
    if concrete is not None:
        required.add(concrete)
    return required


def _is_bundle_reusable(
    bundle_path: Path,
    panel_address: str,
    current: datetime,
) -> bool:
    from cryptography import x509
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization

    raw = bundle_path.read_bytes()
    try:
        private_key = serialization.load_pem_private_key(raw, password=None)
        cert = x509.load_pem_x509_certificate(raw)
    except (TypeError, ValueError, UnsupportedAlgorithm):
        return False

    try:
        key_pub = private_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        cert_pub = cert.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    except (TypeError, ValueError, UnsupportedAlgorithm):
        return False
    if key_pub != cert_pub:
        return False

    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(bundle_path))
    except ssl.SSLError:
        return False

    not_before = cert.not_valid_before_utc
    not_after = cert.not_valid_after_utc
    if current < not_before:
        return False
    if not_after - current < timedelta(days=CERT_RENEW_THRESHOLD_DAYS):
        return False

    try:
        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except (x509.ExtensionNotFound, x509.DuplicateExtension, ValueError):
        return False

    dns_names = {name.lower() for name in san_ext.get_values_for_type(x509.DNSName)}
    if "localhost" not in dns_names:
        return False

    ip_addrs = set(san_ext.get_values_for_type(x509.IPAddress))
    if not _required_ip_sans(panel_address).issubset(ip_addrs):
        return False

    return True


def _generate_bundle_pem(panel_address: str, current: datetime) -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    private_key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])

    san_entries: list[x509.GeneralName] = [x509.DNSName("localhost")]
    hostname = socket.gethostname().strip()
    if hostname and hostname.lower() != "localhost":
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            try:
                san_entries.append(x509.DNSName(hostname))
            except ValueError:
                pass

    ip_sans: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [
        ipaddress.IPv4Address("127.0.0.1"),
        ipaddress.IPv6Address("::1"),
    ]
    concrete = _concrete_non_loopback_ip(panel_address)
    if concrete is not None and concrete not in ip_sans:
        ip_sans.append(concrete)
    san_entries.extend(x509.IPAddress(addr) for addr in ip_sans)

    not_before = current - timedelta(minutes=CERT_NOT_BEFORE_SKEW_MINUTES)
    not_after = current + timedelta(days=CERT_VALIDITY_DAYS)

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key=private_key, algorithm=hashes.SHA256())
    )

    key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    return key_pem + cert_pem


def ensure_panel_tls_bundle(
    data_dir: Path,
    panel_address: str,
    *,
    now: datetime | None = None,
) -> Path:
    """Ensure ``<data_dir>/panel-tls.pem`` holds a valid self-signed key and certificate."""
    current = _now_utc(now)
    bundle_path = data_dir / PANEL_TLS_FILENAME

    try:
        st = os.lstat(bundle_path)
    except FileNotFoundError:
        st = None

    if st is not None:
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"TLS bundle path is not a regular file: {bundle_path}")
        if stat.S_IMODE(st.st_mode) != 0o600:
            os.chmod(bundle_path, 0o600)
        if _is_bundle_reusable(bundle_path, panel_address, current):
            return bundle_path

    data_dir.mkdir(parents=True, exist_ok=True)
    pem_bytes = _generate_bundle_pem(panel_address, current)

    fd, tmp_name = tempfile.mkstemp(prefix=".panel-tls.", suffix=".tmp", dir=data_dir)
    tmp_path = Path(tmp_name)
    closed = False
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            closed = True
            handle.write(pem_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, bundle_path)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return bundle_path
