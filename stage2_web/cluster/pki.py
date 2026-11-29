"""P-256 네트워크 CA, 서버/노드 인증서 및 가입 서명."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress

from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .errors import ClusterError

NODE_URI = "urn:orbit-studio:node:"


def new_key():
    return ec.generate_private_key(ec.SECP256R1())


def private_pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def as_pem(cert):
    return cert.public_bytes(serialization.Encoding.PEM).decode("ascii")


def load_cert(pem):
    return x509.load_pem_x509_certificate(pem.encode("ascii") if isinstance(pem, str) else pem)


def cert_fingerprint(pem):
    return load_cert(pem).fingerprint(hashes.SHA256()).hex()


def public_key_fingerprint(public_key):
    der = public_key.public_bytes(serialization.Encoding.DER,
                                  serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()


def _name(label):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, label)])


def make_csr(key, label="Orbit Studio"):
    # Identity in the issued certificate always comes from the coordinator.
    req = x509.CertificateSigningRequestBuilder().subject_name(_name("Orbit Studio node"))
    return req.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM).decode("ascii")


def read_csr(pem):
    try:
        csr = x509.load_pem_x509_csr(pem.encode("ascii"))
        key = csr.public_key()
        if (csr.is_signature_valid and isinstance(key, ec.EllipticCurvePublicKey)
                and isinstance(key.curve, ec.SECP256R1)):
            return key
    except (TypeError, ValueError, AttributeError, UnsupportedAlgorithm):
        pass
    raise ClusterError("invalid_csr", 400)


def _builder(subject, issuer, public_key, now, days):
    moment = datetime.fromtimestamp(now, timezone.utc)
    return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
            .public_key(public_key).serial_number(x509.random_serial_number())
            .not_valid_before(moment - timedelta(minutes=5))
            .not_valid_after(moment + timedelta(days=days))
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False))


def _usage(ca):
    return x509.KeyUsage(digital_signature=True, content_commitment=False,
                         key_encipherment=False, data_encipherment=False, key_agreement=False,
                         key_cert_sign=ca, crl_sign=ca, encipher_only=False, decipher_only=False)


def create_ca(ca_key, now):
    name = _name("Orbit Studio network CA")
    builder = _builder(name, name, ca_key.public_key(), now, 3650)
    return (builder.add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(_usage(True), critical=True).sign(ca_key, hashes.SHA256()))


def issue(ca_cert, ca_key, public_key, identity, purpose, now):
    if purpose == "node":
        cn = NODE_URI + identity
        san = x509.UniformResourceIdentifier(cn)
        eku = [ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]
    else:
        cn = "Orbit Studio coordinator"
        try:
            san = x509.IPAddress(ipaddress.ip_address(identity))
        except ValueError:
            san = x509.DNSName(identity)
        eku = [ExtendedKeyUsageOID.SERVER_AUTH]
    builder = _builder(_name(cn), ca_cert.subject, public_key, now, 365)
    return (builder.add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([san]), critical=False)
            .add_extension(x509.ExtendedKeyUsage(eku), critical=False)
            .add_extension(_usage(False), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                           critical=False)
            .sign(ca_key, hashes.SHA256()))


def matches_node(cert, node_id):
    try:
        alt = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        return alt.value.get_values_for_type(x509.UniformResourceIdentifier) == [NODE_URI + node_id]
    except x509.ExtensionNotFound:
        return False


def _proof(enrollment_id, challenge):
    return b"orbit-studio-enrollment-proof/1\n" + enrollment_id.encode("ascii") + b"\n" + challenge.encode("ascii")


def sign_challenge(key, enrollment_id, challenge):
    signature = key.sign(_proof(enrollment_id, challenge), ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(signature).decode("ascii")


def verify_challenge(key, enrollment_id, challenge, signature):
    try:
        key.verify(base64.b64decode(signature, validate=True), _proof(enrollment_id, challenge),
                   ec.ECDSA(hashes.SHA256()))
        return True
    except (ValueError, TypeError, InvalidSignature):
        return False
