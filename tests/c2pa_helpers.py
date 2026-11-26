"""
Test helper: create a JPEG that carries REAL, signed C2PA Content Credentials
saying "made by AI", using a throw-away test certificate made on the fly.
"""
import datetime as dt
from pathlib import Path

import c2pa
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _cert(subject, issuer, pub, signing_key, ca: bool):
    cert = _cert_builder(subject, issuer, pub, signing_key, ca)
    b = cert.add_extension(x509.SubjectKeyIdentifier.from_public_key(pub), critical=False)
    b = b.add_extension(
        x509.AuthorityKeyIdentifier.from_issuer_public_key(signing_key.public_key()), critical=False)
    return b.sign(signing_key, hashes.SHA256())


def _cert_builder(subject, issuer, pub, signing_key, ca: bool):
    now = dt.datetime.now(dt.timezone.utc)
    b = (x509.CertificateBuilder()
         .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject),
                                  x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Test Org")]))
         .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer),
                                 x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Test Org")]))
         .public_key(pub).serial_number(x509.random_serial_number())
         .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=30))
         .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True))
    if ca:
        b = b.add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), True)
    else:
        b = (b.add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), True)
              .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), False))
    return b


def make_signed_ai_jpeg(src: Path, dest: Path, source_type: str = "trainedAlgorithmicMedia") -> Path:
    ca_key = ec.generate_private_key(ec.SECP256R1())
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    ca = _cert("Test CA", "Test CA", ca_key.public_key(), ca_key, ca=True)
    leaf = _cert("Test Signer", "Test CA", leaf_key.public_key(), ca_key, ca=False)
    chain = (leaf.public_bytes(serialization.Encoding.PEM)
             + ca.public_bytes(serialization.Encoding.PEM)).decode()
    key_pem = leaf_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()).decode()

    manifest = {
        "claim_generator_info": [{"name": "TestAI Image Generator", "version": "1.0"}],
        "title": src.name,
        "assertions": [{"label": "c2pa.actions", "data": {"actions": [{
            "action": "c2pa.created",
            "digitalSourceType": f"http://cv.iptc.org/newscodes/digitalsourcetype/{source_type}",
        }]}}],
    }
    info = c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256, chain.encode(), key_pem.encode(), None)
    with c2pa.Signer.from_info(info) as signer, c2pa.Builder(manifest) as builder:
        builder.sign_file(src, dest, signer)
    return dest
