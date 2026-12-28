"""Check local development signing in an isolated directory before GPU export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import flare_heliopause
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from ignition.signing import load_key


def main():
    with TemporaryDirectory() as folder:
        create = flare_heliopause.export_development_publisher
        publisher = json.loads(create(folder))
        root = Path(folder)
        key = load_key(root / "development-signing-key.pem")
        if json.loads(create(folder))["fingerprint"] != publisher["fingerprint"]:
            raise RuntimeError("Repeated initialization changed the local signing identity")
        profile, = json.loads((root / "development-publisher.json").read_text())
        public = Ed25519PublicKey.from_public_bytes(bytes(profile["public_key"]))
        message = b"local publisher verification"
        public.verify(key.sign(message), message)
    print("Temporary publisher creation, reuse and signature verification passed")


if __name__ == "__main__":
    main()
