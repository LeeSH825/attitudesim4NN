"""Exercise the stage 5 privacy oracle with fresh credentials kept only in memory."""
import base64
from hashlib import sha256
import os
from pathlib import Path
import secrets
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage5_privacy import PROOFS, assert_observed, credential_digests, inspect_credentials, observe_enrollment
from stage2_web.cluster import pki
from stage2_web.cluster.coordinator import Coordinator


class EnrollmentPrivacyTests(unittest.TestCase):
    def test_issued_challenge_and_signed_proof_in_public_evidence(self):
        for name in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if name in os.environ or name == "ORBIT_STUDIO_STATE_DIR":
                safe_state(os.environ.get(name))
        with tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as folder:
            nodes = [SimpleNamespace(temp=safe_state(Path(folder)/i/"temp")) for i in ("1","3")]
            for node in nodes:
                node.temp.mkdir(parents=True)
            challenge = secrets.token_urlsafe(32)
            eid = secrets.token_urlsafe(32)
            with patch.object(Coordinator, "_pickup", return_value={"state": "approved", "challenge": challenge}), \
                    patch.object(pki, "sign_challenge", pki.sign_challenge):
                observe_enrollment(nodes[0].temp.parent)
                Coordinator._pickup(None, None, None, "/v1/enroll/status", {})
            with patch.object(Coordinator, "_pickup", Coordinator._pickup), \
                    patch.object(pki, "sign_challenge", pki.sign_challenge):
                observe_enrollment(nodes[1].temp.parent)
                signature = pki.sign_challenge(pki.new_key(), eid, challenge)
            assert_observed(nodes)
            digests = credential_digests(nodes)
            proof = base64.b64decode(signature)
            secrets_in_memory = [challenge.encode(), signature.encode(), proof]
            evidence = b"".join((node.temp / PROOFS).read_bytes() for node in nodes)
            inspect_credentials(evidence, digests, "evidence")
            for word in secrets_in_memory:
                self.assertFalse(word in evidence)
                self.assertTrue(sha256(word).hexdigest().encode() in evidence)
            for raw in [*secrets_in_memory, challenge.encode("utf-16le"), signature.encode("utf-16be")]:
                with self.assertRaises(AssertionError) as caught:
                    inspect_credentials(b"prefixABC" + raw + b"XYZsuffix", digests, "evidence")
                self.assertTrue(challenge not in str(caught.exception) and signature not in str(caught.exception))
            with self.assertRaises(AssertionError) as caught:
                inspect_credentials(b"ordinary contents", digests, challenge + ".json")
            self.assertTrue(challenge not in str(caught.exception))
            inspect_credentials(secrets.token_urlsafe(32).encode(), digests, "control")
