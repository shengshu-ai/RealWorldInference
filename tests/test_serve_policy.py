"""Generic policy server entry point: loading, kwargs and readiness contracts."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import numpy as np

from controllers.simulation.common.policy_client import SyncPolicyClient
from policy import serve_policy
from utils.message import Observation

ROOT = Path(__file__).resolve().parents[1]

POLICY_MODULE = textwrap.dedent('''
    import os
    import time

    import numpy as np

    from policy.policies.base_policy import BasePolicy
    from utils.message import Action


    class EchoPolicy(BasePolicy):
        def __init__(self, marker=None, scale=1.0, sleep=0.0, fail=False):
            if sleep:
                time.sleep(sleep)
            if fail:
                raise RuntimeError("model failed to load")
            self.marker = marker
            self.scale = scale
            self.obs = None
            if marker:
                with open(marker + ".init", "w") as f:
                    f.write("init")

        def reset(self):
            self.obs = None

        def update_obs(self, observation):
            self.obs = observation

        def get_action(self):
            state = np.asarray(self.obs.state, dtype=np.float32)
            return Action(action=np.stack([state * self.scale] * 2))

        def close(self):
            if self.marker:
                with open(self.marker, "w") as f:
                    f.write("closed")


    class NotAPolicy:
        pass
''')


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class _TempPolicyDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        pkg = self.tmp / "rwi_test_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "echo_policy.py").write_text(POLICY_MODULE)
        self._sys_path = list(sys.path)

    def tearDown(self):
        sys.path[:] = self._sys_path
        for name in [m for m in sys.modules if m.startswith("rwi_test_pkg")]:
            del sys.modules[name]
        self._tmp.cleanup()


class LoadingTest(_TempPolicyDir):
    def test_bad_spec_format(self):
        for spec in ("no_colon", ":Cls", "mod:", "a:b:c", ""):
            with self.subTest(spec=spec):
                with self.assertRaisesRegex(serve_policy.PolicyLoadError, "MODULE|module:ClassName"):
                    serve_policy.load_policy_class(spec)

    def test_missing_module_suggests_policy_path(self):
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "--policy-path"):
            serve_policy.load_policy_class("rwi_test_pkg.echo_policy:EchoPolicy")

    def test_missing_attribute(self):
        serve_policy.add_policy_paths([str(self.tmp)])
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "no attribute 'Nope'"):
            serve_policy.load_policy_class("rwi_test_pkg.echo_policy:Nope")

    def test_non_base_policy_class(self):
        serve_policy.add_policy_paths([str(self.tmp)])
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "BasePolicy"):
            serve_policy.load_policy_class("rwi_test_pkg.echo_policy:NotAPolicy")
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "abstract"):
            serve_policy.load_policy_class("policy.policies.base_policy:BasePolicy")

    def test_policy_path_import(self):
        serve_policy.add_policy_paths([str(self.tmp)])
        self.assertEqual(sys.path[0], str(self.tmp.resolve()))
        cls = serve_policy.load_policy_class("rwi_test_pkg.echo_policy:EchoPolicy")
        self.assertEqual(cls.__name__, "EchoPolicy")

    def test_policy_path_must_exist(self):
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "not a directory"):
            serve_policy.add_policy_paths([str(self.tmp / "missing")])


class KwargsTest(_TempPolicyDir):
    def test_inline_json(self):
        self.assertEqual(serve_policy.load_policy_kwargs('{"a": 1, "b": [2]}'), {"a": 1, "b": [2]})
        self.assertEqual(serve_policy.load_policy_kwargs(None, None), {})

    def test_inline_must_be_object(self):
        for bad in ("[1, 2]", "not json", "3"):
            with self.subTest(bad=bad):
                with self.assertRaises(serve_policy.PolicyLoadError):
                    serve_policy.load_policy_kwargs(bad)

    def test_json_and_yaml_files(self):
        json_file = self.tmp / "kw.json"
        json_file.write_text('{"a": 1}')
        yaml_file = self.tmp / "kw.yaml"
        yaml_file.write_text("a: 2\nb: hello\n")
        self.assertEqual(serve_policy.load_policy_kwargs(None, str(json_file)), {"a": 1})
        self.assertEqual(serve_policy.load_policy_kwargs(None, str(yaml_file)), {"a": 2, "b": "hello"})

    def test_file_must_be_mapping_and_exist(self):
        bad = self.tmp / "kw.yaml"
        bad.write_text("- 1\n- 2\n")
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "mapping"):
            serve_policy.load_policy_kwargs(None, str(bad))
        with self.assertRaisesRegex(serve_policy.PolicyLoadError, "cannot read"):
            serve_policy.load_policy_kwargs(None, str(self.tmp / "missing.yaml"))

    def test_inline_overrides_file(self):
        path = self.tmp / "kw.yaml"
        path.write_text("a: 1\nb: 2\n")
        self.assertEqual(
            serve_policy.load_policy_kwargs('{"b": 3, "c": 4}', str(path)),
            {"a": 1, "b": 3, "c": 4},
        )

    def test_loopback_detection(self):
        for host in ("127.0.0.1", "localhost", "::1"):
            self.assertTrue(serve_policy.is_loopback(host), host)
        for host in ("0.0.0.0", "", "example.org"):
            self.assertFalse(serve_policy.is_loopback(host), host)


class ServerProcessTest(_TempPolicyDir):
    def _start(self, port, **kwargs):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            sys.executable, "-m", "policy.serve_policy",
            "--policy-path", str(self.tmp),
            "--policy", "rwi_test_pkg.echo_policy:EchoPolicy",
            "--policy-kwargs", json.dumps(kwargs),
            "--port", str(port),
            "--handshake-timeout", "5", "--frame-timeout", "5",
        ]
        proc = subprocess.Popen(
            cmd, cwd=str(self.tmp), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        self.addCleanup(self._kill, proc)
        return proc

    @staticmethod
    def _kill(proc):
        if proc.poll() is None:
            proc.kill()
        proc.communicate()

    @staticmethod
    def _wait_port(proc, port, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _port_open(port):
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False

    def test_end_to_end_infer_and_clean_shutdown(self):
        port = _free_port()
        marker = str(self.tmp / "closed")
        proc = self._start(port, marker=marker, scale=2.0)
        self.assertTrue(self._wait_port(proc, port), "server did not open its port")

        client = SyncPolicyClient(
            f"ws://127.0.0.1:{port}", inference_timeout=5, connect_timeout=5,
            connect_retries=1, retry_interval=0.1,
        )
        try:
            client.connect("pick up the cube")
            obs = Observation(
                images={"head": np.zeros((1, 8, 8, 3), dtype=np.uint8)},
                state=np.array([1.0, -0.5, 3.0], dtype=np.float32),
                image_format="raw",
            )
            action = client.infer(obs)
        finally:
            client.close()
        np.testing.assert_allclose(action.action, [[2.0, -1.0, 6.0]] * 2)
        self.assertEqual(action.kwargs.get("obs_step"), 0)

        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0, out)
        self.assertEqual(Path(marker).read_text(), "closed")
        self.assertIn(f"Listening on ws://127.0.0.1:{port}", out)

    def test_port_opens_only_after_model_loaded(self):
        port = _free_port()
        marker = str(self.tmp / "slow")
        start = time.monotonic()
        proc = self._start(port, marker=marker, sleep=1.5)
        self.assertTrue(self._wait_port(proc, port), "server did not open its port")
        # The port is open, so __init__ (which sleeps, then writes .init) has finished.
        self.assertGreaterEqual(time.monotonic() - start, 1.5)
        self.assertTrue(Path(marker + ".init").exists(), "port opened before __init__ finished")

    def test_failing_init_exits_nonzero_without_listening(self):
        port = _free_port()
        proc = self._start(port, sleep=0.3, fail=True)
        opened = False
        while proc.poll() is None:
            opened = opened or _port_open(port)
            time.sleep(0.02)
        out, _ = proc.communicate(timeout=10)
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertFalse(opened, "port opened although the policy failed to load")
        self.assertIn("model failed to load", out)
        self.assertNotIn("Listening on", out)


if __name__ == "__main__":
    unittest.main()
