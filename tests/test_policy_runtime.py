"""PolicyRuntime action coercion: numpy-only payloads leave the policy server."""

import importlib.util
import unittest

import numpy as np

from controllers.simulation.common.policy_client import PolicyError, SyncPolicyClient
from policy import runtime
from utils import message

from tests.test_sim_common import ChunkPolicy, FakeSim, PolicyServerThread

_HAS_TORCH = importlib.util.find_spec("torch") is not None


class FakeTensor:
    """Torch-like object: only detach/cpu/numpy, never imports torch."""

    def __init__(self, array):
        self._array = np.asarray(array)
        self.calls = []

    def detach(self):
        self.calls.append("detach")
        return self

    def cpu(self):
        self.calls.append("cpu")
        return self

    def numpy(self):
        self.calls.append("numpy")
        return self._array


class ReturningPolicy(ChunkPolicy):
    def __init__(self, result):
        super().__init__()
        self.result = result

    def get_action(self):
        return self.result


def infer(result):
    policy_runtime = runtime.PolicyRuntime(ReturningPolicy(result))
    return policy_runtime.infer(FakeSim().get_observation())


class CoerceActionTest(unittest.TestCase):
    def test_numpy_passthrough_preserves_dtype(self):
        for dtype in (np.float32, np.float64, np.int64, np.bool_):
            array = np.ones((3, 2), dtype=dtype)
            action = infer(message.Action(array, timestamp=1.5))
            self.assertIs(action.action, array)
            self.assertEqual(action.action.dtype, dtype)
            self.assertEqual(action.timestamp, 1.5)

    def test_torch_like_object_is_converted(self):
        tensor = FakeTensor(np.arange(6, dtype=np.float32).reshape(3, 2))
        action = infer(message.Action(tensor))
        self.assertIsInstance(action.action, np.ndarray)
        self.assertEqual(action.action.dtype, np.float32)
        self.assertEqual(tensor.calls, ["detach", "cpu", "numpy"])
        np.testing.assert_array_equal(action.action, np.arange(6).reshape(3, 2))

    def test_nested_lists_become_arrays(self):
        action = infer(message.Action([[1.0, 2.0]]))
        self.assertIsInstance(action.action, np.ndarray)
        self.assertEqual(action.action.shape, (1, 2))

    def test_non_numeric_payloads_rejected(self):
        for payload in (
            np.array([object(), object()], dtype=object),
            {"left": np.zeros(2)},
            np.array(["a", "b"]),
            np.array([1 + 2j]),
            None,
        ):
            with self.subTest(payload=type(payload).__name__):
                with self.assertRaisesRegex(TypeError, "dtype"):
                    infer(message.Action(payload))

    def test_non_action_return_rejected(self):
        with self.assertRaisesRegex(TypeError, "numpy.ndarray"):
            infer(np.zeros((3, 2)))

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_real_torch_tensor_is_converted(self):
        import torch

        tensor = torch.ones((3, 2), dtype=torch.float64, requires_grad=True)
        action = infer(message.Action(tensor))
        self.assertIsInstance(action.action, np.ndarray)
        self.assertEqual(action.action.dtype, np.float64)


class ServerReportsBadActionTest(unittest.TestCase):
    def test_client_receives_readable_policy_error(self):
        bad = ReturningPolicy(message.Action(np.array([object()], dtype=object)))
        with PolicyServerThread(bad) as server:
            client = SyncPolicyClient(server.url, connect_retries=1)
            client.connect("x")
            try:
                with self.assertRaises(PolicyError) as caught:
                    client.infer(FakeSim().get_observation())
            finally:
                client.close()
        self.assertIn("dtype object", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
