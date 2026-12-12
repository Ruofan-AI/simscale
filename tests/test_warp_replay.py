"""GPU-free tests of simscale.utils.warp_replay: replayed CPU launches compute what plain launches do.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest

import numpy as np
import warp as wp

from simscale.utils import warp_replay

wp.init()


@wp.kernel
def _axpy(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32), a: wp.float32):
    i = wp.tid()
    y[i] = y[i] + a * x[i]


def _launch(module, x, y, a):
    module.wp.launch(_axpy, dim=x.shape[0], inputs=[x, y, a], device="cpu")


class ReplayedLaunchesTest(unittest.TestCase):
    def setUp(self):
        self.module = types.SimpleNamespace(wp=wp)
        self.rng = np.random.default_rng(0)

    def arrays(self):
        x = wp.array(self.rng.normal(size=8).astype(np.float32), device="cpu")
        return x, wp.zeros(8, dtype=wp.float32, device="cpu")

    def test_matches_plain_launches_as_buffers_and_scalars_change(self):
        x, y = self.arrays()
        x_plain, y_plain = wp.clone(x), wp.clone(y)
        launches = {}
        for step in range(20):
            values = self.rng.normal(size=8).astype(np.float32)
            x.numpy()[:] = values  # in place: the recorded pointer stays valid
            x_plain.numpy()[:] = values
            a = 0.5 if step < 10 else 0.25
            with warp_replay.replayed_launches(launches, self.module):
                _launch(self.module, x, y, a)
            _launch(self.module, x_plain, y_plain, a)
        np.testing.assert_array_equal(y.numpy(), y_plain.numpy())
        self.assertEqual(launches[_axpy], 2)  # one recording per scalar value

    def test_a_nan_argument_replays(self):
        x, y = self.arrays()
        launches = {}
        for _ in range(5):
            with warp_replay.replayed_launches(launches, self.module):
                _launch(self.module, x, y, float("nan"))
        self.assertEqual(launches[_axpy], 1)
        self.assertTrue(np.isnan(y.numpy()).all())

    def test_new_arguments_every_call_stay_exact_and_bounded(self):
        _, y = self.arrays()
        launches = {}
        for step in range(3 * warp_replay.MAX_VARIANTS):
            fresh = wp.full(8, float(step), dtype=wp.float32, device="cpu")
            with warp_replay.replayed_launches(launches, self.module):
                _launch(self.module, fresh, y, 1.0)
        np.testing.assert_array_equal(y.numpy(), np.full(8, sum(range(3 * warp_replay.MAX_VARIANTS))))
        self.assertEqual(launches[_axpy], warp_replay.MAX_VARIANTS)

    def test_restores_the_module_warp_after_an_error(self):
        with self.assertRaises(RuntimeError):
            with warp_replay.replayed_launches({}, self.module):
                self.assertIsNot(self.module.wp, wp)
                raise RuntimeError
        self.assertIs(self.module.wp, wp)


if __name__ == "__main__":
    unittest.main()
