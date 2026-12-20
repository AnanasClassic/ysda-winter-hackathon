"""Policy reference timing, independent of the physics backend."""
import unittest
from unittest.mock import patch

import numpy as np

from sorbonne_control.control import HOME, target
from sorbonne_control.environment import Env, LinearArmTarget


class InterpolationTests(unittest.TestCase):
    def test_six_axes_early_replacement_and_hold(self):
        start = HOME[:6].copy()
        ramp = LinearArmTarget(start)
        end = start + np.arange(1, 7) * .003
        for i in range(1, 11):
            np.testing.assert_allclose(ramp.advance(end.copy()), start + (end - start) * i / 25,
                                       rtol=0, atol=1e-14)
        turn = ramp.current.copy()
        for i in range(1, 26):
            np.testing.assert_allclose(ramp.advance(start), turn + (start - turn) * i / 25,
                                       rtol=0, atol=1e-14)
        np.testing.assert_array_equal(ramp.current, start)
        for _ in range(50):
            np.testing.assert_array_equal(ramp.advance(start), start)

    def test_delayed_action_gripper_and_cancel(self):
        with Env(engine="mujoco", quality="off") as env:
            q = env.reset()["q"]
            dest = q.copy()
            dest[5] += .02
            with patch.object(env.controller, "step", wraps=env.controller.step) as step:
                env.step(dest, .10, elapsed=.016)
                self.assertEqual(step.call_count, 23)
                first = step.call_args_list[0].args[0]
                np.testing.assert_array_equal(first, target(q + (dest - q) / 25, .10))
                env.set_target(dest, .14)
                env.advance(2)
                np.testing.assert_array_equal(step.call_args.args[0], target(dest, .14))
                env.stop()
                stopped = env.observe()["q"]
                env.set_target(q, .14)
                env.advance()
                np.testing.assert_allclose(step.call_args.args[0][:6], stopped + (q - stopped) / 25,
                                           rtol=0, atol=1e-14)
                env.reset()
                env.advance()
                np.testing.assert_array_equal(env.observe()["q"], q)


if __name__ == "__main__":
    unittest.main()
