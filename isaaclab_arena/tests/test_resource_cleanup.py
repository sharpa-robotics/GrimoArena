# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check native and Kit cleanup without starting a simulation."""

import unittest
from unittest.mock import Mock, patch

from isaaclab_arena.evaluation import resource_cleanup


class ResourceCleanupTests(unittest.TestCase):
    def test_native_cleanup_does_not_teardown_kit(self):
        env = Mock()
        with (
            patch("isaaclab.utils.version.has_kit", return_value=False),
            patch.object(resource_cleanup, "teardown_simulation_app") as teardown,
            patch.object(resource_cleanup, "collect_garbage_and_clear_cuda_cache") as collect,
        ):
            resource_cleanup.close_environment(env)
        teardown.assert_not_called()
        env.close.assert_called_once_with()
        collect.assert_called_once_with()

    def test_kit_cleanup_retains_teardown_and_closes_after_failure(self):
        env = Mock()
        with (
            patch("isaaclab.utils.version.has_kit", return_value=True),
            patch.object(resource_cleanup, "teardown_simulation_app", side_effect=RuntimeError("teardown")) as teardown,
            patch.object(resource_cleanup, "collect_garbage_and_clear_cuda_cache") as collect,
        ):
            with self.assertRaisesRegex(RuntimeError, "teardown"):
                resource_cleanup.close_environment(env)
        teardown.assert_called_once_with(suppress_exceptions=False, make_new_stage=True)
        env.close.assert_called_once_with()
        collect.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
