"""GPU-free tests that every resolved config shares the table table_position() reports.

    .venv/bin/python -m unittest discover -s tests -v
"""

import unittest

from simscale.configs import VALID_MODES, get_task_config, list_env_names, table_position


class TableConfigTest(unittest.TestCase):
    def test_every_env_and_mode_resolves_the_reported_table(self):
        for env_name in [None, *list_env_names()]:
            for mode in [None, *VALID_MODES]:
                with self.subTest(env_name=env_name, mode=mode):
                    table = get_task_config(env_name, mode)["workstation"]["table"]
                    self.assertEqual(tuple(table["position"]), table_position())

    def test_override_that_moves_the_table_is_rejected(self):
        x, y, z = table_position()
        with self.assertRaises(ValueError):
            get_task_config(None, overrides={"workstation": {"table": {"position": [x, y, z + 0.1]}}})

    def test_override_that_repeats_the_table_is_accepted(self):
        table = get_task_config(None)["workstation"]["table"]
        get_task_config(None, overrides={"workstation": {"table": {k: tuple(v) for k, v in table.items()}}})


if __name__ == "__main__":
    unittest.main()
