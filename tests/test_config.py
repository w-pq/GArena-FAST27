from __future__ import annotations

import unittest
from dataclasses import replace

from garena.config import load_backend_preset, validate_backend_params
from garena.grid import generate_grid


class BackendParameterConstraintTests(unittest.TestCase):
    def test_default_vamana_grid_satisfies_l_at_least_r(self) -> None:
        config = load_backend_preset("diskann_vamana")

        validate_backend_params(config)

        grid = generate_grid(config.params)
        self.assertTrue(grid)
        self.assertTrue(all(item["L"] >= item["R"] for item in grid))

    def test_vamana_accepts_custom_grid_with_l_below_r(self) -> None:
        config = replace(
            load_backend_preset("diskann_vamana"),
            params={"R": [64, 96], "L": [50, 100]},
        )

        validate_backend_params(config)

        grid = generate_grid(config.params)
        self.assertTrue(any(item["L"] < item["R"] for item in grid))

    def test_nsg_does_not_apply_vamana_constraint(self) -> None:
        config = replace(
            load_backend_preset("faiss_nsg"),
            params={"R": [96], "L": [50]},
        )

        validate_backend_params(config)


if __name__ == "__main__":
    unittest.main()
