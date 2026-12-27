"""边界、时序对齐、样本独立性和参数导数的自动测试。运行 python3 -m unittest -v。"""
import json
import unittest
from pathlib import Path

import numpy as np

from model import KEYS, Plans, _normal_equations, mode_state, predict

ROOT = Path(__file__).resolve().parent


class OilModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((ROOT / "results/model.json").read_text(encoding="utf-8"))
        cls.x = np.load(ROOT / "data/train_x.npy", mmap_mode="r")[:8].astype(float)
        cls.y = np.load(ROOT / "data/train_y.npy", mmap_mode="r")[:8].astype(float)

    def test_command_carry(self):
        commands = np.array([[-1, 0, 1, 0, 0], [1, 0, -1, 0, 1]])
        actual = mode_state(commands)
        np.testing.assert_array_equal(actual, [[-1, -1, 1, 1, 1], [1, 1, -1, -1, 1]])
        with self.assertRaises(ValueError):
            mode_state(np.array([[0, 1]]))

    def test_sample_independence(self):
        joint = predict(self.x, self.model)
        solo = np.vstack([predict(row[None], self.model) for row in self.x])
        np.testing.assert_allclose(joint, solo, rtol=0, atol=1e-10)
        np.testing.assert_allclose(joint[::-1], predict(self.x[::-1], self.model), rtol=0, atol=1e-10)

    def test_effective_hour(self):
        baseline = predict(self.x, self.model)
        self.assertEqual(baseline.shape, (8, 96))
        for j in (1, 2, 24, 96):
            changed = self.x.copy()
            changed[:, 72+j-1, 3] += 1  # 只改第 72+j 条环境温度预报
            diff = predict(changed, self.model) - baseline
            np.testing.assert_allclose(diff[:, :j-1], 0., atol=1e-12)
            self.assertTrue(np.all(diff[:, j-1] > 0))
        changed = self.x.copy()
        changed[:, 71, 3] += 1
        self.assertTrue(np.all(predict(changed, self.model)[:, 0] > baseline[:, 0]))

    def test_gradient(self):
        plans = Plans.from_array(self.x, self.model["delays"])
        p = np.array([self.model["parameters"][k] for k in KEYS])
        _, rhs, _ = _normal_equations(plans, self.y, p)

        def objective(q):
            temp, rate, *_ = plans.forward(q, training=True)
            err = self.y - temp[:, 72:]
            return .5 * np.sum((err[:, 1:] - (1-rate[:, 73:])*err[:, :-1])**2)

        for i, key in enumerate(KEYS):
            direction = np.zeros_like(p)
            direction[i] = 1e-7
            numerical = (objective(p+direction) - objective(p-direction)) / (2*direction[i])
            np.testing.assert_allclose(-rhs[i], numerical, rtol=2e-5, atol=1e-5, err_msg=key)


if __name__ == "__main__":
    unittest.main()
