"""用每条计划的状态递推预测油温。除训练目标外，模型只接收形如 (n,168,6) 的计划。"""
from dataclasses import dataclass

import numpy as np

START = 72
HORIZON = 96
KEYS = ("rate_center", "rate_span", "cooling_scale", "mode_shift",
        "intercept", "load_tanh", "load_sq", "ambient", "mode", "auxiliary",
        "delayed_load", "slow_load", "slow_auxiliary", "memory_rate", "disturbance")


def mode_state(commands):
    """只沿单条记录的时间轴前向填充，0 继承上一次非零指令。"""
    if np.any(commands[:, 0] == 0) or not np.isin(commands, [-1, 0, 1]).all():
        raise ValueError("模式指令无效")
    index = np.where(commands != 0, np.arange(commands.shape[1]), 0)
    return np.take_along_axis(commands, np.maximum.accumulate(index, axis=1), axis=1)


def scan_lags(x, y, max_lag=32):
    """按模式回归真实油温的相邻差分，寻找滞后负荷系数的正峰。只在训练集调用。"""
    mode = mode_state(x[:, :, 4])
    # 无放回抽取一部分训练位置，降低设计矩阵内存。差分不会跨样本。
    positions = np.random.default_rng(180).choice(
        len(x) * (HORIZON-1), min(200000, len(x) * (HORIZON-1)), replace=False)
    row, hour = np.divmod(positions, HORIZON-1)
    hour += START + 1
    profile = []
    for sign in (-1, 1):
        mask = mode[row, hour] == sign
        i, t = row[mask], hour[mask]
        a, b, c, d, _, f = x[i, t].astype(np.float64).T
        previous = x[i[:, None], t[:, None] - np.arange(1, max_lag+1), 0]
        design = np.column_stack((np.ones(len(i)), a*a, a, b, c, d, f,
                                  np.tanh(a), np.tanh(previous.astype(np.float64))))
        target = y[i, t-START] - y[i, t-START-1]
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        profile.append(beta[-max_lag:])
    delays = (np.argmax(profile, axis=1) + 1).tolist()
    return delays, np.asarray(profile)


def integrate(target, rate, initial):
    """每行各自从初值出发，按时间顺序向目标值靠近。"""
    state = np.empty_like(target)
    last = initial
    for t in range(target.shape[1]):
        step = rate if np.isscalar(rate) else rate[:, t]
        last = last + step * (target[:, t] - last)
        state[:, t] = last
    return state


@dataclass
class Plans:
    a: np.ndarray  # 负荷
    b: np.ndarray  # 冷却
    c: np.ndarray  # 扰动
    d: np.ndarray  # 环境温度预报
    m: np.ndarray  # 生效模式
    f: np.ndarray  # 辅助热负荷
    delayed: np.ndarray
    heat: np.ndarray
    aux: np.ndarray

    @classmethod
    def from_array(cls, x, delays):
        if x.ndim != 3 or x.shape[1:] != (168, 6) or not np.isfinite(x).all():
            raise ValueError("输入应为有限数值数组 (n, 168, 6)")
        a, b, c, d, command, f = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=float)
        m = mode_state(command)
        heat = np.tanh(a)
        offset = np.where(m < 0, delays[0], delays[1])
        # 序列左侧没有更早记录，使用首个已知负荷作为边界，禁止负下标回绕。
        index = np.maximum(np.arange(168) - offset, 0)
        delayed = np.take_along_axis(heat, index, axis=1)
        return cls(a, b, c, d, m, f, delayed, heat, np.tanh(f))

    def forward(self, p, training=False):
        """先跑满 168 步，再交给调用方取后 96 步。此函数没有油温标签输入。"""
        a, b, c, d, m, f = self.a, self.b, self.c, self.d, self.m, self.f
        gate = np.tanh(p[2]*b + p[3]*m)
        rate = p[0] + p[1]*gate
        load = np.tanh(a + p[14]*c)
        slow_a = integrate(self.heat, p[13], 0.)
        slow_f = integrate(self.aux, p[13], 0.)
        target = (p[4] + p[5]*load + p[6]*a*a + p[7]*d + p[8]*m + p[9]*f
                  + p[10]*self.delayed + p[11]*slow_a + p[12]*slow_f)
        temp = integrate(target, rate, p[4])
        if training:
            return temp, rate, gate, target, load, slow_a, slow_f
        return temp[:, START:]


def predict(x, model):
    """可单条或分批运行。不同样本之间不共享任何输入统计量或中间状态。"""
    p = np.array([model["parameters"][key] for key in KEYS], dtype=float)
    return Plans.from_array(x, model["delays"]).forward(p)


def _normal_equations(plans, y, p):
    """相邻残差白化后的最小二乘。用解析导数累积高斯–牛顿正规方程。"""
    temp, rate, gate, target, load, ha, hf = plans.forward(p, training=True)
    # y 只用于比较预测和目标。每条记录有 95 对相邻误差，互不拼接。
    err = y - temp[:, START:]
    tail = np.s_[:, START+1:]
    g = rate[tail]
    innovation = err[:, 1:] - (1-g) * err[:, :-1]
    # 对白化残差求负导数，递推中上一时刻的预测导数会相消。
    gap = target[tail] - temp[:, START:-1] - err[:, :-1]
    gate_grad = gap * p[1] * (1 - gate[tail]**2)
    a, b, c, d, m, f = (v[tail] for v in (plans.a, plans.b, plans.c, plans.d, plans.m, plans.f))
    # h_t=(1-k)h_{t-1}+k z_t，对 k 求导后也是一次递推。
    source = p[11]*plans.heat + p[12]*plans.aux
    source[:, 1:] -= p[11]*ha[:, :-1] + p[12]*hf[:, :-1]
    memory_grad = integrate(source, p[13], 0.)[tail] / p[13]
    jac = np.stack([gap, gap*gate[tail], gate_grad*b, gate_grad*m,
                    g, g*load[tail], g*a*a, g*d, g*m, g*f, g*plans.delayed[tail],
                    g*ha[tail], g*hf[tail], g*memory_grad, g*p[5]*(1-load[tail]**2)*c])
    jac = jac.reshape(len(p), -1)
    return jac @ jac.T, jac @ innovation.ravel(), np.sum(innovation**2)


def fit(x, y, delays, variant="full", batch=1024):
    """从粗略初值估计参数。消融模型去掉相应项后重新拟合其余参数。"""
    if y.shape != (len(x), HORIZON) or not np.isfinite(y).all():
        raise ValueError("训练目标应为有限数值数组 (n, 96)")
    p = np.array([.15, .08, .8, -.15, 36., 5., 1., 1., 4., 1.,
                  2., 8., 8., .015, .3])
    frozen = {"full": [], "no_memory": [11, 12, 13], "no_delay": [10]}[variant]
    if variant == "no_memory":
        p[11:13] = 0.
    if variant == "no_delay":
        p[10] = 0.
    free = np.delete(np.arange(len(p)), frozen)
    max_steps = 16
    for iteration in range(max_steps):
        gram = np.zeros((len(p), len(p)))
        rhs = np.zeros_like(p)
        loss = 0.
        for first in range(0, len(x), batch):
            sl = slice(first, first+batch)
            block = Plans.from_array(x[sl], delays)
            mat, vec, sq = _normal_equations(block, y[sl], p)
            gram += mat
            rhs += vec
            loss += sq
        change = np.linalg.solve(gram[np.ix_(free, free)], rhs[free])
        if np.max(np.abs(change)) < 1e-7 or iteration == max_steps-1:
            break
        p[free] += change
        if not (0 < p[13] < 1 and abs(p[1]) < p[0] < 1-abs(p[1])):
            raise ArithmeticError("拟合超出递推稳定区间")
    return {"variant": variant, "delays": delays, "parameters": dict(zip(KEYS, p.tolist())),
            "iterations": iteration + 1, "innovation_rms": float(np.sqrt(loss / (len(x)*95)))}
