"""运行 python3 run.py 复现实验。默认输出到本脚本旁的 results 目录。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model import HORIZON, START, fit, mode_state, predict, scan_lags

HERE = Path(__file__).resolve().parent
SEED = 2026
N_TRAIN, N_TEST, N_VALID = 13673, 3389, 2735


def save_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def load_array(data, name, shape):
    arr = np.load(data / (name + ".npy"), allow_pickle=False, mmap_mode="r")
    if arr.shape != shape:
        raise ValueError(f"{name} 的形状应为 {shape}，实际为 {arr.shape}")
    return arr


def linear_features(x):
    """线性基线使用该小时的计划，把第五列替换成实际生效的模式。"""
    v = x[:, START:, :].astype(np.float64)
    v[:, :, 4] = mode_state(x[:, :, 4])[:, START:]
    return np.column_stack((np.ones(len(x)*HORIZON), v.reshape(-1, 6)))


def metrics(y, out):
    error = out - y
    absolute = np.abs(error)
    return {"mae": float(absolute.mean()), "rmse": float(np.sqrt((error**2).mean())),
            "bias": float(error.mean()),
            "mae_blocks_24h": absolute.reshape(-1, 4, 24).mean(axis=(0, 2)).tolist(),
            "mae_by_hour": absolute.mean(axis=0).tolist()}


def validation(x, y, dest):
    order = np.random.default_rng(SEED).permutation(len(x))
    tr, va = order[:-N_VALID], order[-N_VALID:]
    tx, ty, vx, vy = x[tr], y[tr].astype(float), x[va], y[va].astype(float)
    delays, profile = scan_lags(tx, ty)
    print("训练子集识别的常规和高热模式滞后小时数", delays)
    coef = np.linalg.lstsq(linear_features(tx), ty.ravel(), rcond=None)[0]
    scores = {"linear": metrics(vy, (linear_features(vx) @ coef).reshape(vy.shape))}
    models = {}
    for variant in ("no_memory", "no_delay", "full"):
        models[variant] = fit(tx, ty, delays, variant)
        pred = predict(vx, models[variant])
        scores[variant] = metrics(vy, pred)
    for key, value in scores.items():
        print(f"{key:>10s}  MAE = {value['mae']:.6f}  RMSE = {value['rmse']:.6f}")
    # 用完整记录做有放回抽样，保留同一条记录内 96 小时的误差相关性。
    per_record = np.abs(pred - vy).mean(axis=1)
    rng = np.random.default_rng(SEED + 1)
    bootstrap = np.concatenate([rng.choice(per_record, (100, len(va))).mean(axis=1)
                                for _ in range(20)])
    mid = np.argsort(per_record)[len(va)//2]
    result = {"seed": SEED, "n_fit": len(tr), "n_validation": len(va),
              "validation_positions": int(vy.size), "delays": delays,
              "lag_profiles": profile.tolist(), "linear_coefficients": coef.tolist(),
              "models": models, "metrics": scores,
              "mae_bootstrap_95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
              "median_example": {"train_row_zero_based": int(va[mid]),
                                 "mae": float(per_record[mid]),
                                 "observed": vy[mid].tolist(), "predicted": pred[mid].tolist()}}
    save_json(dest / "validation.json", result)


def template_info(template):
    with template.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ids = [row[0] for row in reader]
    if header != ["sample_id"] + [f"y_step_{j}" for j in range(1, HORIZON+1)]:
        raise ValueError("模板表头与作业说明不符")
    if ids != list(map(str, range(N_TEST))):
        raise ValueError("模板编号不匹配")
    return header, ids


def check_csv(path, template, expected=None):
    """逐行回读 CSV，检查顺序、宽度、数值和保存精度。"""
    header, ids = template_info(template)
    n = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != header:
            raise ValueError("表头错误")
        for i, row in enumerate(reader):
            if i >= len(ids) or len(row) != len(header) or row[0] != ids[i]:
                raise ValueError(f"第 {i+2} 行的编号或列数错误")
            values = np.asarray(row[1:], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"第 {i+2} 行含非有限数值")
            if expected is not None and not np.allclose(values, expected[i], rtol=0, atol=5.01e-9):
                raise ValueError(f"第 {i+2} 行的预测值或顺序不一致")
            n += 1
    if n != len(ids):
        raise ValueError("行数错误")
    print(f"CSV 校验通过，共 {n} 行数据、{len(header)} 列、{n * HORIZON} 个预测值。")


def write_submission(data, model, dest, verify_single):
    test = load_array(data, "test_x", (N_TEST, 168, 6))
    template = data / "sample_submission.csv"
    header, ids = template_info(template)
    pred = np.empty((N_TEST, HORIZON))
    for first in range(0, N_TEST, 256):
        sl = slice(first, first + 256)
        pred[sl] = predict(test[sl], model)
    if verify_single:
        for i in range(N_TEST):
            one = predict(test[i:i+1], model)[0]
            if not np.allclose(one, pred[i], atol=1e-10, rtol=0):
                raise AssertionError(f"样本 {i} 单独预测与分批预测不一致")
        print("全部样本通过逐条独立推理检查。")
    # 编号仅在文件写入阶段用于对齐；回读合格后才替换当前运行的输出。
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for ident, row in zip(ids, pred):
            writer.writerow([ident] + [f"{v:.8f}" for v in row])
    check_csv(temporary, template, pred)
    temporary.replace(dest)
    print("预测文件已保存到", dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "data", help="解压的学生包")
    ap.add_argument("--results", type=Path, default=HERE / "results", help="模型和指标目录")
    ap.add_argument("--output", type=Path, help="预测文件，默认 results/submission.csv")
    ap.add_argument("--predict-only", action="store_true", help="读取已保存的全量模型")
    ap.add_argument("--verify-single", action="store_true", help="对 3389 个样本逐一复算")
    opts = ap.parse_args()
    opts.results.mkdir(parents=True, exist_ok=True)
    model_file = opts.results / "model.json"
    output = opts.output or opts.results / "submission.csv"
    if output.resolve() == (opts.data / "sample_submission.csv").resolve():
        raise ValueError("请勿覆盖原始模板")
    if opts.predict_only:
        final = json.loads(model_file.read_text(encoding="utf-8"))
    else:
        x = load_array(opts.data, "train_x", (N_TRAIN, 168, 6))
        y = load_array(opts.data, "train_y", (N_TRAIN, HORIZON))
        validation(x, y, opts.results)
        delays, _ = scan_lags(x, y.astype(float))
        print("全量拟合样本数", len(x), "两种模式的滞后小时数", delays)
        final = fit(x, y.astype(float), delays)
        save_json(model_file, final)
    write_submission(opts.data, final, output, opts.verify_single)


if __name__ == "__main__":
    main()
