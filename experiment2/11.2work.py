# -*- coding: utf-8 -*-
"""
Titanic KNN + 手写 NumPy 神经网络实验
运行后自动生成：
1. 实验报告.docx
2. knn_results.csv
3. ann_results.csv
4. cleaning_report.csv
5. knn_accuracy.png
6. ann_loss_curves.png
7. reproducibility.txt
"""

import os
import sys
import time
import json
import random
import platform
import warnings
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

# =========================
# 0. 全局设置
# =========================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

TRAIN_PATH = "E:/11.2/titanic_student_train_polluted.csv"
TEST_PATH = "E:/11.2/titanic_student_test_polluted.csv"
GT_PATH = "E:/11.2/titanic_teacher_test_ground_truth.csv"

OUT_DIR = Path("titanic_experiment_outputs")
OUT_DIR.mkdir(exist_ok=True)

DOCX_PATH = OUT_DIR / "实验报告.docx"
KNN_CSV = OUT_DIR / "knn_results.csv"
ANN_CSV = OUT_DIR / "ann_results.csv"
CLEAN_CSV = OUT_DIR / "cleaning_report.csv"
KNN_FIG = OUT_DIR / "knn_accuracy.png"
LOSS_FIG = OUT_DIR / "ann_loss_curves.png"
REPRO_TXT = OUT_DIR / "reproducibility.txt"

# =========================
# 1. 读取数据
# =========================
def load_data():
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    truth = pd.read_csv(GT_PATH, encoding="utf-8-sig")
    return train, test, truth


# =========================
# 2. 数据清洗
# =========================
def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def norm_pclass(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    mp = {
        "first": 1, "1": 1, "1.0": 1,
        "second": 2, "2": 2, "2.0": 2,
        "third": 3, "3": 3, "3.0": 3,
    }
    if s in mp:
        return mp[s]
    try:
        f = float(s)
        if f in (1.0, 2.0, 3.0):
            return int(f)
    except Exception:
        pass
    return np.nan


def norm_sex(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in {"male", "m", "man"}:
        return "male"
    if s in {"female", "f", "woman"}:
        return "female"
    return np.nan


def norm_embarked(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in {"s", "southampton"}:
        return "S"
    if s in {"c", "cherbourg"}:
        return "C"
    if s in {"q", "queenstown"}:
        return "Q"
    if s and s[0] in {"s", "c", "q"}:
        return s[0].upper()
    return np.nan


def clean_raw(df):
    """
    将明显污染值转为 NaN，并统一类别写法。
    规则：
    - Pclass：First/Second/Third 转 1/2/3；0、4 等非法值转 NaN。
    - Sex：大小写、空格、M/F/man/woman 统一为 male/female；其他转 NaN。
    - Age：<0 或 >100 视为污染转 NaN；0.42、0.67 等婴儿年龄保留。
    - Fare：<0 或 >=9999 视为污染转 NaN；0 票价保留。
    - SibSp：<0 或 >8 转 NaN；Parch：<0 或 >6 转 NaN。
    - Cabin：空、UNKNOWN 等转 NaN；提取 Deck 首字母，非法/缺失记 U。
    - Embarked：大小写、全称、空格统一为 S/C/Q；其他转 NaN。
    """
    df = df.copy()

    df["Pclass"] = df["Pclass"].apply(norm_pclass)
    df["Sex"] = df["Sex"].apply(norm_sex)

    df["Age"] = to_num(df["Age"])
    df.loc[(df["Age"] < 0) | (df["Age"] > 100), "Age"] = np.nan

    df["SibSp"] = to_num(df["SibSp"])
    df.loc[(df["SibSp"] < 0) | (df["SibSp"] > 8), "SibSp"] = np.nan

    df["Parch"] = to_num(df["Parch"])
    df.loc[(df["Parch"] < 0) | (df["Parch"] > 6), "Parch"] = np.nan

    df["Fare"] = to_num(df["Fare"])
    df.loc[(df["Fare"] < 0) | (df["Fare"] >= 9999), "Fare"] = np.nan

    if "Cabin" in df.columns:
        df["Cabin"] = df["Cabin"].astype(str).str.strip()
        df.loc[df["Cabin"].isin(["", "nan", "None", "UNKNOWN", "Unknown"]), "Cabin"] = np.nan
    else:
        df["Cabin"] = np.nan

    def get_deck(x):
        if pd.isna(x):
            return "U"
        c = str(x).strip()
        if c == "":
            return "U"
        first = c[0].upper()
        if first in list("ABCDEFGT"):
            return first
        return "U"

    df["Deck"] = df["Cabin"].apply(get_deck)
    df["Embarked"] = df["Embarked"].apply(norm_embarked)

    return df


def fit_imputer(clean_train):
    """
    只在训练集上拟合缺失值填补规则，避免测试集信息泄漏。
    """
    imp = {}

    for col, default in [("Embarked", "S"), ("Pclass", 3), ("Sex", "male")]:
        mode = clean_train[col].mode(dropna=True)
        imp[col + "_mode"] = mode.iloc[0] if len(mode) > 0 else default

    age_med = clean_train.groupby(["Pclass", "Sex"])["Age"].median()
    imp["age_by_pclass_sex"] = {
        k: (v if pd.notna(v) else np.nan) for k, v in age_med.to_dict().items()
    }
    imp["age_median"] = clean_train["Age"].median()

    for col in ["Fare", "SibSp", "Parch"]:
        med = clean_train.groupby("Pclass")[col].median()
        imp[col + "_by_pclass"] = {k: v for k, v in med.to_dict().items()}
        imp[col + "_median"] = clean_train[col].median()

    return imp


def impute_clean(df, imp):
    df = df.copy()

    for col in ["Embarked", "Pclass", "Sex"]:
        df[col] = df[col].fillna(imp[col + "_mode"])

    def fill_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        v = imp["age_by_pclass_sex"].get((row["Pclass"], row["Sex"]), np.nan)
        if pd.isna(v):
            v = imp["age_median"]
        return v

    df["Age"] = df.apply(fill_age, axis=1)

    for col in ["Fare", "SibSp", "Parch"]:
        def fill_val(row, col=col):
            if pd.notna(row[col]):
                return row[col]
            v = imp[col + "_by_pclass"].get(row["Pclass"], np.nan)
            if pd.isna(v):
                v = imp[col + "_median"]
            return v

        df[col] = df.apply(fill_val, axis=1)

    df["Pclass"] = df["Pclass"].astype(int)
    return df


# =========================
# 3. 特征工程
# =========================
PCLASS_CATS = [1, 2, 3]
EMBARKED_CATS = ["C", "Q", "S"]
DECK_CATS = ["A", "B", "C", "D", "E", "F", "G", "T", "U"]


def build_features(df):
    X = pd.DataFrame(index=df.index)

    X["Age"] = df["Age"].astype(float)
    X["Fare"] = df["Fare"].astype(float)
    X["SibSp"] = df["SibSp"].astype(float)
    X["Parch"] = df["Parch"].astype(float)
    X["FamilySize"] = (df["SibSp"] + df["Parch"] + 1).astype(float)
    X["IsAlone"] = (X["FamilySize"] == 1).astype(float)
    X["Sex_male"] = (df["Sex"] == "male").astype(float)
    X["HasCabin"] = df["Cabin"].notna().astype(float)

    for c in PCLASS_CATS:
        X[f"Pclass_{c}"] = (df["Pclass"] == c).astype(float)

    for e in EMBARKED_CATS:
        X[f"Embarked_{e}"] = (df["Embarked"] == e).astype(float)

    for d in DECK_CATS:
        X[f"Deck_{d}"] = (df["Deck"] == d).astype(float)

    return X


def make_cleaning_report(raw_df, clean_before_impute, final_df):
    cols = [c for c in raw_df.columns if c != "Survived"]
    if "Deck" not in cols:
        cols.append("Deck")

    rows = []
    for c in cols:
        rows.append({
            "列": c,
            "原始缺失数": int(raw_df[c].isna().sum()) if c in raw_df.columns else None,
            "清洗后填补前缺失数": int(clean_before_impute[c].isna().sum()) if c in clean_before_impute.columns else None,
            "最终缺失数": int(final_df[c].isna().sum()) if c in final_df.columns else None,
            "原始类别/唯一值数": int(raw_df[c].dropna().nunique()) if c in raw_df.columns else None,
            "清洗后类别/唯一值数": int(clean_before_impute[c].dropna().nunique()) if c in clean_before_impute.columns else None,
        })

    return pd.DataFrame(rows)


# =========================
# 4. KNN 实验
# =========================
def run_knn(X_train, y_train, X_test, y_test):
    results = []
    for k in [3, 5, 7, 11]:
        model = KNeighborsClassifier(
            n_neighbors=k,
            weights="uniform",
            metric="minkowski",
            p=2,
            n_jobs=1,
        )

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = model.predict(X_test)
        predict_time = time.perf_counter() - t0

        acc = accuracy_score(y_test, pred)
        results.append({
            "k": k,
            "fit_time_sec": fit_time,
            "predict_time_sec": predict_time,
            "accuracy": acc,
        })

    df = pd.DataFrame(results)
    df.to_csv(KNN_CSV, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(6, 4))
    plt.plot(df["k"], df["accuracy"], marker="o")
    plt.xlabel("k")
    plt.ylabel("Test Accuracy")
    plt.title("KNN Accuracy for Different k")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(KNN_FIG, dpi=200, bbox_inches="tight")
    plt.close()

    best = df.sort_values(["accuracy", "predict_time_sec"], ascending=[False, True]).iloc[0]
    return df, best


# =========================
# 5. 手写 NumPy 神经网络
# =========================
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def init_params(n_in, hidden1=16, hidden2=8, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    params = {
        "W1": rng.normal(0, np.sqrt(2.0 / n_in), (n_in, hidden1)),
        "b1": np.zeros((1, hidden1)),
        "W2": rng.normal(0, np.sqrt(2.0 / hidden1), (hidden1, hidden2)),
        "b2": np.zeros((1, hidden2)),
        "W3": rng.normal(0, np.sqrt(1.0 / hidden2), (hidden2, 1)),
        "b3": np.zeros((1, 1)),
    }
    return params


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = relu(Z1)

    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = relu(Z2)

    Z3 = A2 @ params["W3"] + params["b3"]
    yhat = sigmoid(Z3)

    cache = {
        "Z1": Z1, "A1": A1,
        "Z2": Z2, "A2": A2,
        "Z3": Z3, "yhat": yhat,
    }
    return yhat, cache


def compute_loss(y, yhat):
    eps = 1e-12
    yhat = np.clip(yhat, eps, 1.0 - eps)
    return -np.mean(y * np.log(yhat) + (1.0 - y) * np.log(1.0 - yhat))


def backward(params, cache, X, y):
    m = X.shape[0]
    Z1, A1 = cache["Z1"], cache["A1"]
    Z2, A2 = cache["Z2"], cache["A2"]
    yhat = cache["yhat"]

    dZ3 = (yhat - y) / m
    dW3 = A2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dA2 = dZ3 @ params["W3"].T
    dZ2 = dA2 * (Z2 > 0)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return {
        "W1": dW1, "b1": db1,
        "W2": dW2, "b2": db2,
        "W3": dW3, "b3": db3,
    }


def train_ann(X, y, lr, epochs=1000, seed=RANDOM_SEED):
    params = init_params(X.shape[1], hidden1=16, hidden2=8, seed=seed)
    losses = []

    for ep in range(epochs):
        yhat, cache = forward(params, X)
        loss = compute_loss(y, yhat)
        losses.append(loss)

        if not np.isfinite(loss):
            break

        grads = backward(params, cache, X, y)

        for key in params.keys():
            params[key] -= lr * grads[key]

    yhat_final, _ = forward(params, X)
    final_loss = compute_loss(y, yhat_final)
    return params, np.array(losses, dtype=float), final_loss


def predict_ann(params, X):
    yhat, _ = forward(params, X)
    yhat = yhat.ravel()
    pred = (yhat >= 0.5).astype(int)
    return pred, yhat


def run_ann(X_train, y_train, X_test, y_test):
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    results = []
    loss_hist = {}

    for lr in learning_rates:
        params, losses, final_loss = train_ann(
            X_train, y_train, lr=lr, epochs=1000, seed=RANDOM_SEED
        )

        t0 = time.perf_counter()
        pred, _ = predict_ann(params, X_test)
        predict_time = time.perf_counter() - t0

        acc = accuracy_score(y_test, pred)

        results.append({
            "learning_rate": lr,
            "test_accuracy": acc,
            "final_train_loss": final_loss,
            "recorded_epochs": len(losses),
            "predict_time_sec": predict_time,
        })
        loss_hist[lr] = losses

    df = pd.DataFrame(results)
    df.to_csv(ANN_CSV, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(7, 5))
    for lr in learning_rates:
        arr = np.array(loss_hist[lr], dtype=float)
        arr_plot = np.clip(arr, 1e-8, 1e3)
        x = np.arange(1, len(arr_plot) + 1)
        plt.semilogy(x, arr_plot, label=f"lr={lr}")

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss (log scale, clipped)")
    plt.title("Training Loss Curves under Different Learning Rates")
    plt.ylim(1e-8, 1e3)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_FIG, dpi=200, bbox_inches="tight")
    plt.close()

    best = df.sort_values("test_accuracy", ascending=False).iloc[0]
    return df, best, loss_hist


# =========================
# 6. Word 报告生成
# =========================
def add_table_from_df(doc, df, caption, max_rows=None):
    doc.add_paragraph(caption)
    show_df = df if max_rows is None else df.head(max_rows)

    table = doc.add_table(rows=1, cols=len(show_df.columns))
    table.style = "Table Grid"

    hdr = table.rows[0].cells
    for i, c in enumerate(show_df.columns):
        hdr[i].text = str(c)

    for _, row in show_df.iterrows():
        cells = table.add_row().cells
        for i, c in enumerate(show_df.columns):
            val = row[c]
            if isinstance(val, float):
                val = f"{val:.6f}"
            cells[i].text = str(val)

    doc.add_paragraph("")


def add_code_appendix(doc):
    try:
        code_path = Path(__file__).resolve()
        code = code_path.read_text(encoding="utf-8")
    except Exception:
        code = "请在 .py 脚本文件中运行本程序，以自动附上完整核心脚本。"

    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = "Courier New"
    run.font.size = Pt(7)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def get_version(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "not installed"


def build_docx(
    cleaning_report,
    final_features,
    knn_df,
    best_knn,
    ann_df,
    best_ann,
    better_model,
):
    doc = Document()

    title = doc.add_heading("Titanic 数据 KNN 与手写神经网络实验报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(
        "本报告基于已提供的 train/test 污染数据完成。所有缺失值填补、标准化均只在训练集上拟合，"
        "再应用到测试集。KNN 使用 sklearn 的 KNeighborsClassifier；神经网络未调用 MLPClassifier，"
        "使用 NumPy 自行实现前向传播、反向传播、Sigmoid 输出与交叉熵损失。"
    )

    # 1 数据处理
    doc.add_heading("1 数据处理与特征工程", level=1)

    doc.add_heading("1.1 污染识别与清洗规则", level=2)
    rules = [
        "Pclass：将 First/Second/Third 映射为 1/2/3；0、4 等非法等级转缺失。",
        "Sex：去除空格并统一小写，M/male/man 统一为 male，F/female/woman 统一为 female，其他转缺失。",
        "Age：数值化；小于 0 或大于 100 视为污染转缺失；0.42、0.67 等婴儿年龄保留。",
        "Fare：数值化；负数和 9999 视为污染转缺失；0 票价保留。",
        "SibSp/Parch：SibSp<0 或 >8 转缺失；Parch<0 或 >6 转缺失。",
        "Cabin：空值、UNKNOWN 等转缺失；提取首字母作为 Deck，缺失或非法 Deck 记为 U，并构造 HasCabin。",
        "Embarked：统一大小写、去空格，Southampton/Cherbourg/Queenstown 分别映射为 S/C/Q；无法识别转缺失。",
        "缺失值填补：类别列用训练集众数；Age 用 Pclass+Sex 中位数；Fare/SibSp/Parch 用 Pclass 中位数；训练集拟合后应用到测试集。",
    ]
    for r in rules:
        doc.add_paragraph(r, style="List Bullet")

    doc.add_heading("1.2 清洗前后对照", level=2)
    add_table_from_df(doc, cleaning_report, "表1 清洗前后缺失数与类别数对照")

    doc.add_heading("1.3 最终进入模型的特征", level=2)
    doc.add_paragraph("最终特征列表：")
    doc.add_paragraph("、".join(final_features))

    doc.add_paragraph(
        "特征工程说明：FamilySize 表示家庭规模；IsAlone 表示是否独自出行；"
        "Pclass、Embarked、Deck 使用 one-hot 编码；Sex 使用二值编码；"
        "数值特征在训练集上做标准化后输入 KNN 与神经网络。"
    )

    # 2 KNN
    doc.add_heading("2 KNN 实验", level=1)
    doc.add_paragraph(
        "KNN 仅改变 k，取 k=3/5/7/11，其余参数保持一致：weights=uniform，"
        "距离为欧氏距离，n_jobs=1。预测耗时只统计算法 predict 阶段。"
    )
    add_table_from_df(doc, knn_df, "表2 不同 k 下 KNN 的预测耗时与测试准确率")

    doc.add_picture(str(KNN_FIG), width=Inches(5.8))
    doc.add_paragraph("图1 KNN 不同 k 的测试准确率变化")

    doc.add_paragraph(
        f"按“准确率优先、耗时参考”的规则，最佳 k={int(best_knn['k'])}，"
        f"测试准确率={best_knn['accuracy']:.6f}，预测耗时={best_knn['predict_time_sec']:.6f} 秒。"
    )
    doc.add_paragraph(
        "k 过小时，模型对局部噪声敏感，方差较大，容易过拟合；"
        "k 过大时，邻域包含过多远距离样本，模型偏差增大，可能把少数类淹没，准确率下降。"
    )

    # 3 ANN
    doc.add_heading("3 神经网络实验", level=1)
    doc.add_paragraph(
        "网络结构：输入层 -> 16 个 ReLU 隐层神经元 -> 8 个 ReLU 隐层神经元 -> 1 个 Sigmoid 输出神经元。"
        "损失函数为二分类交叉熵；优化方法为全批量梯度下降；训练轮数 1000；"
        "四组学习率分别为 0.1、0.01、0.001、0.0001，初始化随机种子相同，其余设置完全一致。"
    )

    add_table_from_df(doc, ann_df, "表3 不同学习率下神经网络测试准确率与最终训练损失")

    doc.add_picture(str(LOSS_FIG), width=Inches(5.8))
    doc.add_paragraph("图2 四组学习率下训练集 loss 曲线")

    doc.add_paragraph(
        f"神经网络最佳学习率为 {best_ann['learning_rate']}，"
        f"测试准确率={best_ann['test_accuracy']:.6f}。"
    )
    doc.add_paragraph(
        "学习率过大时，参数更新步长过大，loss 曲线可能快速下降后震荡甚至发散；"
        "学习率过小时，参数更新缓慢，loss 下降平缓，相同轮数内可能欠拟合。"
    )

    # 4 结论
    doc.add_heading("4 结论", level=1)
    doc.add_paragraph(
        f"在本数据与当前清洗、特征工程、超参数设置下，KNN 最佳测试准确率为 "
        f"{best_knn['accuracy']:.6f}，神经网络最佳测试准确率为 {best_ann['test_accuracy']:.6f}。"
        f"按测试准确率优先判断，更适合本数据的模型为：{better_model}。"
    )
    doc.add_paragraph(
        "判断依据：首先比较测试集准确率；其次参考预测耗时与模型稳定性。"
        "KNN 训练简单、无需迭代，但预测时需计算距离，且对特征尺度与 k 较敏感；"
        "手写神经网络可学习非线性组合，但需要调学习率、训练轮数和网络结构，稳定性依赖超参数。"
    )

    # 附录
    doc.add_heading("附录 A 随机种子与依赖版本", level=1)
    deps = {
        "random_seed": RANDOM_SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": get_version("scikit-learn"),
        "matplotlib": matplotlib.__version__,
        "python-docx": get_version("python-docx"),
    }
    for k, v in deps.items():
        doc.add_paragraph(f"{k}: {v}")

    doc.add_heading("附录 B 核心脚本", level=1)
    add_code_appendix(doc)

    doc.save(DOCX_PATH)
    return deps


# =========================
# 7. 主流程
# =========================
def main():
    train_raw, test_raw, truth = load_data()

    # 清洗：污染值转 NaN + 类别统一
    train_clean_before = clean_raw(train_raw)
    test_clean_before = clean_raw(test_raw)

    # 只用训练集拟合填补器
    imputer = fit_imputer(train_clean_before)

    train_clean = impute_clean(train_clean_before, imputer)
    test_clean = impute_clean(test_clean_before, imputer)

    # 清洗报告
    cleaning_report = make_cleaning_report(
        raw_df=train_raw,
        clean_before_impute=train_clean_before,
        final_df=train_clean,
    )
    cleaning_report.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")

    # 特征
    X_train_df = build_features(train_clean)
    X_test_df = build_features(test_clean)
    final_features = list(X_train_df.columns)

    y_train = train_clean["Survived"].values.astype(int)
    y_test = truth.iloc[:, 0].values.astype(int)

    if len(y_test) != len(X_test_df):
        raise ValueError(f"测试集与 ground truth 行数不一致：{len(X_test_df)} vs {len(y_test)}")

    # 标准化：训练集 fit，测试集 transform
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    # KNN
    knn_df, best_knn = run_knn(X_train, y_train, X_test, y_test)

    # ANN
    y_train_ann = y_train.reshape(-1, 1).astype(float)
    ann_df, best_ann, loss_hist = run_ann(X_train, y_train_ann, X_test, y_test)

    # 结论判断
    if float(best_knn["accuracy"]) >= float(best_ann["test_accuracy"]):
        better_model = "KNN"
    else:
        better_model = "神经网络"

    # 生成 Word
    deps = build_docx(
        cleaning_report=cleaning_report,
        final_features=final_features,
        knn_df=knn_df,
        best_knn=best_knn,
        ann_df=ann_df,
        best_ann=best_ann,
        better_model=better_model,
    )

    # 可复现信息
    repro = {
        "random_seed": RANDOM_SEED,
        "train_path": TRAIN_PATH,
        "test_path": TEST_PATH,
        "ground_truth_path": GT_PATH,
        "final_features": final_features,
        "dependencies": deps,
        "outputs": {
            "docx": str(DOCX_PATH),
            "knn_csv": str(KNN_CSV),
            "ann_csv": str(ANN_CSV),
            "cleaning_csv": str(CLEAN_CSV),
            "knn_fig": str(KNN_FIG),
            "loss_fig": str(LOSS_FIG),
        },
    }
    with open(REPRO_TXT, "w", encoding="utf-8") as f:
        json.dump(repro, f, ensure_ascii=False, indent=2)

    print("实验完成。输出文件：")
    print(f"  Word 报告：{DOCX_PATH}")
    print(f"  KNN 结果：{KNN_CSV}")
    print(f"  ANN 结果：{ANN_CSV}")
    print(f"  清洗报告：{CLEAN_CSV}")
    print(f"  KNN 图：{KNN_FIG}")
    print(f"  Loss 图：{LOSS_FIG}")
    print(f"  可复现信息：{REPRO_TXT}")
    print("\nKNN 结果：")
    print(knn_df)
    print("\nANN 结果：")
    print(ann_df)


if __name__ == "__main__":
    main()