# -*- coding: utf-8 -*-
"""
电影评论两层分类器（AI 影评筛选原型）
======================================
任务（对应课程《大数据与人工智能》第16周）：
  给定一条电影评论，先做情绪分析（正面 / 负面，二分类），再判断参考价值
  （有价值 / 无价值），并支持与大模型输出对比。

两层标签：
  第一层 情感标签：正面 / 负面（二分类）
  第二层 价值标签：有价值 / 无价值

技术路线（经典机器学习，可解释、可复现）：
  - 特征：TF-IDF + 字符级 n-gram(1~2)
  - 模型：逻辑回归（主）+ 朴素贝叶斯（对照）
  - 流程：加载 -> 训练/测试拆分 -> 训练 -> 评估 -> 抽样回查 -> 导出清单 -> 抽检

运行：python 两层分类器.py
依赖：pip install scikit-learn pandas numpy
"""

import os
import re
import json
import random
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============ 1. 数据加载 ============
def load_data(path="评论数据.csv"):
    """读取 CSV，需含列：编号,来源,原文定位,采集时间,脱敏后评论,情感标签,价值标签"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


# ============ 2. 文本预处理 ============
def clean_text(text):
    text = re.sub(r"\s+", "", str(text))
    return text


# ============ 3. 特征工程 ============
def build_features(train_texts, test_texts):
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 2),
        max_features=5000,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


# ============ 4. 训练单层分类器 ============
def train_model(X_train, X_test, y_train, y_test, model_name="逻辑回归"):
    if model_name == "逻辑回归":
        # class_weight='balanced' 让模型对少数类(如"无价值")更敏感，避免全判多数类
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
    else:
        model = MultinomialNB()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    return model, pred, acc


# ============ 5. 两层分类主流程 ============
def run_two_layer(df, feature_col="脱敏后评论"):
    print("=" * 62)
    print("电影评论两层分类器")
    print("=" * 62)

    texts = [clean_text(t) for t in df[feature_col]]

    # ---- 第一层：情感 ----
    y_emo = df["情感标签"].tolist()
    print(f"\n【第一层 · 情感分析】共 {len(texts)} 条")
    print(f"  标签分布: {pd.Series(y_emo).value_counts().to_dict()}")

    X_tr, X_te, y_tr, y_te, _ = split(texts, y_emo)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=5000)
    Xtr = vec.fit_transform(X_tr)
    Xte = vec.transform(X_te)

    lr_emo, lr_emo_pred, lr_emo_acc = train_model(Xtr, Xte, y_tr, y_te, "逻辑回归")
    nb_emo, nb_emo_pred, nb_emo_acc = train_model(Xtr, Xte, y_tr, y_te, "朴素贝叶斯")
    print(f"\n  逻辑回归 准确率: {lr_emo_acc:.2%}")
    print(f"  朴素贝叶斯 准确率: {nb_emo_acc:.2%}")
    print("  分类报告(逻辑回归):")
    print(classification_report(y_te, lr_emo_pred, zero_division=0))

    # ---- 第二层：价值 ----
    y_val = df["价值标签"].tolist()
    print(f"\n【第二层 · 参考价值】共 {len(texts)} 条")
    print(f"  标签分布: {pd.Series(y_val).value_counts().to_dict()}")

    X_tr2, X_te2, y_tr2, y_te2, _ = split(texts, y_val)
    vec2 = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=5000)
    Xtr2 = vec2.fit_transform(X_tr2)
    Xte2 = vec2.transform(X_te2)

    lr_val, lr_val_pred, lr_val_acc = train_model(Xtr2, Xte2, y_tr2, y_te2, "逻辑回归")
    nb_val, nb_val_pred, nb_val_acc = train_model(Xtr2, Xte2, y_tr2, y_te2, "朴素贝叶斯")
    print(f"\n  逻辑回归 准确率: {lr_val_acc:.2%}")
    print(f"  朴素贝叶斯 准确率: {nb_val_acc:.2%}")
    print("  分类报告(逻辑回归):")
    print(classification_report(y_te2, lr_val_pred, zero_division=0))

    return {
        "emo": {"model": lr_emo, "vec": vec, "acc": lr_emo_acc,
                "labels": sorted(set(y_emo))},
        "val": {"model": lr_val, "vec": vec2, "acc": lr_val_acc,
                "labels": sorted(set(y_val))},
    }


def split(texts, labels):
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    return X_tr, X_te, y_tr, y_te, None


# ============ 6. 单条预测 ============
def predict_one(models, text):
    """对单条评论输出两层判断"""
    clean = clean_text(text)
    emo = models["emo"]
    val = models["val"]

    ev = emo["vec"].transform([clean])
    emo_pred = emo["model"].predict(ev)[0]
    emo_proba = emo["model"].predict_proba(ev)[0]

    vv = val["vec"].transform([clean])
    val_pred = val["model"].predict(vv)[0]
    val_proba = val["model"].predict_proba(vv)[0]

    return {
        "情感": emo_pred,
        "情感置信度": round(float(max(emo_proba)), 4),
        "价值": val_pred,
        "价值置信度": round(float(max(val_proba)), 4),
    }


# ============ 7. 抽样回查（按稳定编号） ============
def sample_and_review(df, models, n=10, seed=42):
    """按指定随机种子抽样 n 条，逐条输出判断，供人工回查"""
    print(f"\n{'=' * 62}")
    print(f"抽样回查（随机种子 {seed}，抽 {n} 条）")
    print("=" * 62)
    rng = random.Random(seed)
    idx = rng.sample(range(len(df)), min(n, len(df)))
    rows = []
    for i in idx:
        row = df.iloc[i]
        pred = predict_one(models, row["脱敏后评论"])
        rows.append({
            "编号": row["编号"],
            "评论": row["脱敏后评论"][:30],
            "真实情感": row["情感标签"],
            "预测情感": pred["情感"],
            "真实价值": row["价值标签"],
            "预测价值": pred["价值"],
        })
    return pd.DataFrame(rows)


# ============ 8. 导出清单 ============
def export_list(df, models, out_path="分类结果清单.csv"):
    """把整份数据的预测结果导出为清单"""
    records = []
    for _, row in df.iterrows():
        pred = predict_one(models, row["脱敏后评论"])
        records.append({
            "编号": row["编号"],
            "来源": row["来源"],
            "原文定位": row["原文定位"],
            "采集时间": row["采集时间"],
            "评论": row["脱敏后评论"],
            "情感标签(真实)": row["情感标签"],
            "情感标签(预测)": pred["情感"],
            "价值标签(真实)": row["价值标签"],
            "价值标签(预测)": pred["价值"],
        })
    out = pd.DataFrame(records)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n已导出分类结果清单 -> {out_path}（共 {len(out)} 条）")
    return out


# ============ 9. 大模型对比记录（占位框架） ============
def compare_with_llm(df, models, llm_results_file="大模型结果.json"):
    """
    与通用大模型对比：读取大模型对同一批评论的判断结果(JSON)，
    与本地分类器对比，输出一致率、误选、漏选。
    llm_results_file 格式：{"编号": {"情感":..., "价值":...}, ...}
    """
    if not os.path.exists(llm_results_file):
        print(f"\n[提示] 未找到大模型结果文件 {llm_results_file}，跳过对比。")
        print("       请先用通用大模型对同一批评论输出判断，存为上述 JSON 后重跑。")
        return None

    with open(llm_results_file, "r", encoding="utf-8") as f:
        llm = json.load(f)

    agree_emo = agree_val = 0
    miss = []   # 漏判：模型判"无价值"但真实/大模型判"有价值"
    wrong = []  # 误判：模型判"有价值"但真实是"无价值"
    n = 0
    for _, row in df.iterrows():
        bid = row["编号"]
        if bid not in llm:
            continue
        n += 1
        pred = predict_one(models, row["脱敏后评论"])
        if pred["情感"] == llm[bid]["情感"]:
            agree_emo += 1
        if pred["价值"] == llm[bid]["价值"]:
            agree_val += 1
        # 漏判/误判（以价值标签为准，可自行调整基准）
        if llm[bid]["价值"] == "有价值" and pred["价值"] != "有价值":
            miss.append(bid)
        if llm[bid]["价值"] == "无价值" and pred["价值"] == "有价值":
            wrong.append(bid)

    print(f"\n{'=' * 62}")
    print("与大模型对比结果")
    print("=" * 62)
    print(f"  对比样本数: {n}")
    print(f"  情感一致率: {agree_emo/n:.2%}")
    print(f"  价值一致率: {agree_val/n:.2%}")
    print(f"  漏判(应有价值却漏): {len(miss)} 条 -> {miss[:10]}")
    print(f"  误判(无价值却判有价值): {len(wrong)} 条 -> {wrong[:10]}")
    return {"一致率_情感": agree_emo/n, "一致率_价值": agree_val/n,
            "漏判": miss, "误判": wrong}


# ============ 10. 主流程 ============
def main():
    data_file = "评论数据.csv"
    if not os.path.exists(data_file):
        print(f"[提示] 未找到 {data_file}，请先按《评论采集与脱敏指南》采集数据并导出为此文件。")
        print("       列格式：编号,来源,原文定位,采集时间,脱敏后评论,情感标签,价值标签")
        return

    df = load_data(data_file)
    models = run_two_layer(df)

    # 抽样回查
    sample_df = sample_and_review(df, models, n=10, seed=42)
    print(sample_df.to_string(index=False))

    # 导出清单
    export_list(df, models)

    # 大模型对比
    compare_with_llm(df, models)


if __name__ == "__main__":
    main()
