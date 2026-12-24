# -*- coding: utf-8 -*-
"""
新闻价值分类器
================
任务：给定一段新闻线索/标题，判断其是否具有新闻价值（有价值 / 无价值）。

方法：经典机器学习监督式分类
  - 特征：TF-IDF（字符级 n-gram，1~2 字组合，中文分类无需额外分词库）
  - 模型：朴素贝叶斯（MultinomialNB）为主，逻辑回归（LogisticRegression）做对比
  - 流程：加载数据 -> 拆训练集/测试集 -> 训练 -> 评估 -> 对比 -> 示例预测

运行：python 新闻价值分类器.py
依赖：pip install scikit-learn pandas numpy
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ---------- 1. 数据加载 ----------
def load_data(path="新闻价值训练数据.csv"):
    df = pd.read_csv(path, encoding="utf-8-sig")
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    print(f"共加载 {len(texts)} 条样本")
    print(f"  有价值: {labels.count('有价值')} 条")
    print(f"  无价值: {labels.count('无价值')} 条")
    return texts, labels


# ---------- 2. 文本预处理 ----------
def clean_text(text):
    """去除空白，统一处理"""
    text = re.sub(r"\s+", "", text)
    return text


# ---------- 3. 特征工程 ----------
def build_features(train_texts, test_texts):
    """TF-IDF + 字符级 n-gram(1~2)，中文无需分词库"""
    vectorizer = TfidfVectorizer(
        analyzer="char",          # 按字符切分
        ngram_range=(1, 2),       # 单字 + 双字组合
        max_features=3000,
        min_df=1,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


# ---------- 4. 训练与评估 ----------
def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = {}

    # 朴素贝叶斯
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    results["朴素贝叶斯"] = (nb, nb_pred, accuracy_score(y_test, nb_pred))

    # 逻辑回归
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results["逻辑回归"] = (lr, lr_pred, accuracy_score(y_test, lr_pred))

    return results


# ---------- 5. 示例预测 + 解释 ----------
def explain(model, vectorizer, text, class_names):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    proba = model.predict_proba(vec)[0]
    pred_idx = np.argmax(proba)
    pred = class_names[pred_idx]
    conf = proba[pred_idx]

    # 找出对该判断贡献最大的特征词（字符 n-gram）
    feature_names = vectorizer.get_feature_names_out()
    coef = model.feature_log_prob_[pred_idx]
    row = vec.toarray()[0]
    idx = row.nonzero()[0]
    top_idx = sorted(idx, key=lambda i: coef[i], reverse=True)[:6]
    top_words = [feature_names[i] for i in top_idx]

    return pred, conf, top_words


# ---------- 主流程 ----------
def main():
    print("=" * 60)
    print("新闻价值分类器 · 训练与评估")
    print("=" * 60)

    # 1. 加载
    texts, labels = load_data()

    # 2. 预处理
    texts = [clean_text(t) for t in texts]

    # 3. 拆分训练集/测试集（8:2，随机种子保证可复现）
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"\n训练集: {len(X_train)} 条 | 测试集: {len(X_test)} 条\n")

    # 4. 特征
    Xtr, Xte, vectorizer = build_features(X_train, X_test)

    # 5. 训练 + 评估
    results = train_and_evaluate(Xtr, Xte, y_train, y_test)

    print("-" * 60)
    print("模型对比结果")
    print("-" * 60)
    for name, (model, pred, acc) in results.items():
        print(f"\n【{name}】测试集准确率: {acc:.2%}")
        print(classification_report(y_test, pred, target_names=["无价值", "有价值"], zero_division=0))
        print("混淆矩阵(行=真实, 列=预测):")
        print(confusion_matrix(y_test, pred))

    # 6. 取主模型做示例预测
    main_model = results["朴素贝叶斯"][0]
    class_names = np.array(["无价值", "有价值"])

    print("\n" + "=" * 60)
    print("示例预测（用训练好的朴素贝叶斯模型）")
    print("=" * 60)
    demo = [
        "国家发改委今日宣布新一轮稳增长政策出台",
        "某市新建跨海大桥今日正式通车",
        "小编今天下午喝了一杯奶茶感觉不错",
        "某高校团队在《自然》期刊发表重大研究成果",
    ]
    for t in demo:
        pred, conf, words = explain(main_model, vectorizer, t, class_names)
        print(f"\n文本: {t}")
        print(f"  -> 判断: {pred}（置信度 {conf:.2%}）")
        print(f"  -> 依据特征: {', '.join(words)}")


if __name__ == "__main__":
    main()
