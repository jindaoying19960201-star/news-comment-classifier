# -*- coding: utf-8 -*-
"""
电影评论价值分类器 · 防泄漏评测与一键复现脚本
==============================================
运行：python run_eval.py

设计要点（对应《大数据与人工智能》作业要求）：
1. 分析单元：一行 = 1 条豆瓣公开电影短评；主任务 y = 参考价值（有价值 / 无价值）。
2. 零目标泄漏：X 只含"看到这条评论那一刻已拿得到"的信息
   （评论文本、评论长度、评分数字、标点密度等形式特征）；无点赞/转发/热度等发布后结果。
3. 防泄漏切分：按影片分组留出（同一部影片的评论绝不跨训练集与测试集）。
   - 开发集：15 部影片，用于 5 折 GroupKFold 调参与阈值选择；
   - 锁死测试集：4 部陌生影片，定稿后只评一次，绝不回头调参。
4. 同一测试集三档阶梯对照：最笨基线 / 仅上下文基线 / 上下文+文本。
5. 输出：混淆矩阵（含条数）、Precision、Recall、Macro-F1、5折均值±标准差、
   阈值取舍、分组误差审计、≥20 条错例归因、20 条匿名盲测表。
"""
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_FILE = "评论数据.csv"
POS = "有价值"   # 正例：有实质参考价值的影评（岗位要筛出的目标）
NEG = "无价值"   # 负例：纯情绪/空洞表达
OUT_DIR = "."

# ----------------------------- 数据加载 -------------------------------------
def load_data(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # 严格去重（按脱敏后正文），保留稳定编号
    seen, clean = set(), []
    for r in rows:
        t = r["脱敏后评论"].strip()
        if not t or t in seen:
            continue
        seen.add(t)
        clean.append({
            "id": r["编号"],
            "movie": r["原文定位"],
            "source": r["来源"],
            "date": r["采集时间"],
            "text": t,
            "emo": r["情感标签"],
            "val": r["价值标签"],
        })
    return clean


def split_by_movie(rows, seed=SEED):
    """按影片分组，固定种子留出 4 部陌生影片作为锁死测试集。"""
    movies = sorted({r["movie"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(movies)
    test_movies = set(movies[:4])
    dev = [r for r in rows if r["movie"] not in test_movies]
    test = [r for r in rows if r["movie"] in test_movies]
    # 防泄漏断言：开发集与锁死测试集的影片集合必须无交集
    overlap = {r["movie"] for r in dev} & {r["movie"] for r in test}
    assert not overlap, f"分组泄漏：以下影片同时出现在开发集与测试集 -> {sorted(overlap)}"
    return dev, test, sorted(test_movies)


# ----------------------------- 特征（全部发布/评论时刻已可得） ----------------
class ContextFeatures(BaseEstimator, TransformerMixin):
    """仅上下文：评论的形式/结构特征，不读取语义内容。"""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for t in X:
            n = len(t)
            digits = len(re.findall(r"\d", t))
            score_pat = 1 if re.search(r"[1-5]([.．]\d)?\s*(星|分)|五星|一星|[1-5]星", t) else 0
            punct = len(re.findall(r"[，。！？、；：,.!?;:]", t))
            exclam = t.count("！") + t.count("!")
            question = t.count("？") + t.count("?")
            eng = len(re.findall(r"[A-Za-z]", t))
            out.append([n, digits, score_pat, punct / (n + 1), exclam,
                        question, eng / (n + 1), 1 if n <= 15 else 0])
        return np.asarray(out, dtype=float)


def build_context_model():
    return Pipeline([("ctx", ContextFeatures()), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                random_state=SEED))])


def build_full_model():
    """上下文 + 文本（TF-IDF 字符 n-gram，只在训练集拟合）。"""
    return Pipeline([
        ("union", FeatureUnion([
            ("ctx", ContextFeatures()),
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 2),
                                      min_df=2, sublinear_tf=True)),
        ])),
        ("sc", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                   random_state=SEED)),
    ])


# ----------------------------- 指标 -----------------------------------------
def metrics(y_true, y_pred, y_prob=None, threshold=None):
    """以 POS='有价值' 为正例计算完整指标与混淆矩阵。"""
    yt = np.array([1 if v == POS else 0 for v in y_true])
    yp = np.array([1 if v == POS else 0 for v in y_pred])
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "cm": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "hit": f"正例 {tp}/{tp+fn} 命中；负例 {tn}/{tn+fp} 正确排除；误报 {fp} 条、漏报 {fn} 条",
    }


def predict_by_threshold(probs, threshold):
    return [POS if p >= threshold else NEG for p in probs]


# ----------------------------- 主流程 ---------------------------------------
def main():
    rows = load_data(DATA_FILE)
    dev, test, test_movies = split_by_movie(rows)
    print("=" * 70)
    print("电影评论价值分类器 · 防泄漏评测")
    print("=" * 70)
    print(f"清洗去重后总量: {len(rows)} 条 | 开发集: {len(dev)} 条 ({len({r['movie'] for r in dev})} 部影片)")
    print(f"锁死测试集: {len(test)} 条 / {len(test_movies)} 部陌生影片 -> {test_movies}")
    print(f"分组校验: 开发集∩测试集影片 = {sorted({r['movie'] for r in dev} & {r['movie'] for r in test})}（空集=无影片泄漏）")
    print(f"测试集标签分布: {dict(Counter(r['val'] for r in test))}")

    X_dev = [r["text"] for r in dev]
    y_dev = [r["val"] for r in dev]
    g_dev = [r["movie"] for r in dev]
    X_test = [r["text"] for r in test]
    y_test = [r["val"] for r in test]

    # ---- 1. 开发集 5 折 GroupKFold 稳定性 + OOF 概率选阈值 ----
    gkf = GroupKFold(n_splits=5)
    oof_prob = np.zeros(len(dev))
    fold_f1, fold_acc = [], []
    for tr, va in gkf.split(X_dev, y_dev, groups=g_dev):
        m = build_full_model()
        m.fit([X_dev[i] for i in tr], [y_dev[i] for i in tr])
        p = m.predict_proba([X_dev[i] for i in va])[:, list(m.classes_).index(POS)]
        oof_prob[va] = p
        y_bin = [1 if y_dev[i] == POS else 0 for i in va]
        p_bin = [1 if q >= 0.5 else 0 for q in p]
        fold_f1.append(f1_score(y_bin, p_bin, average="macro", zero_division=0))
        fold_acc.append(accuracy_score(y_bin, p_bin))
    # 业务代价：漏掉一条有价值影评（错过优质置顶/舆情线索）代价 > 多复核一条无价值影评
    # 选阈值规则：在 OOF 上找 Recall(有价值) >= 0.90 前提下 Precision 最高者；否则取 Macro-F1 最大者
    yt_dev_bin = np.array([1 if v == POS else 0 for v in y_dev])
    cands = np.unique(np.round(np.linspace(0.10, 0.90, 81), 3))
    best_t, best_key = 0.5, (-1, -1)
    for t in cands:
        yp = (oof_prob >= t).astype(int)
        rec = recall_score(yt_dev_bin, yp, zero_division=0)
        pre = precision_score(yt_dev_bin, yp, zero_division=0)
        mf1 = f1_score(yt_dev_bin, yp, average="macro", zero_division=0)
        key = (1, pre) if rec >= 0.90 else (0, mf1)
        if key > best_key:
            best_key, best_t = key, float(t)
    THRESHOLD = best_t

    print("\n[开发集 5 折 GroupKFold（按影片分组，阈值 0.5）]")
    print(f"  Macro-F1: {np.mean(fold_f1):.4f} ± {np.std(fold_f1):.4f} | 准确率: {np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f}")
    print(f"  OOF 选出锁死阈值: {THRESHOLD:.3f}（规则：保有价值召回≥0.90 下最大化精确率）")

    # ---- 2. 三档阶梯对照（同一锁死测试集，只评一次） ----
    # 档1：最笨基线 —— 全猜多数类（有价值）
    m_majority = metrics(y_test, [POS] * len(y_test), threshold="—")
    # 档2：仅上下文基线（形式/结构特征，阈值同开发集选出逻辑，这里固定 0.5 只用开发集拟合）
    model_ctx = build_context_model()
    model_ctx.fit(X_dev, y_dev)
    p_ctx = model_ctx.predict_proba(X_test)[:, list(model_ctx.classes_).index(POS)]
    m_ctx = metrics(y_test, predict_by_threshold(p_ctx, THRESHOLD), p_ctx, THRESHOLD)
    # 档3：上下文 + 文本
    model_full = build_full_model()
    model_full.fit(X_dev, y_dev)
    p_full = model_full.predict_proba(X_test)[:, list(model_full.classes_).index(POS)]
    m_full = metrics(y_test, predict_by_threshold(p_full, THRESHOLD), p_full, THRESHOLD)

    ladder = [
        ("最笨基线（全猜多数类「有价值」）", "无特征，仅类别先验", m_majority),
        ("仅上下文基线（形式特征）", "长度、评分数字、标点密度、感叹/问号、英文占比、短评标记", m_ctx),
        ("上下文 + 文本（主模型）", "上述形式特征 + TF-IDF 字符 1~2 gram（逻辑回归 balanced）", m_full),
    ]
    print("\n[三档阶梯对照 · 同一锁死测试集]")
    for name, feat, m in ladder:
        print(f"  {name:32s} Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
              f"R={m['recall']:.4f} Macro-F1={m['macro_f1']:.4f} | {m['hit']}")
    print(f"  混淆矩阵（主模型）: {m_full['cm']}")

    # ---- 3. 分组误差审计 ----
    # 维度A：表达风格（短评<=15字 / 长评>15字）；维度B：影片体量（热门商业片 / 其他）
    hot = {"复仇者联盟5：毁灭之日", "饥饿游戏：收获日出", "奥德赛", "悲惨世界", "生化危机：爆发夜", "坠入"}
    preds = predict_by_threshold(p_full, THRESHOLD)
    audit_rows = []
    for dim, fn in [
        ("表达风格", lambda r: "短评(≤15字)" if len(r["text"]) <= 15 else "长评(>15字)"),
        ("影片体量", lambda r: "热门/大制作" if r["movie"] in hot else "其他影片"),
    ]:
        groups = defaultdict(list)
        for r, yt, yp in zip(test, y_test, preds):
            groups[fn(r)].append((yt, yp))
        for g, items in groups.items():
            yt = np.array([1 if a == POS else 0 for a, _ in items])
            yp = np.array([1 if b == POS else 0 for _, b in items])
            tn, fp, fn_, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            # 误报率 = 无价值中被判有价值的比例；漏报率 = 有价值中被判无价值的比例
            fpr = fp / (fp + tn) if (fp + tn) else 0
            fnr = fn_ / (fn_ + tp) if (fn_ + tp) else 0
            audit_rows.append({
                "维度": dim, "子群体": g, "样本数": len(items),
                "误报率FP": round(float(fpr), 4), "漏报率FN": round(float(fnr), 4),
                "Macro-F1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
                "混淆": f"TN={tn} FP={fp} FN={fn_} TP={tp}",
            })
    print("\n[分组误差审计]")
    for a in audit_rows:
        print(" ", a)

    # ---- 4. 错例清单（误报 FP + 漏报 FN）与错因启发式初判 ----
    def guess_reason(t, kind):
        if kind == "漏报(FN)":
            if len(t) <= 12: return "短句含具体评价但词面特征弱，被判空洞"
            if re.search(r"反|其实|居然|居然|讽刺|笑死|真有你的", t): return "反讽/隐晦表达，词面未能识别实质观点"
            return "含具体观点但 TF-IDF 权重不足以压过多数类先验"
        else:
            if len(t) <= 12: return "极短句误命中评价性字眼"
            if re.search(r"好看|烂|垃圾|优秀|五星|一星", t): return "情绪词被误当作实质内容"
            return "含影片/类型名词但无具体论点，词面近似长评"

    errors = []
    for r, yt, yp, p in zip(test, y_test, preds, p_full):
        if yt == yp:
            continue
        kind = "漏报(FN)" if yt == POS else "误报(FP)"
        errors.append({"编号": r["id"], "影片": r["movie"], "评论": r["text"],
                       "真实": yt, "预测": yp, "概率_有价值": round(float(p), 3),
                       "类型": kind, "错因初判": guess_reason(r["text"], kind)})
    print(f"\n[错例统计] 误报 {sum(e['类型'].startswith('误报') for e in errors)} 条，"
          f"漏报 {sum(e['类型'].startswith('漏报') for e in errors)} 条，共 {len(errors)} 条")

    # ---- 5. 导出 20 条匿名盲测样本（从锁死测试集固定种子抽取） ----
    rng = random.Random(SEED)
    blind_src = list(zip(test, preds, p_full))
    rng.shuffle(blind_src)
    blind = blind_src[:20]
    with open("盲测表A_纯人工.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["序号", "匿名ID", "评论正文", "纯人工判断(有价值/无价值)", "判断耗时(秒)", "判断时间戳"])
        for i, (r, _, _) in enumerate(blind, 1):
            w.writerow([i, f"M{i:02d}", r["text"], "", "", ""])
    with open("盲测表B_模型辅助.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["序号", "匿名ID", "评论正文", "模型建议", "辅助后判断(有价值/无价值)",
                    "辅助后耗时(秒)", "盲信偏差/人工纠偏", "具体说明", "真实标签(盲测结束后揭晓)"])
        for i, (r, yp, p) in enumerate(blind, 1):
            w.writerow([i, f"M{i:02d}", r["text"], yp, "", "", "", "", r["val"]])
    with open("盲测答案_核对用.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["匿名ID", "原编号", "真实标签", "模型建议", "模型概率_有价值", "影片"])
        for i, (r, yp, p) in enumerate(blind, 1):
            w.writerow([f"M{i:02d}", r["id"], r["val"], yp, round(float(p), 3), r["movie"]])

    # ---- 6. 保存结构化结果，供模板卡与文档引用 ----
    summary = {
        "seed": SEED, "total": len(rows), "dev": len(dev), "test": len(test),
        "test_movies": test_movies, "threshold": THRESHOLD,
        "cv_macro_f1_mean": round(float(np.mean(fold_f1)), 4),
        "cv_macro_f1_std": round(float(np.std(fold_f1)), 4),
        "cv_acc_mean": round(float(np.mean(fold_acc)), 4),
        "cv_acc_std": round(float(np.std(fold_acc)), 4),
        "ladder": [{"name": n, "features": ft, **m} for n, ft, m in ladder],
        "audit": audit_rows, "errors": errors,
    }
    with open("评测结果.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n已导出：评测结果.json、盲测表A_纯人工.csv、盲测表B_模型辅助.csv、盲测答案_核对用.csv")


if __name__ == "__main__":
    main()
