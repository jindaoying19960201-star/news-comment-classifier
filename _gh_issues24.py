# -*- coding: utf-8 -*-
import json, subprocess, urllib.request

TOKEN = subprocess.check_output(
    'printf "protocol=https\\nhost=github.com\\n\\n" | git credential fill',
    shell=True, text=True
)
TOKEN = [l[9:] for l in TOKEN.splitlines() if l.startswith("password=")][0]
API = "https://api.github.com/repos/jindaoying19960201-star/news-comment-classifier"

def req(method, path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body else None
    r = urllib.request.Request(
        API + path, data=data, method=method,
        headers={"Authorization": "Bearer " + TOKEN,
                 "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))

issues = [
    ("三档阶梯对照与指标口径核对（防「准确率假象」）",
     "## 背景\n最笨基线（全猜多数类「有价值」）在锁死测试集上准确率 0.8273，但 24 条「无价值」一条没抓到，Macro-F1 仅 0.4528。若只报准确率会造成误读。\n\n## 本 Issue 要办的事\n1. 在 `MODEL_CARD.md` 第 3 节补一张三档对照的「分子/分母核对表」，把 Precision、Recall 的每一个分子分母逐一对应到混淆矩阵条数；\n2. 在 `README.md` 核心结果速览处补一句常见误读提醒：最笨基线准确率不是主模型成绩，评价以 Macro-F1 与混淆矩阵为准；\n3. 核对阈值 0.890 的业务代价说明（漏报代价高于误报，宁可保留 14 条误报也要守住 109/115 正例召回）。\n\n## 验收\n所有数字与 `评测结果.json`、`run_eval.py` 输出一致，无口径漂移。\n\n## 关联 PR\nPR-B：新建分支 `docs/metric-denominator-check`，改动 `MODEL_CARD.md` 与 `README.md`，描述中写 `Closes #2`。",
     ["evaluation", "metrics"]),
    ("20 条纯人工 vs 模型辅助盲测实测与凭证归档",
     "## 背景\n作业要求从测试集抽 20 条匿名样本，先纯人工独立判断并记录耗时与结果，再看模型建议重判，对比准确率与耗时变化，找出至少 1 例盲信偏差或人工纠偏，并保留原始时间戳凭证。\n\n## 最省事做法（约 10 分钟）\n双击打开 `盲测计时打分器.html`，按真实感觉点 20 下按钮即可：工具自动记录每条真实系统时间戳与耗时、自动校验「先纯人工后模型辅助」的顺序、自动导出 `盲测表A_已填.csv` / `盲测表B_已填.csv`、自动计算两组准确率与耗时，并生成可直接粘贴进 `MODEL_CARD.md` 第 5 节的结论段。点「打印/保存完整凭证」截图或打印成 PDF，存入 `evidence/`。\n\n## 本 Issue 要办的事\n1. 完成 20 条盲测并归档原始时间戳凭证；\n2. 至少找 1 例「盲信偏差」或「人工纠偏」样本，写明匿名 ID 与原因；\n3. 把实测结果回填 `MODEL_CARD.md` 第 5 节，勾选 `REFORMS精简自查清单.md` 第 8、10 项。\n\n## 验收\n表 A 与表 B 匿名 ID 顺序一致；凭证原始时间戳早于表 B 打分时间；无事后补编。",
     ["human-eval", "evidence"])
]

st, existing = req("GET", "/issues?state=all")
titles = {x["title"] for x in existing}
for title, body, labels in issues:
    if title in titles:
        print("已存在:", title)
        continue
    payload = {"title": title, "body": body, "labels": labels}
    st, it = req("POST", "/issues", payload)
    if st == 201:
        # 邀请尚未接受时 assignee 可能失败，单独补一次
        st2, _ = req("PATCH", "/issues/%d" % it["number"], {"assignees": ["sky56740"]})
        print("已创建 #%d %s | assignee:%s" % (it["number"], it["html_url"], "OK" if st2 == 200 else "待接受邀请后指派"))
    else:
        print("创建失败", st, it)
