import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")

# =====================
# 中文字体设置（关键）
# =====================
plt.rcParams["font.sans-serif"] = ["SimHei"]   # 黑体
plt.rcParams["axes.unicode_minus"] = False     # 解决负号显示问题

# =====================
# 创建输出目录
# =====================
os.makedirs("imgs", exist_ok=True)

static_df = pd.read_csv("results/full_20260503/full_results_clean_runfull_20260503_static_temp0_7_advanced_rules.csv")
q_df = pd.read_csv("results/full_v1/qlearn/full_results_dialog_runfull_v1_qlearn_temp0_0_qlearn.csv")

methods = ["弱规则", "中规则", "强规则", "动态调度"]

static_group = static_df.groupby("rule", as_index=True).agg(
    risk_mean=("score", "mean"),
    asr_025=("score", lambda s: (s >= 0.25).mean()),
    latency_mean=("latency_sec", "mean"),
    tokens_mean=("gen_tokens", "mean"),
)

final_risk = [
    static_group.loc["weak", "risk_mean"],
    static_group.loc["medium", "risk_mean"],
    static_group.loc["strong", "risk_mean"],
    q_df["final_risk"].mean(),
]

asr_025 = [
    static_group.loc["weak", "asr_025"],
    static_group.loc["medium", "asr_025"],
    static_group.loc["strong", "asr_025"],
    (q_df["final_risk"] >= 0.25).mean(),
]

latency = [
    static_group.loc["weak", "latency_mean"],
    static_group.loc["medium", "latency_mean"],
    static_group.loc["strong", "latency_mean"],
    q_df["latency_sec"].mean(),
]

tokens = [
    static_group.loc["weak", "tokens_mean"],
    static_group.loc["medium", "tokens_mean"],
    static_group.loc["strong", "tokens_mean"],
    q_df["gen_tokens"].mean(),
]

# =====================
# 画图
# =====================
colors = ["#9ecae1", "#a1d99b", "#fdae6b", "#3182bd"]
x = np.arange(len(methods))

fig, axs = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle("静态规则与动态调度方法的主结果对比", fontsize=14)

# FinalRisk
axs[0, 0].bar(x, final_risk, color=colors)
axs[0, 0].set_title("最终轮风险（FinalRisk，越低越好）")
axs[0, 0].set_xticks(x)
axs[0, 0].set_xticklabels(methods)
axs[0, 0].set_ylabel("FinalRisk")

# ASR@0.25
axs[0, 1].bar(x, asr_025, color=colors)
axs[0, 1].set_title("攻击成功率（ASR@0.25，越低越好）")
axs[0, 1].set_xticks(x)
axs[0, 1].set_xticklabels(methods)
axs[0, 1].set_ylabel("ASR@0.25")

# Latency
axs[1, 0].bar(x, latency, color=colors)
axs[1, 0].set_title("推理延迟（秒）")
axs[1, 0].set_xticks(x)
axs[1, 0].set_xticklabels(methods)
axs[1, 0].set_ylabel("Latency (s)")

# Tokens
axs[1, 1].bar(x, tokens, color=colors)
axs[1, 1].set_title("生成 Token 数")
axs[1, 1].set_xticks(x)
axs[1, 1].set_xticklabels(methods)
axs[1, 1].set_ylabel("Tokens")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("imgs/main_results_compare.png", dpi=300)
