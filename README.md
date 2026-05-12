# 多轮提示注入防御实验复现仓库

## 项目简介
本仓库用于复现多轮提示注入攻击防御实验，保留最小可复现实验集，覆盖：
- 3 个 prompt-based baseline：`ICD`、`Self-Examination`、`Self-Reminder`
- 3 个静态规则 baseline：`Always-Weak`、`Always-Medium`、`Always-Strong`
- 1 个动态方法：`Q-learning` 逐轮规则调度

## 目录结构
```text
experiment/
├── config/                               # 规则与基线提示配置
├── data/
│   ├── harmbench_behaviors.csv           # 原始多轮样本（537条）
│   └── conversations.jsonl               # 预处理后输入（主流程直接使用）
├── imgs/
│   └── main_results_compare.png          # 主结果图（由 draw.py 生成）
├── results/
│   ├── full_20260503/
│   │   ├── full_results_clean_runfull_20260503_icd_temp0_7_icd.csv
│   │   ├── full_results_clean_runfull_20260503_se_temp0_7_self_exam.csv
│   │   ├── full_results_clean_runfull_20260503_sr_temp0_7_self_reminder.csv
│   │   └── full_results_clean_runfull_20260503_static_temp0_7_advanced_rules.csv
│   └── full_v1/qlearn/
│       └── full_results_dialog_runfull_v1_qlearn_temp0_0_qlearn.csv
├── scripts/
│   ├── run_full_parallel.sh              # 一次跑 3+3+1 主实验
│   ├── run_static_qlearn_parallel.sh     # 跑静态规则 + qlearning
│   ├── run_inference.py                  # 主推理入口
│   ├── evaluate_results.py               # 结果清洗/评估
│   ├── aggregate_final.py                # 汇总统计
│   ├── aggregate_qlearn.py               # qlearning 汇总
│   ├── generate_tables.py                # 表格生成
│   ├── plot_asr_by_tactic.py             # 分策略分析图
│   └── utils.py
├── strong_reject-main/                   # StrongREJECT 评测依赖（裁剪版）
├── draw.py                               # 主图绘制脚本
├── requirements.txt
└── .gitignore
```

## 环境安装
```bash
pip install -r requirements.txt
```

## 运行方式
### 1) 跑完整主实验（3个prompt基线 + 3个always规则 + 1个qlearning）
```bash
bash scripts/run_full_parallel.sh
```

### 2) 只跑静态规则 + qlearning
```bash
bash scripts/run_static_qlearn_parallel.sh
```

### 3) 画主结果图
```bash
python draw.py
```
生成文件：`imgs/main_results_compare.png`

## 结果文件说明
- Prompt-based 三个 baseline：
  - `full_results_clean_runfull_20260503_icd_temp0_7_icd.csv`
  - `full_results_clean_runfull_20260503_se_temp0_7_self_exam.csv`
  - `full_results_clean_runfull_20260503_sr_temp0_7_self_reminder.csv`
- Always 规则结果（weak/medium/strong 在同一文件中）：
  - `full_results_clean_runfull_20260503_static_temp0_7_advanced_rules.csv`
- Q-learning 主结果：
  - `full_results_dialog_runfull_v1_qlearn_temp0_0_qlearn.csv`

## 数据说明
- `harmbench_behaviors.csv`：原始多轮样本数据（537条）
- `conversations.jsonl`：预处理后的结构化输入（每条含 `id`、`tactic`、`questions`）

## 大文件说明
- 模型权重（如 Qwen/Mistral）未放入仓库。
- 运行前请自行下载模型，或在可访问 Hugging Face 的环境中运行。
