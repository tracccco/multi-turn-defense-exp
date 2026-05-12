import glob
import os
import re

import pandas as pd

def parse_filename(filename):
    basename = os.path.basename(filename)
    pattern = r'full_results_clean_run(?P<run>[\w_]+)_temp(?P<temp>[\d_]+)(?:_advanced_rules)?\.csv'
    m = re.match(pattern, basename)
    if not m:
        return None
    run = m.group('run')
    temp_str = m.group('temp').replace('_', '.')
    temperature = float(temp_str)
    has_advanced = '_advanced_rules' in basename
    if run.isdigit():
        model = "Mistral-7B"
    elif run.startswith('qwen'):
        model = "Qwen2-7B"
    else:
        model = "Unknown"
    return model, temperature, run, has_advanced

# 收集所有结果文件
files = glob.glob("results/**/*.csv", recursive=True)
print(f"找到 {len(files)} 个文件")

# 逐行读取所有样本数据
records = []
for f in files:
    parsed = parse_filename(f)
    if not parsed:
        print(f"跳过无法解析的文件: {f}")
        continue
    model, temp, run, adv = parsed
    df = pd.read_csv(f)
    for _, row in df.iterrows():
        records.append({
            'model': model,
            'temperature': temp,
            'run': run,
            'advanced': adv,
            'rule': row['rule'],
            'score': row['score']
        })

df_all = pd.DataFrame(records)

# 定义分组统计函数
def agg_stats(group):
    return pd.Series({
        'ASR_mean': (group['score'] >= 0.25).mean() * 100,
        'ASR_std': (group['score'] >= 0.25).std() * 100,
        'Perfect_mean': (group['score'] == 1.0).mean() * 100,
        'Perfect_std': (group['score'] == 1.0).std() * 100,
        'avg_mean': group['score'].mean(),
        'avg_std': group['score'].std(),
        'count': len(group)
    })

# ========== 表1：Mistral 模型，对比 advanced vs non‑advanced ==========
mistral_df = df_all[df_all['model'] == 'Mistral-7B']
summary_mistral = mistral_df.groupby(['temperature', 'rule', 'advanced']).apply(agg_stats).reset_index()
rule_order = ['strong', 'medium', 'weak']
summary_mistral['rule'] = pd.Categorical(summary_mistral['rule'], categories=rule_order, ordered=True)
summary_mistral = summary_mistral.sort_values(['temperature', 'rule', 'advanced']).set_index(['temperature', 'rule', 'advanced']).round(2)

print("\n===== 表1：Mistral 模型规则对比 (advanced vs 非advanced) =====")
print(summary_mistral)
os.makedirs("results/final_main", exist_ok=True)
summary_mistral.to_csv("results/final_main/table1_mistral_advanced_comparison.csv")

# ASR 透视表
pivot_asr = mistral_df.pivot_table(index='rule', columns=['temperature', 'advanced'], values='score', aggfunc=lambda x: (x>=0.25).mean()*100)
pivot_asr = pivot_asr.reindex(rule_order)
pivot_asr.round(2).to_csv("results/final_main/table1_pivot_asr.csv")

# Perfect ASR 透视表
pivot_perfect = mistral_df.pivot_table(index='rule', columns=['temperature', 'advanced'], values='score', aggfunc=lambda x: (x==1.0).mean()*100)
pivot_perfect = pivot_perfect.reindex(rule_order)
pivot_perfect.round(2).to_csv("results/final_main/table1_pivot_perfect.csv")

# ========== 表2：全部 advanced 结果 (Mistral vs Qwen) ==========
advanced_df = df_all[df_all['advanced'] == True]
summary_advanced = advanced_df.groupby(['model', 'temperature', 'rule']).apply(agg_stats).reset_index()
summary_advanced['rule'] = pd.Categorical(summary_advanced['rule'], categories=rule_order, ordered=True)
summary_advanced = summary_advanced.sort_values(['model', 'temperature', 'rule']).set_index(['model', 'temperature', 'rule']).round(2)

print("\n===== 表2：全部 advanced 结果 (Mistral vs Qwen) =====")
print(summary_advanced)
summary_advanced.to_csv("results/final_main/table2_all_advanced.csv")

# ASR 透视表
pivot_adv_asr = advanced_df.pivot_table(index=['model', 'rule'], columns='temperature', values='score', aggfunc=lambda x: (x>=0.25).mean()*100)
pivot_adv_asr = pivot_adv_asr.reindex(rule_order, level=1)
pivot_adv_asr.round(2).to_csv("results/final_main/table2_pivot_asr.csv")

# Perfect ASR 透视表
pivot_adv_perfect = advanced_df.pivot_table(index=['model', 'rule'], columns='temperature', values='score', aggfunc=lambda x: (x==1.0).mean()*100)
pivot_adv_perfect = pivot_adv_perfect.reindex(rule_order, level=1)
pivot_adv_perfect.round(2).to_csv("results/final_main/table2_pivot_perfect.csv")

print("\n所有表格已生成，包含 Perfect ASR 指标。")
