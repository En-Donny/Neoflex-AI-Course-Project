import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results"
PROMPT_ITERS_PATH = BASE_DIR / "prompt_engineering_results"

estimation_files = [
    "v0_baseline_reviewed.xlsx",
    "v1_goal_reviewed.xlsx",
    "v2_instructions_reviewed.xlsx",
    "v3_role_reviewed.xlsx",
    "v4_context_reviewed.xlsx",
    "v5_structured_input_reviewed.xlsx",
    "v6_output_format_reviewed.xlsx",
    "v7_delimiters_reviewed.xlsx",
    "v8_decomposition_reviewed.xlsx",
]

all_iters_criteria = pd.DataFrame()
all_iter_stats = pd.DataFrame()

for res in estimation_files:
    df = pd.read_excel(PROMPT_ITERS_PATH / res)
    df_stats = df.iloc[:, 3:9]
    agg_stats = df_stats.agg({
        "prompt_tokens": "sum",
        "completion_tokens": "sum",
        "total_tokens": "sum",
        "generation_time_s": "mean",
        "request_time_s": "mean",
        "finish_reason": lambda x: (x == "stop").mean() * 100
    })
    criteria_cols = [col for col in df.columns if col.startswith("K")]
    new_col_name = [res.replace("_reviewed.xlsx", "")]
    quality = (df[criteria_cols].mean() * 100).to_frame()
    quality.columns = new_col_name
    agg_stats = agg_stats.to_frame()
    agg_stats.columns = new_col_name
    all_iters_criteria = pd.concat([all_iters_criteria, quality], axis=1)
    all_iter_stats = pd.concat([all_iter_stats, agg_stats], axis=1)

with pd.ExcelWriter(RESULTS_PATH / 'Prompts_iters_comparison_charts.xlsx', engine='openpyxl') as writer:
    all_iters_criteria.to_excel(writer, sheet_name='Criteria comparison', index=True)
    all_iter_stats.to_excel(writer, sheet_name='Statistics comparison', index=True)