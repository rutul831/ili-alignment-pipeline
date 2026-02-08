import pandas as pd
import numpy as np

def summarize_excel(path, max_unique_samples=5):
    xls = pd.ExcelFile(path)
    summaries = {}

    # skip first sheet (dataset description)
    for sheet_name in xls.sheet_names[1:]:
        df = xls.parse(sheet_name)

        sheet_summary = {
            "shape": df.shape,
            "columns": {}
        }

        for col in df.columns:
            col_data = df[col]

            col_summary = {
                "dtype": str(col_data.dtype),
                "missing_count": int(col_data.isna().sum()),
                "missing_pct": float(col_data.isna().mean()),
            }

            if pd.api.types.is_numeric_dtype(col_data):
                col_summary.update({
                    "mean": float(col_data.mean(skipna=True)) if col_data.notna().any() else None,
                    "std": float(col_data.std(skipna=True)) if col_data.notna().any() else None,
                    "min": float(col_data.min(skipna=True)) if col_data.notna().any() else None,
                    "max": float(col_data.max(skipna=True)) if col_data.notna().any() else None,
                })
            else:
                unique_vals = col_data.dropna().unique()

                def json_safe(v):
                    if pd.isna(v):
                        return None
                    if isinstance(v, (np.generic,)):
                        return v.item()
                    return str(v)

                sample_vals = [json_safe(v) for v in unique_vals[:max_unique_samples]]

                col_summary.update({
                    "n_unique": int(len(unique_vals)),
                    "sample_values": sample_vals
                })



            sheet_summary["columns"][col] = col_summary

        sheet_summary["memory_usage_mb"] = round(
            df.memory_usage(deep=True).sum() / 1024**2, 3
        )

        summaries[sheet_name] = sheet_summary

    return summaries


if __name__ == "__main__":
    summary = summarize_excel("/Users/rpatel/Desktop/TAMU_sem_2/TidalHack_RCP/ILIDataV2.xlsx")

    # pretty-print or serialize for an AI agent
    summary = summarize_excel("/Users/rpatel/Desktop/TAMU_sem_2/TidalHack_RCP/ILIDataV2.xlsx")

    import json
    with open("dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

