import pandas as pd
import numpy as np
from typing import List, Dict, Any

class CleanService:
    def process_clean(self, data: List[Dict], params: Any):
        df = pd.DataFrame(data)
        report = {}
        
        # 1. Suppression des Doublons
        initial_count = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = initial_count - len(df)
        
        # 2. Correction des Types Cassés (ex: "oops" dans x2)
        if "x2" in df.columns:
            # On détecte les erreurs avant de forcer le type pour le rapport
            errors_before = pd.to_numeric(df["x2"], errors='coerce').isna().sum()
            df["x2"] = pd.to_numeric(df["x2"], errors='coerce')
            report["type_errors_fixed"] = int(errors_before - df["x2"].isna().sum())

        # 3. Imputation des Missing Values
        missing_count = int(df.isnull().sum().sum())
        for col in df.select_dtypes(include=[np.number]).columns:
            fill_val = df[col].mean() if params.impute_strategy == "mean" else df[col].median()
            df[col] = df[col].fillna(fill_val)
        report["values_imputed"] = missing_count

        # 4. Gestion des Outliers (clip ou remove)
        outlier_cols = ["x1", "x2", "x3"]
        if params.outlier_strategy == "clip":
            for col in outlier_cols:
                if col in df.columns:
                    df[col] = df[col].clip(df[col].quantile(0.01), df[col].quantile(0.99))
            report["outlier_action"] = "clipped_1_99"
        elif params.outlier_strategy == "remove":
            old_len = len(df)
            for col in outlier_cols:
                if col in df.columns:
                    lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
            report["outliers_removed_count"] = old_len - len(df)

        # 5. Stratégie Catégorielle
        if "segment" in df.columns:
            if params.categorical_strategy == "one_hot":
                df = pd.get_dummies(df, columns=["segment"], prefix="seg")
                report["categorical_encoding"] = "one_hot"
            elif params.categorical_strategy == "ordinal":
                df["segment"] = df["segment"].astype('category').cat.codes
                report["categorical_encoding"] = "ordinal"

        return df.replace({np.nan: None}).to_dict(orient="records"), report
    
    def get_diagnostic(self, data: list):
        df = pd.DataFrame(data)
        # Diagnostic précis pour le rapport
        return {
            "total_rows": len(df),
            "missing_rate": (df.isnull().sum() / len(df)).to_dict(),
            "duplicates_count": int(df.duplicated().sum()),
            "potential_type_errors": int(pd.to_numeric(df['x2'], errors='coerce').isna().sum() - df['x2'].isna().sum()) if 'x2' in df.columns else 0,
            "columns_detected": df.columns.tolist()
        }

    def apply_transform(self, data: list, params: Any):
        return self.process_clean(data, params)