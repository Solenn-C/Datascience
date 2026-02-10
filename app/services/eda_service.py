import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import json

class EDAService:
    # 1. Summary
    def get_summary(self, data: list):
        df = pd.DataFrame(data)

        # 1. ROBUSTESSE : Conversion automatique
        # Au lieu de lister x1, x2, x3, on essaie de convertir tout ce qui peut l'être
        for col in df.columns:
            # On tente la conversion, si ça échoue (ex: une colonne de texte), on laisse tel quel
            converted = pd.to_numeric(df[col], errors='coerce')
            if not converted.isna().all(): # Si au moins une valeur est devenue un nombre
                df[col] = converted

        # 2. CALCUL DES STATS (Numériques)
        # On s'assure d'avoir count, mean, std, min, max, et quantiles
        stats_df = df.describe().replace({np.nan: None})
        stats = stats_df.to_dict()

        # 3. MISSING RATE (Demande explicite de l'énoncé)
        # .mean() donne directement le ratio (ex: 0.1 pour 10%)
        missing = df.isnull().mean().to_dict()

        return {
            "statistics": stats,
            "missing_rate": missing
        }

    # 2. GroupBy
    def get_groupby(self, data: list, by: str, metrics: list):
        try:
            df = pd.DataFrame(data)

            # 1. Conversion numérique robuste pour x1, x2, x3
            for col in df.columns:
                if col != by:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            # 2. Calcul du groupby
            # On utilise .agg() avec ta liste de metrics (ex: ["mean", "max"])
            grouped = df.groupby(by).agg(metrics)

            # 3. LA CORRECTION : Aplatir le MultiIndex (ex: ('x1', 'mean') -> 'x1_mean')
            grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        
            # 4. Reset l'index pour que 'segment' redevienne une colonne
            result_df = grouped.reset_index()

            # 5. Retourner au format JSON compatible (remplace NaN par None)
            return result_df.replace({np.nan: None}).to_dict(orient="records")

        except Exception as e:
            return {"error": f"Erreur lors du calcul : {str(e)}"}
    
    # 3. Correlation
    def get_correlation(self, data: list):
        df = pd.DataFrame(data)
    
        # Détection automatique des colonnes numériques (plus robuste que x1, x2, x3)
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return {"matrix": {}, "top_pairs": []}

        # Calcul de la matrice
        corr_matrix = numeric_df.corr()
    
        # --- LOGIQUE POUR LES TOP PAIRES ---
        # 1. On "déroule" la matrice (stack)
        # 2. On trie par valeur absolue (pour voir les corrélations fortes, même négatives)
        pairs = corr_matrix.unstack()
        sorted_pairs = pairs.sort_values(key=abs, ascending=False)
        
        # 3. On filtre pour enlever la corrélation d'une variable avec elle-même (le 1.0 de la diagonale)
        # Et on garde les 5 meilleures
        top_list = []
        for (col1, col2), val in sorted_pairs.items():
            if col1 != col2 and not np.isnan(val):
                # On évite les doublons (A-B et B-A) en triant les noms
                pair_name = " - ".join(sorted([col1, col2]))
                if not any(p['pair'] == pair_name for p in top_list):
                    top_list.append({"pair": pair_name, "value": round(val, 3)})
            
            if len(top_list) >= 5: # On s'arrête aux 5 meilleures
                break

        return {
            "matrix": corr_matrix.replace({np.nan: None}).to_dict(),
            "top_pairs": top_list
        }
        
    # 4. Plots
    def get_plots(self, data: list):
        df = pd.DataFrame(data)
        artifacts = {}
    
        # --- 1. On détecte ce qu'on a sous la main ---
        num_cols = df.select_dtypes(include=['number']).columns.tolist()
        cat_cols = df.select_dtypes(exclude=['number']).columns.tolist()
    
        # --- 2. Histogramme (on prend la 1ère colonne numérique dispo) ---
        if num_cols:
            col_h = num_cols[0]
            fig1 = px.histogram(df, x=col_h, title=f"Histogramme de {col_h}")
            artifacts["histogram"] = json.loads(pio.to_json(fig1))
        
            # --- 3. Boxplot (on prend la dernière colonne numérique pour varier) ---
            col_b = num_cols[-1]
            # On cherche une colonne de groupe (segment ou autre catégorie)
            group_col = cat_cols[0] if cat_cols else None
        
            fig2 = px.box(df, x=group_col, y=col_b, title=f"Boxplot {col_b} par {group_col or 'Total'}")
            artifacts["boxplot"] = json.loads(pio.to_json(fig2))

        # --- 4. Barplot (Distribution de la 1ère colonne catégorielle) ---
        if cat_cols:
            group_col = cat_cols[0]
            counts = df[group_col].value_counts().reset_index()
            counts.columns = [group_col, 'count']
        
            fig3 = px.bar(
                counts, 
                x=group_col, 
                y='count', 
                title=f"Distribution des {group_col}",
                template="plotly_white"
            )
            artifacts["barplot"] = json.loads(pio.to_json(fig3))
            
        return artifacts