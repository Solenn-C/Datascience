import pandas as pd
import numpy as np
import joblib
import uuid
import os
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.inspection import permutation_importance

class ML2Service:
    MODEL_DIR = "models"

    def __init__(self):
        if not os.path.exists(self.MODEL_DIR):
            os.makedirs(self.MODEL_DIR)

    def _prepare_data(self, data: list):
        df = pd.DataFrame(data)
    
        # 1. Nettoyage numérique (force le 'oops' en NaN)
        num_cols = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
        # 2. Imputation (remplace les NaN par la moyenne)
        imputer = SimpleImputer(strategy='mean')
        df[num_cols] = imputer.fit_transform(df[num_cols])
    
        # 3. Encodage (Segment A,B,C -> 0,1,2)
        le = LabelEncoder()
        df['segment'] = le.fit_transform(df['segment'].astype(str))
    
        # 4. Standardisation (Crucial pour comparer les importances au TP5)
        scaler = StandardScaler()
        # On standardise tout le X (numérique + segment encodé)
        features = num_cols + ['segment']
        df[features] = scaler.fit_transform(df[features])
    
        return df, le, imputer, scaler, features

    def tune_model(self, data: list, model_type: str, search: str, cv: int):
        df, le, imputer, scaler, features = self._prepare_data(data)
        X = df[features] # Au lieu de df.drop(columns=['target'])
        y = df['target'].astype(int)

        if model_type == "rf":
            model = RandomForestClassifier(random_state=42)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
        else:
            model = LogisticRegression(max_iter=1000)
            param_grid = {
                'C': [0.1, 1.0, 10.0],
                'solver': ['liblinear', 'lbfgs']
            }

        # Configuration de la recherche
        if search == "grid":
            search_obj = GridSearchCV(model, param_grid, cv=cv, scoring='accuracy')
        else:
            search_obj = RandomizedSearchCV(model, param_grid, cv=cv, n_iter=5, random_state=42)

        search_obj.fit(X, y)

        # Sauvegarde du meilleur modèle avec ses outils de preprocessing
        model_id = str(uuid.uuid4())
        artifacts = {
            "model": search_obj.best_estimator_,
            "encoder": le,
            "imputer": imputer,
            "scaler": scaler,
            "features": X.columns.tolist()
        }
        joblib.dump(artifacts, os.path.join(self.MODEL_DIR, f"{model_id}.joblib"))

        # Top 5 configurations
        results_df = pd.DataFrame(search_obj.cv_results_)
        summary = results_df.sort_values(by='mean_test_score', ascending=False).head(5)

        return {
            "best_model_id": model_id,
            "best_params": search_obj.best_params_,
            "cv_results_summary": summary[['params', 'mean_test_score']].to_dict(orient='records')
        }

    def get_feature_importance(self, model_id: str):
        artifacts = joblib.load(os.path.join(self.MODEL_DIR, f"{model_id}.joblib"))
        model = artifacts["model"]
        features = artifacts["features"]

        importance_data = {}
        
        # Cas Random Forest : Importance native
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            importance_data = dict(zip(features, importances.tolist()))
        
        # Cas LogReg : Coefficients (ils sont standardisés car on a utilisé StandardScaler au train)
        elif hasattr(model, "coef_"):
            importances = model.coef_[0]
            importance_data = dict(zip(features, importances.tolist()))

        # Trier par valeur absolue pour avoir les plus "importants" en premier
        sorted_importance = dict(sorted(importance_data.items(), key=lambda item: abs(item[1]), reverse=True))
        return {"model_id": model_id, "importances": sorted_importance}

    def get_permutation_importance(self, model_id: str, data: list, n_repeats: int):
        artifacts = joblib.load(os.path.join(self.MODEL_DIR, f"{model_id}.joblib"))
        df = pd.DataFrame(data)
    
        # 1. Extraire la cible
        y = df['target'].astype(int)
    
        # 2. Prétraiter les colonnes numériques UNIQUEMENT avec l'imputer
        num_features = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
        for col in num_features:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
        # L'imputer ne doit transformer que les colonnes numériques qu'il connaît
        df[num_features] = artifacts["imputer"].transform(df[num_features])
    
        # 3. Encoder le segment
        df['segment'] = artifacts["encoder"].transform(df['segment'].astype(str))
    
        # 4. Standardisation (Scaler) sur l'ensemble des features
        X_transformed = artifacts["scaler"].transform(df[artifacts["features"]])
    
        # 5. Calcul de la permutation sur les données transformées
        r = permutation_importance(
            artifacts["model"], 
            X_transformed, 
            y, 
            n_repeats=n_repeats, 
            random_state=42
        )
    
        return {
            "model_id": model_id,
            "importances_mean": dict(zip(artifacts["features"], r.importances_mean.tolist()))
        }

    def explain_instance(self, model_id: str, instance: dict):
        artifacts = joblib.load(os.path.join(self.MODEL_DIR, f"{model_id}.joblib"))
        model = artifacts["model"]
        features = artifacts["features"]

        # 1. Créer un DataFrame avec une seule ligne
        df_inst = pd.DataFrame([instance])

        # 2. Prétraitement identique au training
        num_features = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
        for col in num_features:
            df_inst[col] = pd.to_numeric(df_inst[col], errors='coerce')
        
        # Imputation, Encoding et Scaling
        df_inst[num_features] = artifacts["imputer"].transform(df_inst[num_features])
        df_inst['segment'] = artifacts["encoder"].transform(df_inst['segment'].astype(str))
        
        X_scaled = artifacts["scaler"].transform(df_inst[features])

        # 3. Calcul de l'explication locale
        # Pour RF, on utilise une approche simplifiée : Importance Native * Valeur Standardisée
        # Cela montre quelles variables 'poussent' le plus dans cette instance précise.
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            # On multiplie l'importance globale par la valeur centrée-réduite de l'individu
            contributions = {}
            for i, feat in enumerate(features):
                contributions[feat] = float(importances[i] * X_scaled[0][i])
            
            # Trier les contributions pour voir les plus impactantes
            sorted_contributions = dict(sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True))

            return {
                "model_id": model_id,
                "prediction": int(model.predict(X_scaled)[0]),
                "contributions": sorted_contributions,
                "explanation": "Les valeurs positives poussent vers la classe 1, les négatives vers la classe 0."
            }