import joblib
import uuid
import os
import pandas as pd
from datetime import datetime

# Importations Scikit-Learn (Assure-toi d'avoir fait : pip install scikit-learn)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

class MLService:
    # Registre en mémoire pour les métriques et infos (simule une DB)
    _model_registry = {}
    
    # Dossier de stockage
    MODEL_DIR = "models"

    def __init__(self):
        if not os.path.exists(self.MODEL_DIR):
            os.makedirs(self.MODEL_DIR)

    def train_model(self, data: list, model_type: str, dataset_id: str):
        df = pd.DataFrame(data)

        # 1. NETTOYAGE DES DONNÉES (Gestion du "oops" et des nulls)
        # Convertir les colonnes numériques et forcer les erreurs (comme "oops") en NaN
        for col in ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # 2. IMPUTATION (Remplacer les NaN/null par la moyenne)
        imputer = SimpleImputer(strategy='mean')
        num_cols = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
        df[num_cols] = imputer.fit_transform(df[num_cols])

        # 3. ENCODAGE DU SEGMENT
        le = LabelEncoder()
        df['segment'] = le.fit_transform(df['segment'].astype(str))

        # 4. SPLIT
        X = df.drop(columns=['target'])
        y = df['target']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 5. MODÈLE
        model = RandomForestClassifier() if model_type == "rf" else LogisticRegression()
        model.fit(X_train, y_train)

        # 6. CHOIX ET ENTRAÎNEMENT DU MODÈLE
        if model_type == "rf":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            model = LogisticRegression(max_iter=1000)

        model.fit(X_train, y_train)  # <-- LE MODÈLE APPREND ICI

        # ======================================================
        # 7. MÉTRIQUES (C'EST ICI QUE TU COLLES LE BLOC)
        # ======================================================
        predictions = model.predict(X_test)
        
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
            
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "auc": float(roc_auc_score(y_test, probabilities)) if probabilities is not None else None
        }

        # --- 4. PERSISTENCE ---
        model_id = str(uuid.uuid4())
        
        # On sauvegarde le modèle ET l'encodeur dans un dictionnaire
        artifacts = {
            "model": model,
            "encoder": le,
            "features": X.columns.tolist()
        }
        
        model_path = os.path.join(self.MODEL_DIR, f"{model_id}.joblib")
        joblib.dump(artifacts, model_path)
        
        # Sauvegarde des infos dans le registre
        info = {
            "model_id": model_id,
            "model_type": model_type,
            "dataset_id": dataset_id,
            "metrics": metrics,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "features": X.columns.tolist(),
            "params": model.get_params()
        }
        self._model_registry[model_id] = info
        
        return info

    def predict(self, model_id: str, data: list):
        model_path = os.path.join(self.MODEL_DIR, f"{model_id}.joblib")
        
        if not os.path.exists(model_path):
            return {"error": "Fichier modèle introuvable sur le disque"}
        
        # Charger les artefacts
        artifacts = joblib.load(model_path)
        model = artifacts["model"]
        le = artifacts["encoder"]
        expected_features = artifacts["features"]
        
        df_input = pd.DataFrame(data)
        
        # Appliquer le même preprocessing qu'à l'entraînement
        if 'segment' in df_input.columns:
            df_input['segment'] = le.transform(df_input['segment'].astype(str))
            
        # S'assurer que l'ordre des colonnes est le même
        df_input = df_input[expected_features]
        
        # Prédiction
        preds = model.predict(df_input)
        probas = model.predict_proba(df_input)[:, 1] if hasattr(model, "predict_proba") else None
        
        return {
            "model_id": model_id,
            "predictions": preds.tolist(),
            "probabilities": probas.tolist() if probas is not None else None,
            "count": len(preds)
        }

    def get_info(self, model_id: str):
        if model_id not in self._model_registry:
            return {"error": "Modèle non trouvé dans le registre (le serveur a peut-être redémarré)"}
        return self._model_registry[model_id]