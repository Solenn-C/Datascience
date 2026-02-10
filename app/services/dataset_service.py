import pandas as pd
import numpy as np
import uuid

class DatasetService:
    def generate_clean_dataset(self, seed: int, n: int):
        # Fixer la seed pour la reproductibilité [cite: 11]
        np.random.seed(seed)
        
        # 1. Création des données numériques et catégorielles [cite: 28, 29]
        data = {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n).astype(object), # object pour accepter le texte "oops"
            "x3": np.random.uniform(0, 100, n),
            "segment": np.random.choice(["A", "B", "C"], n)
        }
        df = pd.DataFrame(data)

        # 2. Injection du "oops" (Type cassé) [cite: 35]
        df.loc[0, "x2"] = "oops"

        # 3. Injection de Missing Values (10-20%) [cite: 32]
        for col in ["x1", "x2", "x3"]:
            mask = np.random.random(n) < 0.15
            df.loc[mask, col] = np.nan

        # 4. Injection de Doublons (1-5%) [cite: 33]
        num_dupes = int(n * 0.03)
        if num_dupes > 0:
            dupes = df.sample(num_dupes)
            df = pd.concat([df, dupes], ignore_index=True)

        # Générer un dataset_id unique [cite: 13, 39]
        dataset_id = str(uuid.uuid4())
        
        # Convertir les NaN en None pour que JSON les accepte
        df_json = df.replace({np.nan: None})
        
        return df_json, dataset_id