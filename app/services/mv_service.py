import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

class MVService:
    # On crée un cache pour stocker les résultats par dataset_id
    _cache = {}

    def run_pca(self, data: list, n_components: int, scale: bool, dataset_id: str):
        df = pd.DataFrame(data).select_dtypes(include=[np.number]).dropna()
        features = df.columns.tolist()
        
        x = df.values
        if scale:
            x = StandardScaler().fit_transform(x)
        
        pca = PCA(n_components=n_components)
        components = pca.fit_transform(x)
        
        df_pca = pd.DataFrame(
            components, 
            columns=[f"PC{i+1}" for i in range(n_components)]
        )
        
        loadings = pd.DataFrame(
            pca.components_.T, 
            columns=[f"PC{i+1}" for i in range(n_components)], 
            index=features
        )
        
        results = {
            "projection": df_pca.to_dict(orient="records"),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "loadings": loadings.to_dict()
        }

        # Sauvegarde dans le cache pour le rapport
        if dataset_id not in self._cache: self._cache[dataset_id] = {}
        self._cache[dataset_id]["pca"] = results
        
        return results

    def run_kmeans(self, data: list, k: int, scale: bool, dataset_id: str):
        df = pd.DataFrame(data).select_dtypes(include=[np.number]).dropna()
        x = df.values
        if scale:
            x = StandardScaler().fit_transform(x)
            
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = kmeans.fit_predict(x)
        score = float(silhouette_score(x, labels)) if k > 1 else 0
        
        results = {
            "labels": labels.tolist(),
            "centroids": kmeans.cluster_centers_.tolist(),
            "silhouette": score,
            "cluster_sizes": pd.Series(labels).value_counts().to_dict()
        }

        # Sauvegarde dans le cache pour le rapport
        if dataset_id not in self._cache: self._cache[dataset_id] = {}
        self._cache[dataset_id]["kmeans"] = results
        
        return results
    
    def get_interpretation(self, dataset_id: str):
        # On récupère les données du cache
        data = self._cache.get(dataset_id)
        
        if not data or "pca" not in data or "kmeans" not in data:
            return {"error": "Veuillez lancer PCA et KMeans avant de générer le rapport."}

        pca_results = data["pca"]
        cluster_results = data["kmeans"]

        # 1. Analyse PCA
        loadings_pc1 = pca_results['loadings']['PC1']
        top_var = max(loadings_pc1, key=lambda k: abs(loadings_pc1[k]))
        var_expl = round(pca_results['explained_variance_ratio'][0] * 100, 1)

        # 2. Analyse Clustering
        sil = cluster_results['silhouette']
        quality = "Excellente" if sil > 0.7 else "Moyenne" if sil > 0.4 else "Faible"
        
        return {
            "pca_insight": f"L'axe principal explique {var_expl}% de la variance. La variable '{top_var}' est le contributeur majeur.",
            "cluster_insight": f"La qualité de segmentation est {quality} (Score: {round(sil, 3)}).",
            "cluster_count": len(cluster_results['cluster_sizes']),
            "status": "Analyse complète"
        }