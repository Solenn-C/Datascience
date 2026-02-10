==========================================================================
   PROJET FASTAPI : PIPELINE DE MACHINE LEARNING
==========================================================================

1. DESCRIPTION DU PROJET & OBJECTIF PÉDAGOGIQUE
-----------------------------------------------
L'objectif de ce projet est de construire un produit unifié (une API FastAPI) 
structuré autour des 5 phases clés d'un projet Data Science :

  Clean -> EDA -> Multivarié -> ML Baseline -> ML Avancé

Chaque étape (TP) a permis d'enrichir l'API avec une spécialité métier, 
tout en réutilisant l'ossature et les conventions de développement établies 
dès le départ, garantissant ainsi la robustesse et la scalabilité de la solution.

2. IDENTIFIANTS DE RÉFÉRENCE (DERNIERS TESTS RÉUSSIS)
-----------------------------------------------------

[TP1 & TP2 : Génération Initiale]
- Dataset ID (Bruit/Doublons) : 5374438b-8738-4e1d-870a-0b5c1926613d
- Note : Validation de l'injection de NaN et des doublons.

[TP3 : Analyse Statistique & EDA]
- Dataset ID (Analyse) : 9d84a10c-314f-4fe1-8a70-9af9f520a93e
- Note : Validation des calculs de corrélation et des statistiques descriptives.

[TP4 : Premier Entraînement ML]
- Model ID (Baseline) : 6e2646d5-6b5d-4f1b-857c-6718d0532292
- Type : Logistic Regression
- Note : Première sauvegarde d'artéfact Joblib réussie.

[TP5 : Optimisation & Explicabilité]
- Model ID (Champion) : 20b77026-4c58-437c-809f-47fce04019c6
- Type : Random Forest (Optimisé par GridSearch)
- Note : Score de Cross-Validation validé et contributions locales calculées.

3. JOURNAL DE BORD DU DÉBOGAGE (RÉSOLUTION PAR ÉTAPE)
-------------------------------------------------------

[TP1 & TP2 : GÉNÉRATION ET NETTOYAGE]
ERREUR 01 : Échec des calculs sur données "sales"
- Symptôme : TypeError lors des tentatives de calculs mathématiques.
- Pourquoi : Le générateur injectait des chaînes ("oops") dans des colonnes de nombres.
- Solution : Utilisation de pd.to_numeric(errors='coerce') pour transformer les 
             anomalies en NaN, permettant au code de ne pas planter.

[TP3 : ANALYSE STATISTIQUE (EDA)]
ERREUR 02 : Corrélations impossibles
- Symptôme : Matrice de corrélation vide ou erreurs de types.
- Pourquoi : Présence de colonnes non-numériques (segment) et de valeurs nulles.
- Solution : Filtrage automatique via select_dtypes(include=[np.number]) et 
             gestion des NaN avant le calcul de la matrice.

[TP4 : ENTRAÎNEMENT ET PERSISTANCE]
ERREUR 03 : Absence de variable cible (Target)
- Symptôme : KeyError: 'target' lors du passage au Machine Learning.
- Pourquoi : Le générateur initial ne prévoyait pas de colonne à prédire.
- Solution : Mise à jour du router pour détecter la "phase: ml" et injecter 
             dynamiquement la colonne 'target' et les variables x4, x5, x6.

ERREUR 04 : Le modèle "Amnésique" (Perte de données)
- Symptôme : "Model not found" après chaque redémarrage du serveur FastAPI.
- Pourquoi : Les modèles étaient stockés en mémoire vive (RAM) uniquement.
- Solution : Implémentation de la persistance sur disque via Joblib dans un 
             dossier /models dédié.

[TP5 : OPTIMISATION ET EXPLICABILITÉ (XAI)]
ERREUR 05 : Échec de l'imputation sur données mixtes
- Symptôme : ValueError: Feature names unseen: segment.
- Pourquoi : L'Imputer recevait du texte ('segment') au lieu de nombres.
- Solution : Séparation stricte du pipeline : Imputation (numériques) -> 
             LabelEncoding (texte) -> StandardScaler global.

ERREUR 06 : Conflit de déballage (Unpacking Error)
- Symptôme : ValueError: too many values to unpack (expected 4).
- Pourquoi : _prepare_data renvoyait 5 objets mais le router n'en attendait que 4.
- Solution : Alignement des signatures de réception pour inclure la variable 'features'.

ERREUR 07 : Biais d'échelle (Dominance de x3)
- Symptôme : Les variables à forte magnitude écrasaient les autres dans le modèle.
- Pourquoi : Absence de normalisation des données.
- Solution : Intégration d'un StandardScaler (z = (x - mu) / sigma) pour 
             équilibrer le poids de chaque feature.

ERREUR 08 : Effet "Boîte Noire"
- Symptôme : Incapacité à justifier une décision individuelle du modèle.
- Pourquoi : Complexité inhérente aux algorithmes d'ensemble (Random Forest).
- Solution : Création de l'endpoint /explain-instance calculant les contributions 
             locales (Importance x Valeur Standardisée).

4. INSTALLATION ET UTILISATION
------------------------------
1. Installation : pip install -r requirements.txt
2. Lancement : uvicorn app.main:app --reload
3. Documentation : http://127.0.0.1:8000/docs

5. SYNTHÈSE DES LIVRABLES PAR TP
--------------------------------
- TP1/2 : Génération de données avec bruit et Seed (Dataset Service).
- TP3 : Statistiques descriptives et filtrage Pandas (EDA Service).
- TP4 : Persistance des modèles et Encodage (ML Service).
- TP5 : Tuning GridSearch, Cross-Validation et XAI (ML2 Service).

==========================================================================