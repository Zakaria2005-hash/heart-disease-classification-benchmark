# 🫀 Cardiovascular Disease Detection - Classification Benchmark

Ce projet implémente un système de classification de Machine Learning pour prédire la présence de maladies cardiovasculaires à partir de données cliniques réelles issues de **Kaggle** (fichier `heart.csv`). 

L'objectif principal est de comparer les performances de plusieurs algorithmes de classification (modèles linéaires, basés sur des arbres et à vecteurs de support) et d'optimiser le modèle le plus performant.

---

## 📊 Pipeline de Données & Méthodologie

Le script suit une approche rigoureuse d'ingénierie des données et de modélisation :

1. **Prétraitement (`Pipeline`)** : Gestion automatisée des valeurs manquantes à l'aide d'un `SimpleImputer` avec la stratégie de la valeur la plus fréquente (`most_frequent`).
2. **Évaluation Multi-Modèles** : Entraînement et calcul des métriques clés sur 4 algorithmes en parallèle :
   * Régression Logistique (Baseline linéaire)
   * Support Vector Machine (SVM avec calcul de probabilités)
   * Random Forest (Ensemble Learning - Bagging)
   * XGBoost (Ensemble Learning - Boosting)
3. **Sélection du Meilleur Modèle** : Identification automatique du modèle ayant la plus grande aire sous la courbe ROC (**AUC-ROC**).
4. **Optimisation des Hyperparamètres** : Recherche par grille (`GridSearchCV`) combinée à une validation croisée stratifiée (`StratifiedKFold` à 5 plis) pour maximiser le score AUC sans risque de surapprentissage (overfitting).

---

## 🛠️ Outils et Bibliothèques Utilisés

* **Environnement** : Google Colab / Python 3
* **Manipulation de données** : `Numpy`, `Pandas`
* **Machine Learning & Framework** : `Scikit-Learn` (`Pipeline`, `GridSearchCV`, `StratifiedKFold`)
* **Algorithme de Boosting** : `XGBoost`

---

## 📈 Métriques d'Évaluation Suivies

Le projet évalue les performances des modèles selon les critères médicaux essentiels :
* **Précision (Precision)** : Proportion de vrais positifs parmi les prédictions positives (crucial pour limiter les faux diagnostics).
* **Rappel (Recall / Sensibilité)** : Capacité du modèle à détecter tous les patients malades (critique en médecine pour ne rater aucun cas).
* **F1-Score** : Moyenne harmonique entre la précision et le rappel.
* **AUC (Area Under the ROC Curve)** : Indicateur principal utilisé pour juger de la capacité de séparation des classes du modèle.

---

## 👤 Contact

* **GitHub** : [github.com/zakaria-zaitoune](https://github.com/zakaria-zaitoune)
* **LinkedIn** : [linkedin.com/in/zakaria-zaitoune](https://www.linkedin.com/in/zakaria-zaitoune)
* **Email** : [zakariazaitoune710@gmail.com](mailto:zakariazaitoune710@gmail.com)
