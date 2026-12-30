# Classification du sentiment de critiques de films

[English version](README.en.md)

**Un modèle linéaire bien réglé classe correctement 272 critiques sur 300 qu'il n'a jamais vues (90,7 %), et on peut expliquer chacune de ses décisions.**

![Mots qui pèsent le plus dans la décision](figures/18_importance_modele_final.png)

## Le problème

Prédire si une critique est positive ou négative à partir de son seul texte. La difficulté : l'opinion est souvent indirecte (négation, concession, ironie).

## La démarche

1. **Données** : 2 000 critiques en anglais, moitié positives, moitié négatives (polarity dataset v2.0, Cornell). Les quasi-doublons sont retirés pour éviter une fuite entre l'entraînement et le test.
2. **Prétraitement testé, pas supposé** : retirer les mots vides, pratique pourtant courante, fait perdre de 1 à 1,5 point. Ils sont donc conservés.
3. **Quatre modèles** sur des variables TF-IDF, réglés par Grid Search ou Random Search.
4. **Comparaison** par validation croisée à 10 plis et test de Wilcoxon.
5. **Test final**, une seule fois, sur 300 critiques mises de côté.

## Les résultats

| Modèle | F1 (validation croisée, 10 plis) | Exactitude sur le test |
|---|---|---|
| **SVM linéaire** | **0,885 ± 0,019** | **90,7 %** |
| Régression logistique | 0,876 ± 0,018 | 88,3 % |
| Naive Bayes | 0,842 ± 0,025 | 86,0 % |
| Forêt aléatoire | 0,812 ± 0,036 | 83,0 % |

Sur le test, le SVM obtient un F1 de 0,908 et une AUC de 0,964 (intervalle de confiance de l'exactitude : 87,0 % à 93,7 %).

**À savoir :** l'écart entre le SVM et la régression logistique n'est pas significatif (p = 0,084). Si la vitesse comptait davantage, la régression logistique serait un bon choix.

## Les limites

- Un sac de mots ne comprend ni l'ordre des mots ni l'ironie. « *oh great, another two hours of my life I will never get back* » est classée positive.
- Le modèle associe certains noms d'acteurs ou de films à un sentiment : c'est un biais du corpus.
- 2 000 critiques des années 1990, en anglais : il faudrait revalider le modèle sur d'autres textes.

**Suite logique :** plus de données, puis un modèle de langue pré-entraîné de type BERT.

## Lancer le projet

```bash
pip install -r requirements.txt
cd notebook
jupyter notebook classification_sentiment.ipynb
```

Le notebook télécharge les données. Compter environ 25 minutes ; la graine aléatoire est fixée à 42.

## Contenu

| Élément | Rôle |
|---|---|
| `notebook/` | Analyse complète, avec les sorties |
| `rapport/rapport.pdf` | Synthèse illustrée |
| `figures/` | Les 20 graphiques |

## Contexte

Projet réalisé en équipe de trois, cours INF6243 (Techniques d'apprentissage), Université du Québec en Outaouais, automne 2026. J'ai participé à toutes les étapes : dans l'équipe, chacun a travaillé sur l'ensemble du projet pour en maîtriser toute la chaîne.

**Compétences :** Python, scikit-learn, NLP, TF-IDF, validation croisée, tests statistiques, interprétation de modèles.
