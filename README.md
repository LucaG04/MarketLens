# MarketLens — Analyse de huit banques européennes

## Pourquoi j’ai réalisé ce projet

J’ai réalisé MarketLens pour appuyer ma candidature au stage de **Quantitative Data Analyst au sein de Global Markets chez Société Générale CIB**.

En première année de master MIASHS, parcours Ingénierie de la donnée et Actuariat-Finance à l’UCO d’Angers, je voulais appliquer mes cours de statistique et de modèles linéaires à des données de marché. J’ai repris trois missions de l’offre en travaillant sur un même sujet, de la préparation des cotations à la modélisation des rendements, puis à l’automatisation des rapports.

J’ai choisi de comparer Société Générale à sept autres banques européennes pour étudier leur sensibilité à l’EURO STOXX 50 et vérifier à quelle fréquence leurs pertes dépassent les seuils estimés.

## Langages, bibliothèques et outils

| Domaine | Technologies utilisées |
|---|---|
| Développement | Python, SQL, Visual Studio Code, Git, GitHub |
| Collecte et traitement | Yahoo Finance, yfinance, pandas, NumPy |
| Base de données | PostgreSQL, DBeaver, SQLAlchemy, Psycopg |
| Statistiques et économétrie | SciPy, Statsmodels |
| Tableau de bord | Streamlit, Plotly |
| Rapports et exports | Excel avec XlsxWriter, PDF avec Matplotlib et pypdf, CSV |
| Environnement et tests | venv, pip, python-dotenv, unittest |

## Organisation du projet

J’ai séparé la collecte, les calculs et la présentation des résultats. Le tableau de bord et les rapports utilisent ainsi les mêmes fonctions d’analyse. Je peux aussi tester les calculs sans télécharger de nouvelles cotations.

### 1. Collecte, contrôle et stockage

| Fichier | Rôle et choix de conception |
|---|---|
| `config.py` | Regroupe les symboles, les périodes et les seuils pour modifier les hypothèses au même endroit. |
| `data_collection.py` | Télécharge cinq ans de cotations journalières. Je conserve séparément la clôture pour afficher les cours et la clôture ajustée pour calculer les rendements. |
| `data_cleaning.py` | Contrôle les valeurs manquantes, les doublons, les prix et les volumes. Une variation extrême est signalée pour examen, car elle peut correspondre à un mouvement réel du marché. |
| `sql/schema.sql` | Sépare les caractéristiques des actifs de leurs cotations. La clé composée du symbole et de la date empêche les doublons. |
| `sql/insert_assets.sql` | Enregistre les huit banques et l’indice de référence une seule fois. |
| `database.py` | Gère la connexion à PostgreSQL, la lecture et la mise à jour des cours. Une cotation corrigée remplace la valeur précédente. |
| `main.py` | Enchaîne le téléchargement, les contrôles et l’enregistrement pour actualiser la base en une commande. |
| `sql/analysis.sql` | Permet de vérifier directement en SQL le nombre de lignes, les dates couvertes, les doublons et les dernières cotations. |

### 2. Analyse financière et statistique

| Fichier | Rôle et choix de conception |
|---|---|
| `analytics.py` | Calcule les rendements, la performance en base 100, la volatilité et les corrélations. J’aligne les dates pour comparer les mêmes séances malgré les différences de calendrier entre places boursières. |
| `modeling.py` | Estime la sensibilité de chaque banque à l’indice par régression linéaire. Je compare le bêta calculé manuellement à celui de Statsmodels et j’utilise les erreurs standards de Newey-West pour tenir compte de l’hétéroscédasticité et de l’autocorrélation. |
| `risk.py` | Mesure les baisses depuis les sommets, les ratios de Sharpe et Sortino, la Value at Risk (VaR) et l’Expected Shortfall. Pour tester la VaR, chaque prévision utilise uniquement les 252 rendements précédents. |

### 3. Restitution, lancement et tests

| Fichier | Rôle et choix de conception |
|---|---|
| `dashboard.py` | Permet de changer la période et les banques étudiées, puis d’explorer les résultats dans sept vues interactives. |
| `reporting.py` | Génère une synthèse PDF et un classeur Excel détaillé, puis vérifie les pages et les onglets produits. |
| `launch.py` | Prépare l’environnement Python et choisit la source de données pour permettre un lancement sans PostgreSQL. |
| `requirements-launch.txt` et `requirements.txt` | Le premier liste les dépendances du tableau de bord et des rapports. Le second les reprend et ajoute yfinance pour la collecte. |
| `.env.example` et `.gitignore` | Le premier fournit un modèle de configuration PostgreSQL. Le second exclut du dépôt les identifiants, les données locales, les environnements et les rapports. |
| `test_cleaning.py` | Introduit une anomalie à la fois dans des cotations fictives pour vérifier chaque contrôle séparément. |
| `test_marketlens.py` | Vérifie les calculs sur des exemples connus, l’absence d’anticipation dans le backtest et la génération des rapports. Les deux fichiers regroupent **26 tests automatisés**. |

## Utilisation de l’IA

J’ai utilisé ChatGPT pour structurer les étapes du projet, générer des portions de code (contrôles de cohérence des cotations, tests unitaires, mise en forme des rapports Excel et PDF, automatisation du lancement du dashboard) et m’accompagner dans la résolution de certaines erreurs techniques.

## Lancer MarketLens et utiliser le tableau de bord

1. Installez **Python 3.11 à 3.14**. Une connexion Internet est nécessaire au premier lancement.
2. Sur GitHub, cliquez sur **Code → Download ZIP**. Décompressez l’archive et ouvrez un terminal dans le dossier contenant `launch.py`.
3. Sur macOS ou Linux, exécutez la commande suivante. Sous Windows, utilisez `py launch.py`.

```bash
python3 launch.py
```

Le lanceur installe les dépendances et ouvre le tableau de bord dans le navigateur. Sans base PostgreSQL configurée, il télécharge les cours puis les conserve dans un CSV local. Si le téléchargement échoue et qu’aucune copie locale n’est disponible, un bandeau signale que les données sont fictives.

Sélectionnez une période et une ou plusieurs banques dans la barre latérale. L’EURO STOXX 50 reste la référence.

| Vue | Ce que vous pouvez examiner |
|---|---|
| Vue d’ensemble | Dernières cotations et évolution du cours de la banque choisie. |
| Performance | Comparaison en base 100, rendement cumulé et taux de croissance annuel composé. |
| Volatilité | Évolution de la volatilité annualisée sur 20 ou 60 séances. |
| Corrélations | Matrice de Pearson et classement des banques selon leur corrélation avec l’indice. |
| Modèle de marché | Alpha, bêta historique et glissant, R², tests statistiques et diagnostics des résidus. |
| Risques | VaR historique et gaussienne, pertes moyennes en queue de distribution, baisses maximales et ratios de Sharpe et Sortino. |
| Backtesting | Fréquence et indépendance des dépassements de VaR à 95 % et 99 % avec les tests de Kupiec et de Christoffersen. |

**Pour commencer**, ouvrez *Backtesting*, sélectionnez Société Générale et fixez le niveau de confiance à 99 %. Comparez la fréquence des dépassements des deux méthodes au taux attendu de 1 %.

Utilisez **Ctrl + C** dans le terminal pour arrêter le serveur.

<details>
<summary>Actualiser les cotations, générer les rapports, exécuter les tests ou utiliser PostgreSQL</summary>

Le bouton **Relire les données locales** recharge la source existante. Pour télécharger de nouvelles cotations, utilisez la première commande ci-dessous. Sous Windows, remplacez `python3` par `py`.

| Action | Commande |
|---|---|
| Actualiser le CSV depuis Yahoo Finance et contrôler les calculs | `python3 launch.py --source yahoo --check` |
| Ouvrir le CSV local | `python3 launch.py --source csv` |
| Lancer une démonstration avec des données fictives | `python3 launch.py --source demo` |
| Générer les rapports avec les données réelles | `python3 launch.py --report` |

Les rapports utilisent tout l’historique de la source choisie, indépendamment des filtres du tableau de bord. Avec les paramètres par défaut, le dossier `reports/` reçoit un PDF de 5 pages et un classeur Excel de 18 onglets.

**Tests automatisés** — Après le premier lancement, exécutez depuis la racine du projet sur macOS ou Linux

```bash
.venv-marketlens/bin/python -m unittest -v test_cleaning test_marketlens
```

Sous Windows PowerShell, remplacez `.venv-marketlens/bin/python` par `.\.venv-marketlens\Scripts\python.exe` dans les commandes de cette section.

**PostgreSQL en option**

1. Démarrez PostgreSQL et créez une base vide dédiée au projet.
2. Dans cette base, exécutez `sql/schema.sql`, puis `sql/insert_assets.sql`.
3. Copiez `.env.example` sous le nom `.env` et renseignez vos paramètres de connexion.
4. Après le premier lancement de MarketLens, alimentez la base, vérifiez les calculs et ouvrez le tableau de bord.

```bash
.venv-marketlens/bin/python main.py
python3 launch.py --source postgres --check
python3 launch.py --source postgres
```

Pour actualiser la base, relancez la première commande. Pour remplacer le CSV local par les cotations de PostgreSQL, utilisez `python3 launch.py --export-csv`.

</details>
