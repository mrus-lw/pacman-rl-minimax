# 👻 Pac-Man : Minimax Alpha-Bêta avec une fonction d'évaluation apprise par renforcement

🇬🇧 [English version](README.md)

Un agent Pac-Man qui combine la **recherche adversariale** (Minimax avec élagage Alpha-Bêta) et l'**apprentissage par renforcement** (TD-Learning) : au lieu de régler à la main la fonction d'évaluation utilisée par le Minimax, l'agent **apprend ses poids en jouant**.

> Projet universitaire d'IA (cours d'algorithmique). Construit sur le [framework Pac-Man de UC Berkeley](http://ai.berkeley.edu).

<p align="center">
  <img src="media/demo.gif" alt="RLMinimaxAgent gagnant une partie sur mediumClassic" width="380">
  <br><em>RLMinimaxAgent gagne une partie sur <code>mediumClassic</code> (poids appris figés, profondeur 2)</em>
</p>

---

## 🧠 Fonctionnement

### 1. Une fonction d'évaluation affine

Le Minimax doit noter les états de jeu au bas de son arbre de recherche. Ici, cette note est une **fonction affine de 3 caractéristiques** :

$$f(s) = a_1\,x_1(s) + a_2\,x_2(s) + a_3\,x_3(s) + C$$

| Caractéristique | Signification | Calcul |
|---|---|---|
| $x_1$ : proximité des fantômes | nombre de fantômes à 3 cases ou moins en distance réelle (dans le labyrinthe), actifs ou effrayés | **DFS** à profondeur limitée |
| $x_2$ : proximité de la nourriture | $\frac{1}{1 + d}$ où $d$ est la distance à la gomme la plus proche | **BFS** (contourne les murs) |
| $x_3$ : score | score du jeu / 500, normalisé pour rester à l'échelle de $x_1$ et $x_2$ | état du jeu |

### 2. Apprentissage des poids par TD-Learning

À chaque tour, l'agent compare ce qu'il avait **prédit** pour l'état précédent avec ce qui s'est **réellement passé**, et corrige chaque poids proportionnellement à sa caractéristique :

$$\delta = \big(r + \gamma\, f(s')\big) - f(s) \qquad a_i \leftarrow a_i + \alpha\,\delta\,x_i(s)$$

- $r$ : différence de score entre deux tours (la récompense)
- $\gamma = 0.8$ : facteur d'actualisation
- $\alpha$ : taux d'apprentissage (`0.00005` pendant l'entraînement, `0` une fois les poids figés)

Une dernière mise à jour est faite **à la fin de chaque partie** (`final()`), pour que la grosse récompense de victoire ou de défaite (±500) soit aussi apprise.

### 3. Minimax Alpha-Bêta

Pac-Man (MAX) joue contre **chaque fantôme** (MIN), l'un après l'autre. La profondeur n'augmente que lorsque tous les fantômes ont joué. Les branches qui ne peuvent pas changer la décision sont élaguées grâce aux bornes α/β.

---

## 🔧 Défis techniques résolus

| Problème | Symptôme | Solution |
|---|---|---|
| Signe différent entre la formule et le gradient | le poids des fantômes ne convergeait jamais | alignement du signe aux deux endroits |
| Récompense de fin de partie jamais apprise | la victoire ou la mort (±500) n'avait aucun effet sur les poids | ajout d'une mise à jour TD dans `final()` |
| Explosion numérique des poids | le score brut en $x_3$ créait une boucle de rétroaction | normalisation de $x_3$ (÷ 500) |

---

## 📊 Résultats

**Poids appris** après 1 000 parties d'entraînement :

| | $a_1$ (fantômes) | $a_2$ (nourriture) | $a_3$ (score) | $C$ |
|---|---|---|---|---|
| valeur | 1,964 | 3,338 | 3,063 | 3,956 |

**Test avec les poids figés** (`mediumClassic`, 100 parties, fantômes aléatoires) :

| Taux de victoire | Score moyen |
|---|---|
| **76 %** (76/100) | **1052,6** |

### Une observation intéressante

Le poids appris pour la proximité des fantômes est **positif**, ce qui semble d'abord contre-intuitif. Mais $x_1$ compte *tous* les fantômes proches, y compris les fantômes **effrayés**, et en manger un rapporte beaucoup de points. L'agent a donc appris qu'être près des fantômes est en moyenne rentable : il joue de façon **opportuniste** plutôt que prudente.

Pour vérifier, limiter $x_1$ aux seuls fantômes actifs a fait chuter le taux de victoire à **0 %**, contre 74 à 80 % pour la version mixte.

---

## 🚀 Lancer le projet

Ce dépôt contient uniquement **mon agent** (`rlMinimaxAgents.py`). Le moteur de Pac-Man est le framework de UC Berkeley, qui n'est pas inclus ici.

1. Télécharge le projet **Multi-Agent Search** sur [ai.berkeley.edu](http://ai.berkeley.edu) (Python 3).
2. Copie `rlMinimaxAgents.py` dans le dossier du projet, à côté de `pacman.py`.
3. Lance :

```bash
# Jouer avec les poids appris (figés)
python pacman.py -p RLMinimaxAgent -l mediumClassic

# Évaluer sur 100 parties sans affichage
python pacman.py -p RLMinimaxAgent -l mediumClassic -n 100 -q

# Entraîner : activer l'apprentissage avec un taux non nul
python pacman.py -p RLMinimaxAgent -l mediumClassic -n 1000 -q -a alpha=0.00005
```

Options de l'agent (`-a`) : `depth` (`2` par défaut), `alpha` (`0.0` par défaut), `discount` (`0.8` par défaut).

Développé et testé sur une version Python 3 du framework utilisée en cours. L'agent définit à la fois `getAction` et `get_action`, il fonctionne donc avec les deux conventions de nommage.

---

## 🛣️ Pistes d'amélioration

- Ajouter des caractéristiques qui séparent fantômes **actifs** et **effrayés**, avec leurs propres poids, pour que l'agent soit à la fois audacieux *et* prudent.
- Utiliser une caractéristique de fantômes **pondérée par la distance** plutôt qu'un simple comptage.
- Entraîner sur plusieurs labyrinthes pour rendre les poids plus généraux.

---

## 🙏 Crédits

Les projets Pac-Man AI ont été développés à **UC Berkeley** ([ai.berkeley.edu](http://ai.berkeley.edu)) par John DeNero, Dan Klein et d'autres. Ce dépôt contient uniquement un travail original construit sur leur framework.

Réalisé par [mrus-lw](https://github.com/mrus-lw).
