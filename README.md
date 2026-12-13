# 👻 Pac-Man: Alpha-Beta Minimax with a Reinforcement-Learned Evaluation Function

🇫🇷 [Version française](README.fr.md)

A Pac-Man agent that combines **adversarial search** (Minimax with Alpha-Beta pruning) and **reinforcement learning** (TD-Learning): instead of hand-tuning the evaluation function used by Minimax, the agent **learns its weights by playing**.

> University AI project (Algorithms course). Built on top of the [UC Berkeley Pac-Man AI framework](http://ai.berkeley.edu).

<p align="center">
  <img src="media/demo.gif" alt="RLMinimaxAgent winning a game on mediumClassic" width="380">
  <br><em>RLMinimaxAgent winning a game on <code>mediumClassic</code> (frozen learned weights, search depth 2)</em>
</p>

---

## 🧠 How it works

### 1. An affine evaluation function

Minimax needs to score game states at the bottom of its search tree. Here, that score is an **affine function of 3 features**:

$$f(s) = a_1\,x_1(s) + a_2\,x_2(s) + a_3\,x_3(s) + C$$

| Feature | Meaning | How it's computed |
|---|---|---|
| $x_1$: ghost proximity | number of ghosts within 3 cells of real (maze) distance, active or scared | depth-limited **DFS** |
| $x_2$: food proximity | $\frac{1}{1 + d}$ where $d$ is the distance to the nearest food | **BFS** (avoids walls) |
| $x_3$: score | game score / 500, normalised to stay on the same scale as $x_1$ and $x_2$ | game state |

### 2. Learning the weights with TD-Learning

At every turn, the agent compares what it **predicted** for the previous state with what **actually happened**, and corrects each weight in proportion to its feature:

$$\delta = \big(r + \gamma\, f(s')\big) - f(s) \qquad a_i \leftarrow a_i + \alpha\,\delta\,x_i(s)$$

- $r$: score difference between two turns (the reward)
- $\gamma = 0.8$: discount factor
- $\alpha$: learning rate (`0.00005` during training, `0` once the weights are frozen)

A final update is also made at the **end of each game** (`final()`), so the big win/loss reward (±500) is learned too.

### 3. Alpha-Beta Minimax

Pac-Man (MAX) plays against **every ghost** (MIN), one after the other. Depth only increases once all ghosts have moved. Branches that can't change the decision are pruned with α/β bounds.

---

## 🔧 Technical challenges solved

| Problem | Symptom | Fix |
|---|---|---|
| Sign mismatch between formula and gradient | the ghost weight never converged | aligned the sign in both places |
| End-of-game reward never learned | win/death (±500) had no effect on the weights | added a TD update in `final()` |
| Weights exploding numerically | raw score as $x_3$ created a feedback loop | normalised $x_3$ (÷ 500) |

---

## 📊 Results

**Learned weights** after 1,000 training games:

| | $a_1$ (ghosts) | $a_2$ (food) | $a_3$ (score) | $C$ |
|---|---|---|---|---|
| value | 1.964 | 3.338 | 3.063 | 3.956 |

**Test with frozen weights** (`mediumClassic`, 100 games, random ghosts):

| Win rate | Average score |
|---|---|
| **76 %** (76/100) | **1052.6** |

### An interesting finding

The learned weight for ghost proximity is **positive**, which looks counter-intuitive at first. But $x_1$ counts *all* nearby ghosts, including **scared** ones, and eating a scared ghost is worth a lot of points. The agent learned that being near ghosts pays off on average, so it plays **opportunistically** rather than cautiously.

As a check, restricting $x_1$ to active ghosts only dropped the win rate to **0 %**, against 74–80 % for the mixed version.

---

## 🚀 Run it

This repository only contains **my agent** (`rlMinimaxAgents.py`). The Pac-Man engine is the UC Berkeley framework, which isn't included here.

1. Download the **Multi-Agent Search** project from [ai.berkeley.edu](http://ai.berkeley.edu) (Python 3).
2. Copy `rlMinimaxAgents.py` into the project folder, next to `pacman.py`.
3. Run:

```bash
# Play with the learned (frozen) weights
python pacman.py -p RLMinimaxAgent -l mediumClassic

# Evaluate over 100 games without graphics
python pacman.py -p RLMinimaxAgent -l mediumClassic -n 100 -q

# Train: enable learning with a non-zero learning rate
python pacman.py -p RLMinimaxAgent -l mediumClassic -n 1000 -q -a alpha=0.00005
```

Agent options (`-a`): `depth` (default `2`), `alpha` (default `0.0`), `discount` (default `0.8`).

Developed and tested on a Python 3 version of the framework used in class. The agent exposes both `getAction` and `get_action`, so it works with either naming convention.

---

## 🛣️ Possible improvements

- Add features that separate **active** and **scared** ghosts, with their own weights, so the agent can be bold *and* careful.
- Use a **distance-weighted** ghost feature instead of a simple count.
- Train on several layouts to make the weights more general.

---

## 🙏 Credits

The Pac-Man AI projects were developed at **UC Berkeley** ([ai.berkeley.edu](http://ai.berkeley.edu)) by John DeNero, Dan Klein and others. This repository only contains original work built on top of their framework.

Built by [mrus-lw](https://github.com/mrus-lw).
