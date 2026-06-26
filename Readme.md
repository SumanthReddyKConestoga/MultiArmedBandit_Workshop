# CSCN8020 — Week 6: Multi-Armed Bandits & Exploration Strategies

| | |
|---|---|
| **Student Name** | Sumanth Reddy Konannagari |
| **Student ID** | 9040660 |
| **Course** | CSCN8020 — Reinforcement Learning |
| **Week** | Week 6 — Learning Activity |
| **Topic** | Multi-Armed Bandits, ε-Greedy, Thompson Sampling |
| **Reference Repo** | https://github.com/ProfEspinosaAIML/MultiArmedBandit_Workshop |
| **Repository** | https://github.com/SumanthReddyKConestoga/MultiArmedBandit_Workshop |

---

## Project Summary

This repository contains my Week 6 learning activity for CSCN8020 — Reinforcement Learning. The exercise is based on the **Casino Challenge Multi-Armed Bandit Workshop** provided by the instructor. The notebook implements and compares exploration strategies (ε-greedy, decaying ε-greedy, and Thompson Sampling) on both a stationary and a non-stationary casino environment, generates leaderboard CSV submissions for both rounds, and includes detailed visualisations and written reflections.

The notebook also explicitly connects the **policy** and **randomness** concepts discussed in the Week 6 class slides to the implementation — showing exactly how π(a|s) and p(s', r|s, a) appear in code.

---

## What is the Multi-Armed Bandit Problem?

Imagine a casino with 10 slot machines. Each machine has a different (unknown) probability of paying out. You have a fixed number of pulls. The challenge: **how do you decide which machine to pull at each step to maximise your total winnings?**

This is the **Multi-Armed Bandit (MAB)** problem — one of the most fundamental problems in Reinforcement Learning. It isolates the **exploration-exploitation trade-off** in its purest form:

- **Exploit**: pull the machine you currently think is best (safe but may miss better options)
- **Explore**: try a random machine (risky but may discover a better option)

The MAB problem is Q-Learning with a single state. The same ε-greedy strategy used in the Taxi Q-Learning assignment (Assignment 2) applies here — the MAB problem strips away states and transitions so we can study exploration in isolation.

---

## Key Concepts from Week 6 Class

### 1. Policy — π(a|s)

In class, the policy was defined as a **state-dependent probability distribution over actions**:

$$\pi(a|s) = \text{probability of taking action } a \text{ in state } s$$

In the MAB problem (single state), the policy is simply a **distribution over arms**. Every exploration strategy in this notebook IS a different policy:

| Strategy | Policy Type | Description |
|---|---|---|
| ε = 0.0 (Pure Greedy) | Deterministic | Always picks argmax Q — no randomness |
| ε-Greedy (fixed) | Stochastic | 1−ε on best arm, ε/k on each other arm |
| Decaying ε-Greedy | Time-varying stochastic | Starts random, becomes greedy over time |
| Thompson Sampling | Fully stochastic | Samples from Beta posteriors — no fixed ε |

### 2. Randomness — p(s', r | s, a)

The class slides defined the transition probability as the probability of the next state and reward given the current state and action. In the MAB problem, randomness appears in two places:

- **Reward randomness**: R ~ Bernoulli(p_a). The same arm pulled twice may give different rewards.
- **Policy randomness**: With probability ε, the agent selects a random arm.

In Round 2, there is a third layer: the **environment itself drifts** via a Gaussian random walk — the true reward probabilities change at each step.

---

## Workshop Structure

### Round 1 — Stationary Casino

10 arms with **fixed** hidden reward probabilities. The environment seed (SEED_ENV = 42) is the same for all students. The agent must discover the best arm purely through trial and error.

**My strategy:** ε = 0.05 (low exploration, high exploitation)

**Reasoning:** With 10 arms and 2000 steps, 5% exploration provides roughly 100 random pulls — enough to sample each arm about 10 times and identify the best one. The remaining 1900 steps exploit the identified best arm. Low ε is optimal in a stationary environment once the best arm is found.

**Leaderboard submission:** `submissions_round1.csv`

---

### Round 2 — Non-Stationary Casino

The true reward probabilities **drift over time** via a Gaussian random walk. The best arm at step 1 may not be the best arm at step 2000.

**Why sample averaging fails here:**
The incremental sample average gives equal weight to all past observations — including very old ones from when the environment was different. This makes it slow to adapt.

**Why constant step-size α helps:**
Constant α produces an exponentially weighted moving average — recent rewards are weighted more than old ones. The agent can track a changing environment.

$$Q(a) \leftarrow Q(a) + \alpha [R - Q(a)]$$

**My strategy:** ε = 0.1, α = 0.1

**Leaderboard submission:** `submissions_round2.csv`

---

## Notebook Contents

| Section | What it covers |
|---|---|
| **1. Introduction** | MAB problem explained, connection to Q-Learning and Assignment 2 |
| **2. Today's Class — Randomness and Policy** | Connects class slides (π(a\|s), p(s',r\|s,a)) to this notebook's implementation |
| **3. Environment Setup** | Imports, plot style, stationary bandit environment creation |
| **4. Round 1 — Stationary Casino** | Agent implementation, competition entry (ε=0.05), CSV submission, 3 plots |
| **5. ε Analysis** | 6 epsilon values compared — why ε matters, cumulative reward curves and bar chart |
| **6. Round 2 — Non-Stationary Casino** | Non-stationary environment, constant-α agent, competition entry, CSV submission |
| **7. Why Constant-α Helps** | Sample average vs 4 alpha values — mathematical explanation, 2 comparison plots |
| **8. Thompson Sampling (Bonus)** | Beta posterior implementation, comparison vs ε-greedy, convergence analysis |
| **9. Decaying ε** | Decaying epsilon vs fixed epsilon comparison with schedule visualisation |
| **10. Reflections** | 4 written reflections connecting results to real-world (A/B testing, ads, routing) |
| **11. Final Summary** | All strategies compared in one plot and bar chart |
| **12. Conclusion** | Summary of findings + Sutton & Barto reference |

---

## Plots Generated

| File | Description |
|---|---|
| `plot_policy_distributions.png` | Policy as a distribution over arms at 3 training stages × 3 epsilon values (class concept visualised) |
| `plot_reward_randomness.png` | Bernoulli reward randomness demonstration — p(r\|a) from class slides |
| `plot_round1_results.png` | Round 1: cumulative reward vs optimal, arm pull frequency, Q vs true means |
| `plot_epsilon_comparison.png` | 6 epsilon values compared — cumulative curves + total reward bar chart |
| `plot_round2_results.png` | Round 2: drifting true means, cumulative reward, rolling average (adaptation view) |
| `plot_alpha_comparison.png` | Sample average vs constant-α — full training and late-training adaptation view |
| `plot_thompson_sampling.png` | Thompson Sampling vs ε-greedy — cumulative reward + Beta posterior estimates |
| `plot_decaying_epsilon.png` | Decaying ε vs fixed ε — cumulative reward + epsilon schedule |
| `plot_final_summary.png` | All strategies on one plot + total reward bar chart |

---

## CSV Leaderboard Files

| File | Contents |
|---|---|
| `submissions_round1.csv` | My Round 1 entry: name, strategy (ε=0.05), steps, seed, total reward, avg reward |
| `submissions_round2.csv` | My Round 2 entry: name, strategy (ε=0.1, α=0.1), steps, seed, drift_scale, total reward |

---

## How to Run

### Step 1 — Clone the repository

```bash
git clone https://github.com/SumanthReddyKConestoga/MultiArmedBandit_Workshop.git
cd MultiArmedBandit_Workshop
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install numpy==2.4.4 matplotlib==3.10.8 pandas==3.0.2 notebook==7.4.4 ipykernel==6.29.5 --no-cache-dir
```

Or using the requirements file:

```bash
pip install -r requirements.txt --no-cache-dir
```

### Step 4 — Launch Jupyter

```bash
jupyter notebook CSCN8020_Week6_MAB_Exercise.ipynb
```

### Step 5 — Run

In Jupyter: **Kernel → Restart & Run All**

The notebook runs top to bottom without errors. All 9 plots are saved as PNG files. Both CSV leaderboard files are generated automatically.

> **Expected runtime:** under 60 seconds.

---

## Strategies Summary

| Strategy | ε | α | Environment | Total Reward (2000 steps) |
|---|---|---|---|---|
| Pure Greedy | 0.0 | — | Stationary | Depends on luck |
| ε-Greedy | 0.01 | — | Stationary | High if lucky early |
| **ε-Greedy (My R1)** | **0.05** | **—** | **Stationary** | **Near-optimal** |
| ε-Greedy | 0.1 | — | Stationary | Good baseline |
| ε-Greedy | 0.3 | — | Stationary | Lower — too much exploration |
| ε-Greedy | 0.5 | — | Stationary | Poor — half of pulls wasted |
| Decaying ε | 0.5→0.01 | — | Stationary | Good — explore then exploit |
| Thompson Sampling | Auto | — | Stationary | Excellent — no tuning needed |
| **ε + Constant-α (My R2)** | **0.1** | **0.1** | **Non-Stationary** | **Tracks drift** |
| Sample Average | 0.1 | N/A | Non-Stationary | Lags behind drift |

---

## Key Findings

- In a **stationary environment**, lower ε is better once the agent has enough pulls to identify the best arm. ε = 0.05 outperformed ε = 0.1, 0.3, and 0.5 in a 2000-step, 10-arm game.
- In a **non-stationary environment**, constant step-size α is essential. Sample averaging anchors estimates to the past and fails to track drifting reward probabilities.
- **Thompson Sampling** requires no ε tuning — it naturally explores uncertain arms (wide Beta distributions) and exploits confident ones (narrow Beta distributions). It matches or outperforms well-tuned ε-greedy.
- The **optimal ε depends on problem parameters** — number of arms, number of steps, and reward gap. There is no universally optimal ε.

---

## Connection to Assignment 2 — Q-Learning

| MAB (This Exercise) | Q-Learning (Assignment 2) |
|---|---|
| No states — one decision context | 500 states — context changes each step |
| Q(a) — value per arm | Q(s,a) — value per state-action pair |
| R ~ Bernoulli(p) — immediate reward | R + γ·max Q(s',a') — discounted future reward |
| ε-greedy selects arm | ε-greedy selects action in each state |
| Constant-α tracks non-stationary arms | Constant-α used in continuing tasks |
| Thompson Sampling — Beta posteriors | Bayesian RL — generalisation of Thompson Sampling |

The MAB problem is Q-Learning reduced to its simplest form. Every concept here scales directly to the full RL setting.

---

## Reference

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
Chapter 2 — Multi-armed Bandits.

---

## Academic Integrity

AI tools were used to support development and formatting. All code, analysis, visualisations, reflections, and written explanations represent the student's own understanding of the Multi-Armed Bandit problem and reinforcement learning exploration strategies.
