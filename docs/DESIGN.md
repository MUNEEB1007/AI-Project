# Design document

## 1. Research question
Does **Multi-Horizon Goal-Aware Imagination** (imagine 3-5 steps ahead, score futures
by predicted reward minus remaining distance) improve planning over standard
**1-step imagination** with a learned transformer world model?

Secondary question (course brief): *does a more accurate world model necessarily lead
to better decisions?* (data-size study).

## 2. Papers and how they are used
| Paper | Venue | Use |
|---|---|---|
| STORM: Efficient Stochastic Transformer based World Models for RL | NeurIPS 2023 | **Implementation target** (simplified): transformer world model, learned dynamics, imagination |
| DreamerV3 | Nature 2025 | Motivation, imagination-based planning (literature review / discussion) |
| HarmonyDream: Task Harmonization Inside World Models | ICML 2024 | Related work (balancing observation vs. reward modelling), comparison, presentation |
| DIAMOND: Diffusion for World Modeling | NeurIPS 2024 | Related work, future work only |

Verify titles, authors and venues against the original papers before citing.

### What is simplified relative to STORM (state this in the report)
| STORM | STORM-Lite (ours) |
|---|---|
| Stochastic categorical latent (VAE) | **Deterministic** next-state prediction (no latent) |
| Image observations, CNN encoder | Small numeric **vector** state, linear embedding |
| Large transformer, Atari 100k | 2 layers, d_model 64, 4 heads, 10x10 grid world |
| Policy trained on imagined rollouts (actor-critic) | **Planning** (exhaustive action-sequence search) in imagination |
| GPU | CPU only |

This is a simplified, research-inspired adaptation, **not** a full reproduction.

## 3. Game environment (`storm_lite/env.py`) - multi-agent
* 10x10 grid, generated from an integer seed (reproducible; seeds 0-4 = training layouts,
  100-104 = unseen layouts). A wall column splits the map; its only opening is a **locked door**.
* **Two agents:** **A** (the AI under study) and **B** (a scripted **rival**). It is a race:
  key -> door -> goal. The first agent to reach the goal wins; if B wins, A loses (-10).
* **How the agents interact:**
  * *Competition* for the goal.
  * *Blocking*: two agents cannot occupy one cell.
  * *Sharing*: the key is not consumed (each agent picks it up for itself); once either agent opens
    the door it stays open for both, so A can free-ride on B opening it.
* **Rival B (scripted, not learned):** follows the shortest path to the key, then (with the key, or once the
  door is open) to the goal; each step it moves with probability 0.8 (random pauses) and 10% of its moves
  are random. It avoids traps and waits at closed gates. The learned world model must predict B's moves from observations.
* **Object types:** wall, key, locked door, goal, trap, gate (and the rival).
* **Dynamic events:** (1) two **gates** open/close on a timer (closed for `period/2` of every
  `period=6` steps); (2) **slip** (wind): with probability 0.1 A's action is replaced by a random one;
  (3) the **rival** moves on its own.
* Actions: Up, Down, Left, Right. Episode limit: 100 steps.
* Rewards (for A): step -0.1, key +2, door +2, goal +10, trap -5 (ends episode), rival wins -10 (ends episode).
* Success = A reaches the goal first. Failure = trap, rival wins, or timeout.
* Reset is reproducible: `env.reset(seed=..., options={"layout_seed": ...})`.

### State / observation vector (13 numbers)
`[x/9, y/9, has_key, door_open, sin(phase), cos(phase), rival_x/9, rival_y/9, rival_has_key, 4 neighbour codes / 7]`
* phase = gate timer position (t mod period); sin/cos make it continuous.
* neighbour codes = what is in the up/down/left/right cell (free, wall, door, trap, gate, key, goal, rival).
  The model needs them to learn collisions; they are part of the observation.
The vector contains **no layout id**, so the model must infer the map from what it sees.

> The master prompt's example state was `[x, y, has_key, door_open]`; we extend it with the gate
> phase, the rival and neighbour codes because the dynamic events and the second agent must be observable.
> Document this as a design choice. The master prompt also asked for no enemies and one agent; the
> rival was added at the students' request to make the game multi-agent.

### Actual dynamics vs. learned model
`env.py` is the real engine. The world model never reads it; it only sees (observation,
action, next observation, reward) tuples. `TrueModelPlanner` (Exp 3) uses the engine for imagination
(via `env.clone()`) and is the "known dynamics" reference.

## 4. Agents
| Agent | File | Notes |
|---|---|---|
| A* | `astar.py` | Time-expanded search over (x, y, key, door, gate phase); re-plans every step; ignores the rival |
| Q-learning | `qlearning.py` | Tabular, alpha 0.1, gamma 0.99, epsilon 1.0 -> 0.05; table per training layout; state includes rival stage and "rival near" |
| True-model planner | `planner.py` | Same planner as below, imagination = real simulator with slip off and a deterministic rival that moves every step |
| WM planner | `planner.py` | Imagination = learned transformer |

### World model (`worldmodel.py`)
`Embedding -> Transformer encoder (2 layers, d_model 64, 4 heads, FFN 128) -> heads`
* Input window: last **5** (observation, action) pairs (the last action is the candidate).
* Heads: next-observation delta, reward, done logit.
* Loss: MSE(delta x 5) + 20 x MSE(reward / 10) + BCE(done).
* Data: 5,000-20,000 transitions from 5 training layouts; half random policy, half
  epsilon-noisy A* (needed so the model sees key/door/goal events). Only used as data generator.
* Multi-step imagination is **autoregressive**: predicted observation is fed back as the next input.

### Learning-side study: loss balancing (HarmonyDream baseline + our variant)
A world model learns several things at once; if the loss is dominated by easy parts, hard but decision-relevant
parts (reward, the rival) are neglected. HarmonyDream (ICML 2024) learns the balance between observation and reward modelling.
We compare three training losses on the same data, same architecture, same seeds:

| Name | Mode | Tasks and weighting |
|---|---|---|
| **M0** | `fixed` | one hand-weighted sum: observation MSE + 20 x reward MSE + done BCE |
| **M1** | `harmony2` | HarmonyDream-style: two tasks, {observation (all dims), reward+done}, learned weights |
| **M2** | `harmony3` | **our variant**: three tasks, {own observation, reward+done, **rival** dims}, learned weights |

Learned weights ("harmonizer"). Checked against the paper (Ma et al., ICML 2024, arXiv 2310.00344v3, Eq. 5, via an automated fetch of the arXiv HTML; re-read the PDF before citing). The paper's loss terms are observation, reward and dynamics (KL); ours are the tasks below. The paper does not state the harmonizer's initial value or learning rate, so our sigma = 1 start and 10x learning rate are our own choices:
`L = sum_i L_i / sigma_i + log(1 + sigma_i)`, `sigma_i > 0` learnable per task; the log term keeps sigma from growing
without bound. The weights are 1/sigma_i; they start at 1 and are logged after training (`wm_training.csv`, `summary.md`).
Weights get 10x the network's learning rate so they can adapt within 60 epochs.

Difference from the paper: HarmonyDream balances observation vs reward for a Dreamer-style visual world model;
we apply the same idea to a tiny vector-state transformer, and our variant splits the *other agent* out as its own task.
Hypothesis (to be tested, not assumed): giving the rival its own learned weight lowers rival-prediction error and helps planning.

### Planner (the contribution)
For every action sequence of length H (4^H sequences, evaluated as one batch):
1. imagine H steps with the world model,
2. `score = sum_t gamma^t * predicted_reward_t  -  lam * remaining_distance(final predicted state)`,
3. execute the first action of the best sequence, then re-plan.

`remaining_distance` = Manhattan distance through the remaining stages (position -> key -> door -> goal).
gamma = 0.95, lam = 0.2 (fixed, not tuned per condition).

Variants: H in {1, 3, 5} x {reward-only, goal-aware}.
**Baseline = H=1.** **Proposed = H=3 (and 5), goal-aware.**
The 2x3 design separates the effect of the goal-aware term from the effect of depth.

## 5. Experiments and metrics
| Exp | Comparison | Metrics |
|---|---|---|
| 1 | A* | success rate, reward, steps |
| 2 | Q-learning (+ learning curve, sample efficiency) | success, reward, steps, env steps to 50% |
| 3 | True-model planner | same |
| 4 | WM 1-step vs 3-step vs 5-step, goal-aware vs reward-only | success, reward, steps, ms/step |
| 5 | Prediction accuracy | position error (cells), key/door accuracy, obs MSE at k = 1, 3, 5; reward MAE |
| 6 | Generalisation: unseen layouts, slip 0.3, gate period 4, **new rival behaviour** (moves every step, never random) | same, plus rival-win rate |
| RQ | data-size study (1k / 5k / 20k transitions) | prediction error vs success |

Seeds: 3 training seeds for Q-learning and the world model; 6 evaluation episodes per layout.
Same layouts, same episode seeds for every method, so comparisons are like-for-like.
Compute cost is reported (training seconds, ms planning time per step).

## 6. Known limitations (write these in the report)
* Deterministic model cannot represent slip/wind or the rival's random pauses exactly; it learns the expected outcome.
* The rival is scripted and does not learn; the multi-agent aspect is "model and plan against another agent",
  not multi-agent RL.
* Q-table is per layout; it cannot transfer to unseen layouts by construction.
* Manhattan distance ignores walls; deeper lookahead helps escape local dead ends.
* 5-step planning evaluates 1024 sequences per step (~200 ms on this CPU) and is evaluated on fewer runs.
* Small scale: 10x10 grid, 5 training layouts, 3 seeds. Results show trends, not general laws.
