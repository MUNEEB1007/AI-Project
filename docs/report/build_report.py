"""Builds docs/report/report.html (Word then converts it to .docx/.pdf via build_docx.ps1).
Run from the project root after make_figures.py."""
import os

FIG = os.path.abspath(os.path.join("docs", "report", "figures"))
from PIL import Image

H = []
_t, _f = [0], [0]


def add(s):
    H.append(s)


def p(text, cls="b"):
    add(f'<p class="{cls}">{text}</p>')


def h1(t):
    add(f"<h1>{t}</h1>")


def h2(t):
    add(f"<h2>{t}</h2>")


def img(name, width_cm):
    w, h = Image.open(os.path.join(FIG, name)).size
    wpx = width_cm / 2.54 * 96
    src = "file:///" + (FIG + "/" + name).replace("\\", "/")
    return f'<img src="{src}" width="{int(wpx)}" height="{int(wpx*h/w)}">'


def figure(name, width_cm, caption):
    _f[0] += 1
    add(f'<p class="fig">{img(name, width_cm)}</p><p class="cap"><b>Figure {_f[0]}.</b> {caption}</p>')


def eq(name, width_cm, n):
    add(f'<table class="eq" cellspacing="0" cellpadding="0"><tr><td width="92%" align="center">{img(name, width_cm)}</td>'
        f'<td width="8%" align="right" valign="middle">({n})</td></tr></table>')


def table(caption, head, rows, bold_rows=(), align=None, widths=None, note=None, small=False):
    """Booktabs style: thick top and bottom rule, thin rule under the header, no vertical rules."""
    _t[0] += 1
    n = len(head)
    align = align or ["left"] + ["center"] * (n - 1)
    add(f'<p class="cap tcap"><b>Table {_t[0]}.</b> {caption}</p>')
    add('<table class="bt" cellspacing="0" cellpadding="0" align="center">')
    add("<tr>" + "".join(
        f'<td class="th" align="{align[i]}"' + (f' width="{widths[i]}"' if widths else "") + f"><b>{c}</b></td>"
        for i, c in enumerate(head)) + "</tr>")
    for ri, r in enumerate(rows):
        last = ri == len(rows) - 1
        cells = []
        for i, c in enumerate(r):
            c = f"<b>{c}</b>" if ri in bold_rows else c
            cells.append(f'<td class="{"tdl" if last else "td"}" align="{align[i]}">{c}</td>')
        add("<tr>" + "".join(cells) + "</tr>")
    add("</table>")
    if note:
        add(f'<p class="note">{note}</p>')
    else:
        add('<p class="note">&nbsp;</p>')


# ------------------------------------------------------------------ title
add('<p class="title">Goal-Aware Imagination with a Transformer World Model:<br>Fixing Wall Errors for Planning in a Two-Agent Key&ndash;Door Race</p>')
add('<p class="auth">Muneeb Ul Hasnain (26K-7611), Abdul Waris Khan (26K-7617)<br>National University of Computer and Emerging Sciences</p>')

h1("Abstract")
p("We study planning with a learned world model in a 10&times;10 two-agent game in which an agent must pick up a key, open a "
  "door and reach a goal before a rival, while gates open and close and actions sometimes slip. Our model, STORM-Lite, "
  "is a small deterministic transformer trained with the rectified loss weighting of HarmonyDream (Ma et al., ICML 2024). The agent "
  "plans by imagining all action sequences up to a short horizon and executing the first action of the best one. "
  "The baseline wins only 19.0% of games on training layouts and 2.0% on unseen layouts, against 60.0% and 48.0% for A*. "
  "Diagnosis shows the cause: the model predicts a step <i>through</i> a wall in 55.5% of wall-facing transitions, so the planner "
  "wastes 28% of its steps. Four targeted changes (one-hot neighbour cells, oversampling of blocked moves, 50 training layouts, and a "
  "wall-aware distance in the planner score) raise success to 58.0% and 42.7% (paired gains +0.390 and +0.407, 95% CIs excluding zero) and cut the "
  "wall error to 1.0%. The HarmonyDream-style loss, a rival-prediction task, a multi-step loss, deeper lookahead and ensembles did not help "
  "in this setting. The wall-aware distance uses the known map, and we say so wherever it matters. Everything, including a 54-configuration "
  "search, was trained and run on a CPU-only laptop.")

h1("1. Introduction and Problem Statement")
p("Model-based reinforcement learning replaces costly interaction with the environment by interaction with a learned model [5, 7]. "
  "Dreamer-style agents learn a latent world model and train a policy inside it [2, 7, 8]; STORM replaces the recurrent core with a "
  "transformer [3]; HarmonyDream observes that the model's several loss terms (observation, reward, ...) can compete, and balances them with "
  "learned, loss-scale-aware weights [1]. These papers evaluate on Atari and control benchmarks with GPU-scale compute.")
p("This project asks a smaller and more concrete question: <i>what happens when a small transformer world model with HarmonyDream's loss "
  "balancing is used for planning in a game with walls, moving gates, random slips and an opponent, and how can its failures be fixed?</i> "
  "The task is a race: the agent wins only if it reaches the goal before the rival. Random exploration gives few wins, so the model must be accurate "
  "exactly where it matters.")
p("<b>Contributions.</b>")
add('<ol class="b">'
    "<li><b>A game testbed</b> with seven cell/entity kinds (wall, key, door, trap, gate, goal, rival), three dynamic events (cycling gates, action slip, "
    "a reactive rival), reference agents (A*, Q-learning, known-model planner) and paired, seeded evaluation.</li>"
    "<li><b>STORM-Lite</b>, a small transformer world model with a HarmonyDream-style rectified loss and a goal-aware imagination planner, "
    "with an honest benchmark of four loss variants (fixed, rectified, +rival task, +multi-step).</li>"
    "<li><b>A diagnosis and a fix.</b> We locate the planner's failure in wall-collision prediction errors and remove most of it with four changes, "
    "each tested alone and together with paired bootstrap confidence intervals; negative results are reported.</li>"
    "<li><b>Training on a CPU.</b> The whole pipeline, from data collection to model training, the 54-configuration validation search and the final test, "
    "runs on a CPU-only laptop. The largest model trains in 337 s, a one-step planning decision costs about 3 ms, and the full search plus final test "
    "took 168.5 minutes, so the approach is reproducible without a GPU.</li></ol>")

h1("2. Related Work and Literature Review")
p("<b>World models and imagination.</b> Ha and Schmidhuber [5] showed that an agent can be trained inside a learned model; PlaNet [6] planned in latent space "
  "with a recurrent state-space model, and Dreamer [7] learned a policy by backpropagating through imagined rollouts. DreamerV2 [2] introduced discrete "
  "latents and reached human-level Atari performance; DreamerV3 [8] added normalisation tricks that let one set of hyper-parameters work across many domains. "
  "All use a recurrent (GRU-based) state-space model.")
p("<b>Transformer world models.</b> STORM [3] models trajectories with a transformer over stochastic discrete latents and combines reconstruction, "
  "reward, termination and KL terms with fixed weights (&beta;<sub>1</sub>=0.5, &beta;<sub>2</sub>=0.1 in the paper). Our model is far smaller and deterministic, "
  "works on a 13-number state, and does not train an actor-critic; it plans instead.")
p("<b>Loss balancing.</b> HarmonyDream [1] argues that the observation loss often dominates reward learning in visual tasks and proposes a rectified weighting "
  "<i>L<sub>i</sub>/&sigma;<sub>i</sub> + log(1+&sigma;<sub>i</sub>)</i> with learned scales. The authors note the method is empirical and that the loss scale is only a rough "
  "guide; gains are small on easy control tasks. We implement the loss weighting only; we do not reproduce the paper's Dreamer agent or its benchmarks.")
p("<b>Planning and model errors.</b> Model-predictive planning in learned models [10, 11] is known to suffer from compounding model error; ensembles are a standard "
  "remedy [11], which we test. MuZero [12] plans with a learned model by tree search. Classical A* [14] and tabular Q-learning [15] serve as our non-learned "
  "references. Our contribution is not a new algorithm but a controlled diagnosis of when a HarmonyDream-weighted model fails as a planner, and which small changes fix it.")

h1("3. Game Environment and Problem Formulation")
figure("fig_game.png", 6.2, "The game: a 10&times;10 grid with walls, key, door, traps, gates (open/closed), the goal and the rival.")
p("The agent starts in a random free cell of a 10&times;10 grid. It must collect the key, open the locked door (by walking into it with the key) and reach the goal. "
  "Three traps and two gates are placed per layout; gates are closed for the first 3 steps of every 6-step period. An episode lasts at most 100 steps. "
  "Each action (up, down, left, right) is replaced by a random action with probability 0.1 (slip). The rival follows a BFS shortest path, moves with probability 0.8, "
  "makes 10% random moves, shares the key and the door, and heads for the goal once the door is open. Winning means reaching the goal first.")
p("Formally this is a partially hand-designed Markov decision process with state <i>s<sub>t</sub></i> (agent, key, door, gate phase and the rival) and the 13-number observation "
  "described in Section 4. Layouts are drawn by seed: training layouts 0&ndash;4, unseen test layouts 100&ndash;104, validation layouts 50&ndash;54, and 50 diverse "
  "layouts (0&ndash;49) for the improved model's data.")
table("Reward function.", ["Event", "Reward"],
      [["Each step", "&minus;0.1"], ["Pick up key", "+2"], ["Open door", "+2"], ["Reach goal first", "+10"], ["Step on trap", "&minus;5"],
       ["Rival reaches goal first", "&minus;10"]], widths=[200, 100])

h1("4. State Representation and World-Model Architecture")
p("<b>Observation.</b> 13 numbers: agent position (x, y), has-key, door-open, sine and cosine of the gate phase, rival position (x, y), rival-has-key, and four numbers coding "
  "the neighbouring cells (up, down, left, right). The improved model replaces the four codes by one-hot vectors and adds a one-hot of the cell the chosen action would "
  "walk into, which makes a wall directly visible.")
figure("fig_architecture.png", 16.0, "STORM-Lite unrolled over time (drawn in the style of STORM's Fig. 2). The transformer reads the last five (state, action) pairs; "
       "during planning its predicted state is fed back as the next input.")
p("<b>Transformer.</b> The input is a window of the last 5 steps; each step is the state concatenated with a one-hot action. At the start of an episode the missing steps "
  "are padded: the first state is copied and the action is marked &minus;1 (padding). Inputs are embedded into 64 dimensions with a learned positional embedding and passed "
  "through two stacked (not looped) encoder layers with 4 attention heads, a feed-forward width of 128, no dropout and no causal mask. Three linear heads read the last position and "
  "output the next-state change, the reward and a done logit. The model is deterministic:")
eq("eq_pred.png", 11.5, 1)
p("<b>Loss.</b> With the HarmonyDream-style rectification (M1), each task <i>i</i> has a learnable scale &sigma;<sub>i</sub> and the total loss is")
eq("eq_m1.png", 10.5, 2)
p("The optimal scale follows from setting the gradient of the expected loss to zero:")
eq("eq_opt.png", 14.5, 3)
eq("eq_sigma.png", 6.5, 4)
p("For example, an expected loss of 1 gives &sigma;*=1.618 and a weight of 0.62, while an expected loss of 0.02 gives &sigma;*=0.152 and a weight of 6.59: "
  "tasks with small loss receive large weights. We initialise &sigma; at 1 and use a 10&times; learning rate for it (our choices). We train four variants: "
  "<b>M0</b> fixed weights; <b>M1</b> the rectified loss over two tasks (observation, reward+done); <b>M2</b> M1 plus the rival position as a third task; and <b>M3</b> M1 plus a multi-step rollout loss (K=3):")
eq("eq_ms.png", 10.5, 5)

h1("5. Learning-Based AI Agent and Planning Methodology")
p("<b>Planner.</b> At each step the agent enumerates all 4<sup>H</sup> action sequences, rolls the world model forward for H steps, and scores each sequence")
eq("eq_score.png", 12.5, 6)
p("where <i>d</i> is the remaining Manhattan distance through key, door and goal (the goal-aware term) and &gamma;=0.95, &lambda;=0.2. Only the first action of the best sequence "
  "is executed and the agent re-plans at the next step; the policy is therefore implicit (as in model-predictive control) and no actor-critic is trained. A &ldquo;reward-only&rdquo; "
  "variant drops the distance term. The known-model planner uses the same procedure with the real simulator instead of the learned model.")
p("<b>Improvements.</b> Table 2 lists the changes. Besides the one-hot input described above, we (i) oversample blocked and rare transitions (weight 4) so that the model sees wall "
  "collisions often; (ii) train on 50 layouts (40,000 transitions) instead of 5 (20,000); (iii) keep a 6-step bump memory of cells the agent failed to enter; and (iv) replace the "
  "Manhattan distance by a wall-aware BFS distance computed on the known map (capped at 50). An optional rule filter forbids actions the observation shows to be blocked, and an optional "
  "K=3 bootstrap ensemble adds an uncertainty penalty.")
table("Components of the baseline and of the improved agent. &ldquo;Known map&rdquo; marks the use of information the learned model does not provide.",
      ["Component", "Baseline (V0)", "Improved"],
      [["Neighbour-cell input", "numeric code", "one-hot, plus one-hot of target cell"],
       ["Training layouts / data", "5 layouts, 20,000", "50 layouts, 40,000"],
       ["Training sampling", "uniform", "4&times; weight on blocked / rare transitions"],
       ["Planner distance <i>d</i>", "Manhattan", "BFS around walls (known map)"],
       ["Bump memory", "none", "6 steps (V1 only; off in final)"],
       ["Loss weighting", "HarmonyDream-style (M1)", "same"]],
      align=["left", "left", "left"], widths=[130, 130, 190])

h1("6. Research Reproduction and Benchmark Algorithms")
p("We did not reproduce HarmonyDream's Atari or DMC results: they need GPU-scale compute and visual inputs. What we reproduce is the mechanism, the rectified loss weighting, "
  "inside our own model, and we compare it with a fixed-weight model (M0) on our task. Three non-learned references frame the results: <b>A*</b> with the true map and dynamics "
  "(an upper-bound-like reference, blind to the rival and to slips), <b>tabular Q-learning</b> trained for 8,000 episodes per layout (it cannot transfer to new layouts), and the "
  "<b>known-model planner</b> (the same imagination planner with the true simulator, which isolates the effect of model error from the effect of planning).")
table("Initial benchmark, success rate (3 seeds, 6 episodes per layout). Success = reaching the goal before the rival.",
      ["Method", "Train layouts", "Unseen layouts"],
      [["A*", "0.57", "0.43"], ["Q-learning", "0.38", "0.00"], ["Known model, 3-step", "0.60", "0.33"], ["Learned model M0, 1-step", "0.29", "0.02"]],
      widths=[200, 100, 100])
figure("fig_benchmark.png", 15.0, "(a) Initial benchmark. (b) Q-learning training curve (3-seed mean, 500-episode moving average): it learns the five training layouts but cannot transfer.")

h1("7. Experimental Setup")
p("<b>Data and training.</b> The world model is trained on random-policy transitions (20,000 on 5 layouts; 40,000 on 50 layouts for the improved variants) on a CPU with PyTorch. "
  "<b>Evaluation.</b> Every method is evaluated on identical episode seeds (test seeds 12345+1000&middot;layout+episode; validation seeds 777+), so comparisons are paired. "
  "Confidence intervals are paired bootstrap 95% intervals over episodes; there are three training seeds. The final test used 100 episodes per layout set for train and unseen, "
  "and 50 for the other conditions, per seed. <b>Selection.</b> The 54 candidate configurations were scored on validation layouts only (objective = mean of validation-train and "
  "validation-unseen success); the test set was run once afterwards.")
table("Test conditions.", ["Condition", "Layouts", "Change from default"],
      [["Train layouts", "0&ndash;4", "none"], ["Unseen layouts", "100&ndash;104", "layouts not used for training"],
       ["High slip", "train", "higher action-slip probability"], ["Fast gates", "train", "gates change phase faster"],
       ["Fast rival", "train", "rival moves faster / more often"]],
      align=["left", "left", "left"], widths=[110, 100, 200])

h1("8. Results and Comparative Analysis")
h2("8.1 Initial findings: horizon, score and loss variants")
p("With the baseline model, deeper imagination made things worse: success on training layouts falls from 0.29 at H=1 to 0.10 at H=3 and 0.03 at H=5, while the known-model planner "
  "benefits from lookahead (0.60 at H=3). A reward-only score reaches 0.00 at every horizon, so the goal-aware distance term is essential. Among loss variants, fixed weights (M0) were best; "
  "the HarmonyDream-style loss (M1), the rival task (M2) and the multi-step loss (M3) were all lower (Table 5, Figure 4b). The rival task gave a modest reduction of rival-position error "
  "(Figure 5a), and more data lowered prediction error without improving planning (Figure 5b): prediction error and planning success are different things.")
table("Loss variants: planning success (train layouts, 1-step / 3-step) and rival-position error at k=1/3/5 (cells).",
      ["Variant", "Success 1-step", "Success 3-step", "Rival err. k=1", "k=3", "k=5"],
      [["M0 fixed", "<b>0.29</b>", "<b>0.10</b>", "0.792", "1.401", "1.807"], ["M1 rectified", "0.19", "0.04", "0.785", "1.388", "1.810"],
       ["M2 + rival task", "0.16", "0.04", "<b>0.733</b>", "<b>1.280</b>", "<b>1.671</b>"], ["M3 + multi-step", "0.09", "0.01", "0.799", "1.329", "1.700"]],
      widths=[110, 80, 80, 80, 50, 50])
figure("fig_horizon_loss.png", 15.0, "(a) Success against imagination horizon: deeper lookahead hurts the learned model but helps the true model; reward-only fails. (b) Success of the four loss variants.")
figure("fig_error.png", 15.0, "(a) Rival-position error grows with prediction horizon; the rival task (M2) gives the lowest error. (b) 3-step error and success against data size (2 seeds).")

h2("8.2 Diagnosis: the model walks through walls")
p("Replaying failed games shows the agent pressing against walls. We measured, on wall-facing transitions, how often the model predicts a successful move, and on free transitions how often it is correct "
  "(Table 6). The baseline predicts a move through the wall in 55.5% of cases. The baseline wastes 28% of its steps on moves that do nothing (Figure 6b).")
table("Wall-collision physics: wall-facing transitions wrongly predicted as moves (lower is better), and correct free-move predictions.",
      ["Model", "Wall error (%)", "Free moves correct (%)"],
      [["Baseline", "55.5", "96.3"], ["+ oversampling", "31.6", "90.2"], ["50 layouts + oversampling", "14.0", "91.2"], ["One-hot input", "9.0", "98.1"],
       ["One-hot + oversampling", "4.9", "95.6"], ["One-hot + oversampling + 50 layouts", "<b>1.0</b>", "97.6"]],
      widths=[210, 90, 120])
figure("fig_diagnosis.png", 15.0, "(a) Wall error by model. (b) Share of wasted (no-effect) steps on training layouts.")

h2("8.3 Single-change ablation")
p("Table 7 and Figure 7 test each change alone on the baseline. The wall-aware distance (V2) is the largest single gain, +0.167 train and +0.117 unseen; bump memory and oversampling help on training "
  "layouts but their unseen gains are not distinguishable from zero. Combinations help less than the best single change in this study (V12, V4), which tells us the pieces interact.")
table("Single-change ablation (paired change versus V0, 95% CI; 3 seeds).",
      ["Variant", "Train", "Change", "Unseen", "Change", "Wasted"],
      [["V0 baseline", "0.190", "&ndash;", "0.020", "&ndash;", "28%"], ["V1 + bump memory", "0.263", "+0.073 [0.023, 0.120]", "0.027", "+0.007 [&minus;0.017, 0.030]", "15%"],
       ["V2 + wall distance", "<b>0.357</b>", "<b>+0.167 [0.110, 0.223]</b>", "<b>0.137</b>", "<b>+0.117 [0.077, 0.160]</b>", "14%"],
       ["V12 = V1 + V2", "0.323", "+0.133 [0.080, 0.187]", "0.110", "+0.090 [0.053, 0.130]", "10%"],
       ["V3 + oversampling", "0.280", "+0.090 [0.037, 0.143]", "0.033", "+0.013 [&minus;0.013, 0.040]", "24%"],
       ["V4 = V3 + V1 + V2", "0.310", "+0.120 [0.063, 0.177]", "0.080", "+0.060 [0.027, 0.093]", "10%"]],
      widths=[100, 50, 120, 50, 120, 50])
figure("fig_forest.png", 15.0, "Paired change in success rate against the baseline with 95% bootstrap CIs. Intervals that cross zero are not distinguishable from no effect.")

h2("8.4 Final test of the selected configuration")
p("The configuration with the best validation objective (0.717) was one-hot input, 4&times; oversampling and 50 layouts, with the wall-aware distance and 1-step planning. "
  "It was tested once. Success rises from 0.190 to 0.580 on training layouts and from 0.020 to 0.427 on unseen layouts, and improves in every condition (Table 8, Figure 8). It reaches the level of "
  "A* and the known-model planner on training layouts and fast gates, but stays below them on unseen layouts and fast rival. The best <i>purely learned</i> configuration, which does not use the known-map distance, "
  "reaches only 0.263 / 0.027.")
table("Final test, success rate (3 seeds) and paired change of the improved agent against the baseline.",
      ["Method", "Train", "Unseen", "High slip", "Fast gates", "Fast rival", "Wasted"],
      [["Baseline (M1)", "0.190", "0.020", "0.140", "0.167", "0.127", "28%"], ["Improved (ours)", "<b>0.580</b>", "<b>0.427</b>", "<b>0.353</b>", "<b>0.580</b>", "<b>0.313</b>", "7%"],
       ["Improved + rule filter", "0.577", "0.367", "0.353", "0.580", "0.427", "2%"], ["Best purely learned", "0.263", "0.027", "0.180", "0.253", "0.073", "15%"],
       ["Q-learning", "0.350", "0.000", "0.220", "0.307", "0.320", "15%"], ["Known model, 3-step", "0.570", "0.440", "0.420", "0.600", "0.480", "8%"],
       ["A*", "0.600", "0.480", "0.380", "0.580", "0.420", "11%"],
       ["Change, improved vs. baseline", "+0.390", "+0.407", "+0.213", "+0.413", "+0.187", "&ndash;"]],
      widths=[150, 50, 50, 55, 55, 55, 50],
      note="95% CIs of the paired change: train [0.333, 0.443], unseen [0.350, 0.467], high slip [0.140, 0.293], fast gates [0.333, 0.493], fast rival [0.120, 0.260].")
figure("fig_final.png", 15.5, "Final test across the five conditions. The improved agent closes most of the gap to A* and to the known-model planner.")

h1("9. Discussion and Limitations")
p("<b>What the results say.</b> The planner failed because its model was wrong at the walls, not because planning or the loss weighting was wrong: the known-model planner with the same code reaches 0.57&ndash;0.60. "
  "Making walls visible, frequent and varied in the data removes most wall errors and recovers most of the lost success. In this small setting the HarmonyDream-style weighting was not better than fixed weights; "
  "this does not contradict the paper, which targets visual world models and acknowledges that gains are small on easy tasks.")
p("<b>Limitations.</b> (1) The best result uses a wall-aware distance computed on the <i>known</i> map; without it the learned agent reaches 0.263 / 0.027. (2) The configuration was chosen from 54 candidates on validation episodes; "
  "validation success (0.587 / 0.847) was much higher than test success, so the validation layouts are easier, and A* was not measured on them. (3) Few layouts (5 train, 5 unseen): "
  "unseen results depend on those five maps. (4) The rival and the gate rules are hand-written, and the model is deterministic, so it cannot represent the slip. (5) Reference list entries 4&ndash;7 and 9&ndash;17 were written from memory and should be checked against the originals. "
  "(6) Ensembles (0.68&ndash;0.71 on validation) did not beat a single model (0.717) and cost 2.4&times; the time per step (7.4 ms against 3.1 ms).")

h1("10. Proposed Improvement and Future Work")
p("The most useful next step is to remove the known-map assumption: learn a map (or a wall-aware value function) from the model's own transitions, so that the distance term needs no outside information. "
  "Second, a stochastic model (as in STORM and Dreamer) could represent slip and rival randomness, and make an uncertainty-aware planner meaningful. Third, test on many more layouts and add a rival-aware score so that "
  "the planner reasons about the race, not only the path. Finally, check whether HarmonyDream's weighting helps in larger, visual versions of this game, where its assumptions hold better.")

h1("11. Conclusion")
p("A small transformer world model with HarmonyDream-style loss balancing planned poorly in a key&ndash;door race because it predicted moves through walls. Four targeted changes raised success from "
  "0.19 to 0.58 on training layouts and from 0.02 to 0.43 on unseen layouts, near A* (0.60 and 0.48), with paired confidence intervals that exclude zero. The best result relies on a known-map distance, "
  "the loss-weighting, rival-task, multi-step and ensemble ideas did not help here, and the whole study was trained and run on a CPU-only laptop in under three hours of search time.")

h1("References")
refs = [
    "Ma, H., Wu, J., Feng, N., Xiao, C., Li, D., Hao, J., Wang, J., Long, M. HarmonyDream: Task Harmonization Inside World Models. ICML 2024.",
    "Hafner, D., Lillicrap, T., Norouzi, M., Ba, J. Mastering Atari with Discrete World Models. ICLR 2021 (DreamerV2).",
    "Zhang, W., Wang, G., Sun, J., Yuan, Y., Huang, G. STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning. NeurIPS 2023.",
    "Sutton, R. S., Barto, A. G. Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.",
    "Ha, D., Schmidhuber, J. World Models. arXiv:1803.10122, 2018.",
    "Hafner, D., et al. Learning Latent Dynamics for Planning from Pixels. ICML 2019 (PlaNet).",
    "Hafner, D., Lillicrap, T., Ba, J., Norouzi, M. Dream to Control: Learning Behaviors by Latent Imagination. ICLR 2020.",
    "Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. Mastering Diverse Domains through World Models. arXiv:2301.04104 (DreamerV3).",
    "Kaiser, L., et al. Model-Based Reinforcement Learning for Atari. ICLR 2020 (SimPLe).",
    "Janner, M., Fu, J., Zhang, M., Levine, S. When to Trust Your Model: Model-Based Policy Optimization. NeurIPS 2019.",
    "Chua, K., Calandra, R., McAllister, R., Levine, S. Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models. NeurIPS 2018.",
    "Schrittwieser, J., et al. Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model. Nature 588, 2020 (MuZero).",
    "Vaswani, A., et al. Attention Is All You Need. NeurIPS 2017.",
    "Hart, P. E., Nilsson, N. J., Raphael, B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths. IEEE Trans. SSC 4(2), 1968.",
    "Watkins, C. J. C. H., Dayan, P. Q-learning. Machine Learning 8, 1992.",
    "Efron, B., Tibshirani, R. J. An Introduction to the Bootstrap. Chapman &amp; Hall, 1993.",
    "Paszke, A., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019.",
]
for i, r in enumerate(refs, 1):
    add(f'<p class="ref">[{i}]&nbsp;&nbsp;{r}</p>')

h1("Appendix A. Reproducing the results")
p("Code, logs and the comparison app are in the project folder. Commands (run from the project root): "
  "<span class='mono'>python -m storm_lite.run_experiments --preset full</span> (initial benchmark), "
  "<span class='mono'>python -m storm_lite.run_generalization_ablation</span> (ablation), "
  "<span class='mono'>python -m storm_lite.auto_improve</span> (validation search and final test), "
  "<span class='mono'>python -m storm_lite.arena</span> (interactive comparison). All tables above are copied from <span class='mono'>results/*/summary.md</span>.")

CSS = """
body{font-family:'Times New Roman',serif;font-size:10pt;}
p.b{font-family:'Times New Roman';font-size:10pt;text-align:justify;margin:0 0 5pt 0;line-height:112%;}
ol.b{font-family:'Times New Roman';font-size:10pt;text-align:justify;margin-top:0;margin-bottom:5pt;}
li{margin-bottom:2pt;}
p.title{font-family:'Times New Roman';font-size:16pt;font-weight:bold;text-align:center;margin:0 0 6pt 0;}
p.auth{font-family:'Times New Roman';font-size:10.5pt;text-align:center;margin:0 0 8pt 0;}
h1{font-family:'Times New Roman';font-size:12pt;font-weight:bold;margin:10pt 0 4pt 0;}
h2{font-family:'Times New Roman';font-size:10.5pt;font-weight:bold;font-style:italic;margin:6pt 0 3pt 0;}
p.fig{text-align:center;margin:4pt 0 2pt 0;}
p.cap{font-family:'Times New Roman';font-size:9pt;text-align:justify;margin:0 0 6pt 0;}
p.tcap{text-align:center;margin:6pt 0 3pt 0;}
p.note{font-family:'Times New Roman';font-size:8.5pt;text-align:left;margin:2pt 0 6pt 0;}
p.ref{font-family:'Times New Roman';font-size:9pt;margin:0 0 2pt 0;}
span.mono{font-family:'Consolas';font-size:8.5pt;}
table.bt{font-family:'Times New Roman';font-size:9pt;border-collapse:collapse;}
h1,h2{break-after:avoid;page-break-after:avoid;}table.bt,table.eq,p.fig,p.tcap{break-inside:avoid;page-break-inside:avoid;}p.tcap{break-after:avoid;page-break-after:avoid;}td.th{border-top:solid black 1.5pt;border-bottom:solid black .75pt;padding:2pt 6pt;}
td.td{padding:1.5pt 6pt;}
td.tdl{border-bottom:solid black 1.5pt;padding:1.5pt 6pt;}
table.eq{width:100%;font-family:'Times New Roman';font-size:10pt;margin:2pt 0;}
"""
out = os.path.join("docs", "report", "report.html")
with open(out, "w", encoding="utf-8") as f:
    f.write('<html><head><meta charset="utf-8"><style>' + CSS + "</style></head><body>" + "\n".join(H) + "</body></html>")
print("wrote", out, "figures", _f[0], "tables", _t[0])



