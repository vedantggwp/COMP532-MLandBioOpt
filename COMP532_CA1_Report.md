# COMP532 Assignment 1 — Report

## Group Members

| Name | Email | Student ID | Contribution |
|------|-------|------------|--------------|
| [Name 1] | [email] | [ID] | Problem 1 implementation, report writing |
| [Name 2] | [email] | [ID] | Problem 2 & 3 written answers, testing |
| ... | ... | ... | ... |

---

## Problem 1: Multi-Armed Bandit Implementation (40 marks)

### 1.1 Problem Setup

We implement the n-armed bandit testbed as described in Section 2.3 of Sutton & Barto (2018). The setup is as follows:

- **n arms** (actions), where n = 5, 10, or 20.
- For each bandit task, the true action value q\*(a) for each arm a is sampled from a standard normal distribution: q\*(a) ~ N(0, 1).
- When arm a is selected, the observed reward is sampled as R ~ N(q\*(a), 1).
- The agent does not know q\*(a) and must estimate it from experience.
- Each experiment runs for **2000 time steps** (plays), averaged over **2000 independent bandit tasks** (runs).

### 1.2 Algorithm: Epsilon-Greedy with Incremental Sample Averages

**Action-value estimation.** We use the sample-average method to estimate Q(a):

$$Q_t(a) = \frac{1}{N_t(a)} \sum_{i=1}^{N_t(a)} R_i$$

where N_t(a) is the number of times action a has been selected up to time t.

**Incremental update rule.** To avoid storing all past rewards, we use the equivalent incremental form (Sutton & Barto, Section 2.4):

$$Q_{n+1}(a) = Q_n(a) + \frac{1}{n}[R_n - Q_n(a)]$$

This is an instance of the general update rule: *NewEstimate = OldEstimate + StepSize x (Target - OldEstimate)*.

**Epsilon-greedy action selection.** At each time step, the agent selects:

- The greedy action (argmax_a Q_t(a)) with probability 1 - epsilon
- A uniformly random action with probability epsilon

We compare three values: epsilon = 0 (pure greedy), epsilon = 0.01, and epsilon = 0.1.

**Initialisation.** All action-value estimates are initialised to Q_0(a) = 0 for all a. Ties among maximal values are broken randomly.

### 1.3 Results

We ran the experiment for n = 5, 10, and 20 arms. Each configuration produces two plots: (1) average reward vs. steps, and (2) percentage of optimal action vs. steps.

#### 10-Armed Testbed (replicating Figure 2.1 / 2.2 from the textbook)

![10-Armed Bandit Results](bandit_10_arms.png)

**Observations:**
- **Greedy (epsilon = 0):** Converges quickly to a suboptimal level (~1.0 average reward). It gets stuck exploiting whichever arm happened to give a high early reward, without ever discovering the true optimal arm. The % optimal action plateaus around 35-40%.
- **Epsilon = 0.01:** Learns more slowly but eventually achieves higher average reward than epsilon = 0.1 in the long run. The % optimal action continues climbing past 60% by step 2000, as the agent mostly exploits but still gradually refines its estimates.
- **Epsilon = 0.1:** Finds the optimal action fastest (reaching ~80% optimal action), achieving the highest average reward early. However, it plateaus because 10% of the time it still explores randomly, sacrificing reward.

These results closely match Figure 2.1/2.2 in Sutton & Barto, confirming the implementation is correct.

#### 5-Armed Testbed

![5-Armed Bandit Results](bandit_5_arms.png)

**Observations:**
- With fewer arms, even the greedy agent has a reasonable chance (~20% baseline) of randomly starting on the optimal arm, so its performance is relatively better than in the 10-arm case.
- The gap between strategies is smaller because finding the best arm among 5 is easier than among 10.

#### 20-Armed Testbed

![20-Armed Bandit Results](bandit_20_arms.png)

**Observations:**
- With 20 arms, the greedy agent performs worst — the chance of initially stumbling onto the optimal arm is only ~5%, and without exploration it cannot recover.
- Exploration becomes even more critical. Epsilon = 0.1 dominates early because it discovers the optimal arm faster. Epsilon = 0.01 is still climbing at step 2000 and would eventually surpass epsilon = 0.1 given more steps.
- This demonstrates that the value of exploration increases as the number of arms grows.

### 1.4 Discussion

The results confirm the central insight of the multi-armed bandit problem: **a balance between exploration and exploitation is essential for maximising long-term reward**. Pure greedy strategies converge prematurely to suboptimal solutions because they fail to gather enough information about all available actions. The epsilon-greedy approach provides a simple but effective mechanism for maintaining exploration.

The choice of epsilon represents a tradeoff:
- **Large epsilon (e.g., 0.1):** Faster discovery of the optimal arm, but the long-term average reward is capped because the agent continues to explore even after it has identified the best action.
- **Small epsilon (e.g., 0.01):** Slower initial learning, but higher eventual performance as the agent almost always exploits its best estimate once it has converged.

As the number of arms increases (5 -> 10 -> 20), the importance of exploration grows because there are more actions to evaluate and a lower probability of the greedy agent finding the optimum by chance.

---

## Problem 2: Exploration and Exploitation for Multi-Armed Bandits (30 marks)

### 2.1 Definitions

In the multi-armed bandit setting, an agent repeatedly selects from a set of K actions (arms) and receives a stochastic reward. The agent's goal is to maximise its cumulative reward over T time steps.

**Exploitation** means selecting the action with the highest estimated value — the *greedy* action. Formally, the greedy action at time t is:

$$a_t^* = \arg\max_a Q_t(a)$$

Exploitation uses current knowledge to maximise immediate reward.

**Exploration** means selecting actions other than the current greedy action in order to gather more information about the environment. As stated in Lecture 30 (Fang, 2026): *"The concept of exploration refers to the strategy of occasionally choosing actions at random instead of following what seems to be the best option. Epsilon is the probability of deviating from the best-known action and instead selecting a random one."*

### 2.2 The Exploration-Exploitation Dilemma

The agent faces a fundamental conflict (Sutton & Barto, Section 2.1; Lecture 5):

- **Exploitation improves short-term reward** by always choosing the currently best-known action.
- **Exploration improves long-term knowledge** by trying other actions to refine value estimates and potentially discover better alternatives.

Neither strategy alone is sufficient. A purely exploitative (greedy) agent risks locking onto a suboptimal action because its initial estimates may be inaccurate. A purely exploratory agent wastes time on known-bad actions. The challenge is to balance the two.

### 2.3 Strategies for Balancing Exploration and Exploitation

**Greedy (epsilon = 0):** Always selects the action with the highest estimated value. This is pure exploitation with no exploration. It can get stuck on suboptimal actions, as demonstrated in our experimental results.

**Epsilon-greedy:** With probability (1 - epsilon), the agent exploits (selects the greedy action). With probability epsilon, the agent explores (selects a random action uniformly). This simple strategy guarantees that all actions are sampled infinitely often in the limit, ensuring that Q_t(a) converges to q\*(a) for all actions by the Law of Large Numbers (Sutton & Barto, Section 2.2).

**Random (epsilon = 1):** Always selects actions uniformly at random. This is pure exploration with no exploitation. It provides maximum information but very poor cumulative reward.

**Softmax (Boltzmann) selection** (Lecture 5): Actions are selected with probability proportional to exp(Q_t(a) / tau), where tau is a temperature parameter. As tau approaches 0, this becomes greedy; as tau approaches infinity, it becomes uniform random. Softmax provides a smoother tradeoff than epsilon-greedy by favouring actions with higher estimated values even during exploration.

### 2.4 Why Exploration Matters

In stationary environments, exploration is needed initially to learn the true action values, but its importance diminishes over time as estimates converge. In non-stationary environments (where q\*(a) changes over time), exploration must continue indefinitely to track the changing reward distributions (Lecture 5).

Our experimental results (Problem 1) clearly demonstrate that moderate exploration (epsilon = 0.1) dramatically outperforms the greedy strategy in terms of both average reward and percentage of optimal actions selected, especially as the number of arms increases.

---

## Problem 3: Action-Value Methods (30 marks)

### 3.1 Definition of Action Values

The **true value** (or action value) of an action a is defined as the expected reward when that action is selected (Sutton & Barto, Section 2.1; Lecture 5):

$$q^*(a) = \mathbb{E}[R_t \mid A_t = a]$$

This is the mean of the reward distribution associated with action a. In the bandit problem, q\*(a) is fixed but unknown to the agent.

### 3.2 Estimating Action Values: The Sample-Average Method

Since q\*(a) is unknown, the agent must estimate it from observed rewards. The most natural approach is the **sample-average method** (Sutton & Barto, Section 2.2; Lecture 5):

$$Q_t(a) = \frac{\sum_{i=1}^{t-1} R_i \cdot \mathbb{1}_{A_i = a}}{\sum_{i=1}^{t-1} \mathbb{1}_{A_i = a}}$$

That is, the estimated value of action a at time t is the average of all rewards received when action a was previously selected. If action a has been selected k times with rewards r_1, r_2, ..., r_k, then:

$$Q_t(a) = \frac{1}{k} \sum_{i=1}^{k} r_i$$

By the **Law of Large Numbers**, as k approaches infinity, Q_t(a) converges to q\*(a). This means the sample-average estimate becomes arbitrarily accurate with enough observations.

### 3.3 Incremental Implementation

A direct implementation of the sample-average formula would require storing all past rewards, which is memory-intensive. Instead, the estimate can be maintained incrementally (Sutton & Barto, Section 2.4; Lecture 5):

$$Q_{n+1} = Q_n + \frac{1}{n}[R_n - Q_n]$$

where n is the number of times the action has been selected so far, and R_n is the most recent reward. This update requires only the current estimate Q_n, the count n, and the new reward R_n — constant memory per action regardless of how many times it has been selected.

The general form of this update rule is:

$$\text{NewEstimate} = \text{OldEstimate} + \text{StepSize} \times [\text{Target} - \text{OldEstimate}]$$

The term [R_n - Q_n] is the **error** between the observed reward and the current estimate. The step size 1/n ensures equal weighting of all past observations.

### 3.4 Step Size Variants

**Sample-average step size** (alpha = 1/n): Appropriate for stationary problems. All past rewards are weighted equally. Guarantees convergence to q\*(a) (Lecture 5).

**Constant step size** (0 < alpha <= 1): For non-stationary problems, a constant step size gives exponentially decaying weight to older observations, making the estimate more responsive to recent changes. This produces an **exponentially recency-weighted average** (Lecture 5).

### 3.5 Using Action Values for Decision Making

Once the agent has action-value estimates, it uses them to select actions. The simplest approach is **greedy selection**: choose the action with the highest Q_t(a). More sophisticated strategies like **epsilon-greedy** and **softmax** (described in Problem 2) use the estimates while incorporating exploration.

Action-value methods form the foundation for more advanced reinforcement learning algorithms. The same incremental update principle extends to temporal-difference learning, Q-learning, and policy evaluation in full sequential decision-making settings with states and dynamics (Lecture 5; Lecture 18).

---

## References

1. Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Sections 2.1-2.4.
2. Fang, M. (2026). COMP532 Lecture 5: Reinforcement Learning — Multi-Armed Bandits. University of Liverpool.
3. Fang, M. (2026). COMP532 Lecture 18: RL + DL Recap. University of Liverpool.
4. Fang, M. (2026). COMP532 Lecture 30: MA + SI Recap. University of Liverpool.
5. COMP532 Tutorial 1: Multi-Armed Bandits. University of Liverpool.

---

## Appendix: Source Code

The full implementation is provided as `multi_armed_bandit.py` (attached separately). Key parameters:

| Parameter | Value |
|-----------|-------|
| Arms (n) | 5, 10, 20 |
| Steps per run | 2000 |
| Independent runs | 2000 |
| Epsilon values | 0, 0.01, 0.1 |
| True values q\*(a) | ~ N(0, 1) |
| Rewards R | ~ N(q\*(a), 1) |
| Initial estimates Q_0(a) | 0 |
| Step size | 1/n (sample average) |
