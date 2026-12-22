# Policy Quest — Dynamic Programming & Monte Carlo RL on FrozenLake

> Model-based and model-free reinforcement learning from scratch: value iteration, policy iteration and Monte Carlo control on Gymnasium's FrozenLake 8×8.

## Context & attribution
- My assignments for the *Policy Quest* track of the [PClub IIT Kanpur Summer Projects 2026](https://github.com/pclubiitk/Summer-Projects-2026). My original submission is preserved in [my fork](https://github.com/ishitarane767/PClub_Summer-Projects-2026).
- The assignment specifications are by the project mentors. The implementations are my own.

## Environment
`FrozenLake-v1`, 8×8 map, deterministic and slippery variants, with a shaped reward schedule (goal +100, hole −50, step −10). Discount γ = 0.99.

## Method
| Notebook | Algorithms |
|---|---|
| `notebooks/01_dynamic_programming.ipynb` | Extracts the transition tensor `T[s,a,s']` and rewards from the environment. Then **value iteration**, **exact policy evaluation** (solving the linear system `(I − γP^π)V = r^π`) and **policy iteration**, with convergence plots and policy-arrow visualisation |
| `notebooks/02_monte_carlo_control.ipynb` | **On-policy ε-greedy Monte Carlo control** (ε = 0.1) and **off-policy Monte Carlo with importance sampling** (ordinary and weighted), under sparse and shaped rewards, for 1k–15k episodes |

## Results
The notebooks contain convergence plots and visualisations of the learned policies. The results are presented graphically, with no summary metrics printed.

## Repository structure
```
notebooks/
  01_dynamic_programming.ipynb
  02_monte_carlo_control.ipynb
README.md
```

## Getting started
```bash
pip install gymnasium numpy matplotlib
jupyter notebook notebooks/01_dynamic_programming.ipynb
```

## Limitations & next steps
- Add success-rate evaluation of each learned policy over N test episodes, so methods can be compared numerically.
- Next: TD methods (SARSA, Q-learning) and function approximation.

## Tech stack
Gymnasium · NumPy · Matplotlib
