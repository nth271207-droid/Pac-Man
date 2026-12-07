# Benchmark Summary Tables

## 1. Search Algorithms (`BFS`, `DFS`, `UCS`, `A*`)

| Map | Algorithm | Path Cost (Steps) | Nodes Expanded | Max Frontier | Time (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `01_small_search` | BFS | 35 | 83 | 6 | 0.486 |
| `01_small_search` | DFS | 81 | 120 | 7 | 0.866 |
| `01_small_search` | UCS | 35 | 83 | 6 | 0.486 |
| `01_small_search` | A* | 35 | 40 | 5 | 0.455 |
| `02_deadend_search` | BFS | 55 | 169 | 8 | 0.843 |
| `02_deadend_search` | DFS | 82 | 229 | 10 | 1.145 |
| `02_deadend_search` | UCS | 55 | 169 | 8 | 0.823 |
| `02_deadend_search` | A* | 55 | 67 | 7 | 0.729 |

## 2. Adversarial Agents (`Reflex`, `Minimax`, `Alpha-Beta`, `Expectimax`)

> Note: Depth = 2 on 2-ghost maps (`03_medium_2ghosts`, `04_open_arena`); Depth = 1 on 4-ghost map (`05_classic_4ghosts`).

| Map | Ghost Type | Agent | Seeds | Win Rate (%) | Score (Mean ± Std) | Avg Steps | Avg Nodes/Move | Avg Time (ms/move) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `03_medium_2ghosts` | RandomGhost | Reflex | 20 | 90.0% | 1390.7 ± 525.2 | 163.3 | 3.5 | 0.079 |
| `03_medium_2ghosts` | RandomGhost | Minimax | 20 | 95.0% | 1330.3 ± 308.1 | 191.7 | 782.2 | 13.574 |
| `03_medium_2ghosts` | RandomGhost | Alpha-Beta | 20 | 95.0% | 1330.3 ± 308.1 | 191.7 | 313.2 | 5.219 |
| `03_medium_2ghosts` | RandomGhost | Expectimax | 20 | 100.0% | 1558.0 ± 175.6 | 162.0 | 777.8 | 13.678 |
| `03_medium_2ghosts` | ChasingGhost | Reflex | 20 | 35.0% | 620.0 ± 749.6 | 97.0 | 3.4 | 0.088 |
| `03_medium_2ghosts` | ChasingGhost | Minimax | 20 | 40.0% | 585.5 ± 668.8 | 106.5 | 703.9 | 13.166 |
| `03_medium_2ghosts` | ChasingGhost | Alpha-Beta | 20 | 40.0% | 585.5 ± 668.8 | 106.5 | 265.2 | 4.795 |
| `03_medium_2ghosts` | ChasingGhost | Expectimax | 20 | 40.0% | 597.2 ± 536.9 | 136.8 | 718.9 | 13.262 |
| `04_open_arena` | RandomGhost | Reflex | 20 | 100.0% | 1679.1 ± 176.5 | 210.9 | 4.2 | 0.102 |
| `04_open_arena` | RandomGhost | Minimax | 20 | 100.0% | 1685.8 ± 207.7 | 234.2 | 3200.6 | 60.550 |
| `04_open_arena` | RandomGhost | Alpha-Beta | 20 | 100.0% | 1685.8 ± 207.7 | 234.2 | 1058.6 | 19.451 |
| `04_open_arena` | RandomGhost | Expectimax | 20 | 90.0% | 1699.2 ± 332.3 | 219.8 | 3292.0 | 64.300 |
| `04_open_arena` | ChasingGhost | Reflex | 20 | 80.0% | 1285.8 ± 603.6 | 182.7 | 4.2 | 0.106 |
| `04_open_arena` | ChasingGhost | Minimax | 20 | 65.0% | 1077.4 ± 503.7 | 192.6 | 2794.9 | 54.796 |
| `04_open_arena` | ChasingGhost | Alpha-Beta | 20 | 65.0% | 1077.4 ± 503.7 | 192.6 | 851.6 | 16.459 |
| `04_open_arena` | ChasingGhost | Expectimax | 20 | 55.0% | 914.8 ± 709.3 | 188.7 | 2773.6 | 61.225 |
| `05_classic_4ghosts` | RandomGhost | Reflex | 20 | 55.0% | 2304.1 ± 661.4 | 370.4 | 3.4 | 0.100 |
| `05_classic_4ghosts` | RandomGhost | Minimax | 20 | 35.0% | 2036.5 ± 811.8 | 395.1 | 267.0 | 6.050 |
| `05_classic_4ghosts` | RandomGhost | Alpha-Beta | 20 | 35.0% | 2036.5 ± 811.8 | 395.1 | 150.8 | 3.337 |
| `05_classic_4ghosts` | RandomGhost | Expectimax | 20 | 70.0% | 2484.8 ± 590.6 | 431.2 | 265.8 | 5.800 |
| `05_classic_4ghosts` | ChasingGhost | Reflex | 20 | 5.0% | 479.4 ± 606.1 | 125.1 | 3.4 | 0.145 |
| `05_classic_4ghosts` | ChasingGhost | Minimax | 20 | 0.0% | 474.1 ± 513.8 | 131.9 | 248.0 | 7.182 |
| `05_classic_4ghosts` | ChasingGhost | Alpha-Beta | 20 | 0.0% | 474.1 ± 513.8 | 131.9 | 140.5 | 4.066 |
| `05_classic_4ghosts` | ChasingGhost | Expectimax | 20 | 0.0% | 488.8 ± 568.1 | 118.2 | 244.6 | 7.348 |

## 3. Minimax vs Alpha-Beta Pruning Efficiency

| Map | Ghost Type | Minimax Avg Nodes/Move | Alpha-Beta Avg Nodes/Move | Node Reduction (%) |
| :--- | :--- | ---: | ---: | ---: |
| `03_medium_2ghosts` | RandomGhost | 782.2 | 313.2 | 60.0% |
| `03_medium_2ghosts` | ChasingGhost | 703.9 | 265.2 | 62.3% |
| `04_open_arena` | RandomGhost | 3200.6 | 1058.6 | 66.9% |
| `04_open_arena` | ChasingGhost | 2794.9 | 851.6 | 69.5% |
| `05_classic_4ghosts` | RandomGhost | 267.0 | 150.8 | 43.5% |
| `05_classic_4ghosts` | ChasingGhost | 248.0 | 140.5 | 43.4% |
