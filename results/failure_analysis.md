# Nhật ký Phân tích Tình huống Lỗi (Failure Analysis)

Các tình huống lỗi điển hình được phát hiện tự động từ benchmark để phục vụ quan sát, tái hiện và chụp ảnh phân tích trong báo cáo.

| # | Loại lỗi | Bản đồ | Agent | Ghost | Seed | Step | Score | Ảnh chụp | Lệnh tái hiện |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | `OSCILLATION` | `05_classic_4ghosts` | Reflex | RandomGhost | 7 | 85 | 885 | `results/failures/01_oscillation_05_classic_4ghosts_reflex_seed7_step85.png` | `python main.py --map 05_classic_4ghosts --agent reflex --ghost random --seed 7` |
| 2 | `TIMEOUT_LOSS` | `05_classic_4ghosts` | Reflex | RandomGhost | 7 | 500 | 2520 | `results/failures/02_timeout_loss_05_classic_4ghosts_reflex_seed7_step500.png` | `python main.py --map 05_classic_4ghosts --agent reflex --ghost random --seed 7` |
| 3 | `OSCILLATION` | `05_classic_4ghosts` | Minimax | RandomGhost | 1 | 111 | 1369 | `results/failures/03_oscillation_05_classic_4ghosts_minimax_seed1_step111.png` | `python main.py --map 05_classic_4ghosts --agent minimax --ghost random --seed 1` |
| 4 | `TIMEOUT_LOSS` | `05_classic_4ghosts` | Minimax | RandomGhost | 1 | 500 | 2510 | `results/failures/04_timeout_loss_05_classic_4ghosts_minimax_seed1_step500.png` | `python main.py --map 05_classic_4ghosts --agent minimax --ghost random --seed 1` |
| 5 | `OSCILLATION` | `05_classic_4ghosts` | Alpha-Beta | RandomGhost | 1 | 111 | 1369 | `results/failures/05_oscillation_05_classic_4ghosts_alphabeta_seed1_step111.png` | `python main.py --map 05_classic_4ghosts --agent alphabeta --ghost random --seed 1` |
| 6 | `TIMEOUT_LOSS` | `05_classic_4ghosts` | Alpha-Beta | RandomGhost | 1 | 500 | 2510 | `results/failures/06_timeout_loss_05_classic_4ghosts_alphabeta_seed1_step500.png` | `python main.py --map 05_classic_4ghosts --agent alphabeta --ghost random --seed 1` |
| 7 | `OSCILLATION` | `05_classic_4ghosts` | Expectimax | RandomGhost | 6 | 217 | 1873 | `results/failures/07_oscillation_05_classic_4ghosts_expectimax_seed6_step217.png` | `python main.py --map 05_classic_4ghosts --agent expectimax --ghost random --seed 6` |
| 8 | `TIMEOUT_LOSS` | `05_classic_4ghosts` | Expectimax | RandomGhost | 6 | 500 | 1700 | `results/failures/08_timeout_loss_05_classic_4ghosts_expectimax_seed6_step500.png` | `python main.py --map 05_classic_4ghosts --agent expectimax --ghost random --seed 6` |
| 9 | `DEAD_END_LOSS` | `04_open_arena` | Expectimax | RandomGhost | 12 | 301 | 909 | `results/failures/09_dead_end_loss_04_open_arena_expectimax_seed12_step301.png` | `python main.py --map 04_open_arena --agent expectimax --ghost random --seed 12` |
| 10 | `DEAD_END_LOSS` | `05_classic_4ghosts` | Expectimax | ChasingGhost | 12 | 301 | 739 | `results/failures/10_dead_end_loss_05_classic_4ghosts_expectimax_seed12_step301.png` | `python main.py --map 05_classic_4ghosts --agent expectimax --ghost chasing --seed 12` |
| 11 | `DEAD_END_LOSS` | `03_medium_2ghosts` | Reflex | RandomGhost | 18 | 79 | 271 | `results/failures/11_dead_end_loss_03_medium_2ghosts_reflex_seed18_step79.png` | `python main.py --map 03_medium_2ghosts --agent reflex --ghost random --seed 18` |
| 12 | `DEAD_END_LOSS` | `03_medium_2ghosts` | Minimax | RandomGhost | 17 | 63 | 317 | `results/failures/12_dead_end_loss_03_medium_2ghosts_minimax_seed17_step63.png` | `python main.py --map 03_medium_2ghosts --agent minimax --ghost random --seed 17` |
