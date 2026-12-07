# Pac-Man AI — Search & Adversarial Search

Dự án môn Nhập môn Trí tuệ Nhân tạo: triển khai và đánh giá thực nghiệm các thuật toán **Tìm đường (Search)** và **Tìm kiếm Đối kháng (Adversarial Search)** trên môi trường Pac-Man tách biệt hoàn toàn giữa Game Engine (`core/`) và Giao diện (`ui/`).

---

## 1. Cấu trúc thư mục

```text
Pac-Man/
├── main.py                      # Giao diện demo tương tác bằng Pygame
├── config.py                    # Hằng số điểm số, màu sắc, FPS, kích thước ô
├── requirements.txt             # pygame, matplotlib, pytest
├── maps/                        # 5 bản đồ .txt (0 đến 4 ma)
├── core/                        # Headless Engine (không import pygame)
│   ├── types.py                 # Action, GhostState, AgentMetrics
│   ├── maze.py                  # Đọc & kiểm tra hợp lệ bản đồ .txt
│   ├── state.py                 # GameState (chia sẻ walls, không deepcopy)
│   └── engine.py                # Vòng lặp mô phỏng GameEngine có seed cố định
├── agents/                      # Các thuật toán AI & Ma (không import pygame)
│   ├── base.py                  # BaseAgent, BaseGhost, StepTelemetry
│   ├── heuristics.py            # Manhattan, Prim MST, BFS map, evaluation_function
│   ├── search_agents.py         # BFS, DFS, UCS, A* (nearest & all_food)
│   ├── ghosts.py                # RandomGhost, ChasingGhost (80% BFS / 20% random)
│   └── adversarial_agents.py    # Reflex, Minimax, Alpha-Beta, Expectimax
├── ui/                          # Pygame Renderer, Search Overlay & Dashboard
├── experiments/                 # Benchmark tự động, vẽ biểu đồ & log lỗi
├── results/                     # CSV, 4 biểu đồ PNG, bảng Markdown & ảnh lỗi
└── tests/                       # Bộ unit test Pytest (Engine, Search, Adversarial, Demo)
```

---

## 2. Cài đặt

Yêu cầu Python 3.10 trở lên:

```bash
pip install -r requirements.txt
```

---

## 3. Chạy Demo trực quan (`main.py`)

Khởi chạy giao diện Pygame mặc định:

```bash
python main.py
```

Tùy chọn CLI để tái hiện nhanh cấu hình hoặc tình huống lỗi (tốc độ mặc định là `2` ô/giây = `0.5s/ô`):

```bash
python main.py --map 05_classic_4ghosts --agent alphabeta --ghost classic --seed 0 --fps 2
```

### Bảng phím tắt Demo

| Phím tắt | Chức năng |
| :--- | :--- |
| `Space` | Tạm dừng / Tiếp tục mô phỏng |
| `N` | Chạy từng bước (`Step-by-step`) khi đang tạm dừng |
| `R` | Chơi lại ván hiện tại (reset theo `seed`) |
| `1` – `4` | Chọn thuật toán Tìm đường (`BFS`, `DFS`, `UCS`, `A*`) |
| `5` – `8` | Chọn thuật toán Đối kháng (`Reflex`, `Minimax`, `Alpha-Beta`, `Expectimax`) |
| `M` | Chuyển sang bản đồ tiếp theo trong `maps/` |
| `G` | Đổi kiểu Ma (`Classic` / `ChasingGhost` / `RandomGhost`) |
| `V` | Bật / Tắt lớp phủ trực quan (`visited_cells`, `planned_path` & mục tiêu ma) |
| `Up` / `Down` | Tăng / Giảm tốc độ mô phỏng (ô/giây, mặc định `2` = `0.50s/ô`) |
| `Esc` / `Q` | Thoát demo |

---

## 4. Benchmark, Biểu đồ, Phân tích lỗi & Kiểm thử

```bash
# 1. Chạy toàn bộ bộ unit test
pytest -v

# 2. Chạy benchmark headless (Search + 480 ván Adversarial) -> results/*.csv
python experiments/run_benchmarks.py

# 3. Sinh 4 biểu đồ PNG & bảng tổng hợp -> results/*.png, results/summary_tables.md
python experiments/plot_charts.py

# 4. Quét & xuất ảnh tình huống lỗi -> results/failure_analysis.md, results/failures/*.png
python experiments/failure_logger.py
```

Kết quả tổng hợp được lưu sẵn tại [results/summary_tables.md](results/summary_tables.md) và [results/failure_analysis.md](results/failure_analysis.md).

---

## 5. Tóm tắt thuật toán

- **Nhóm Search (`BFSAgent`, `DFSAgent`, `UCSAgent`, `AStarAgent`):**
  - Hỗ trợ 2 chế độ: tìm hạt gần nhất (`mode="nearest"`) và ăn toàn bộ hạt (`mode="all_food"` với heuristic `nearest_food_manhattan + Prim MST`, tự chuyển greedy-replan khi số hạt vượt ngưỡng).
  - Trên mê cung không trọng số, `BFS`, `UCS` và `A*` (heuristic chấp nhận được) cho cùng độ dài đường đi tối ưu, trong đó `A*` giảm mạnh số node mở rộng.
- **Nhóm Ma (`ClassicGhostTeam`: Blinky, Pinky, Inky, Clyde; `RandomGhost`, `ChasingGhost`):**
  - `Blinky` (Đỏ): đuổi trực tiếp Pac-Man khi Chase, góc trên-phải khi Scatter, bật chế độ `Angry` (đuổi liên tục) khi số hạt còn lại xuống thấp.
  - `Pinky` (Hồng): nhắm điểm trước mặt Pac-Man 4 ô (kèm bug kinh điển: hướng lên trên thì nhắm 4 ô trên + 4 ô trái), góc trên-trái khi Scatter.
  - `Inky` (Xanh lơ): nhân đôi vector từ `Blinky` tới điểm trước mặt Pac-Man 2 ô, góc dưới-phải khi Scatter.
  - `Clyde` (Cam): đuổi Pac-Man khi cách xa > 8 ô, quay về góc dưới-trái khi vào bán kính 8 ô.
  - `RandomGhost`: chọn đều các nước hợp lệ, hạn chế quay đầu ngay lập tức.
  - `ChasingGhost`: `80%` chọn nước đi tối ưu theo khoảng cách BFS (đuổi Pac-Man khi bình thường, chạy trốn khi sợ hãi) và `20%` ngẫu nhiên.
- **Nhóm Đối kháng (`ReflexAgent`, `MinimaxAgent`, `AlphaBetaAgent`, `ExpectimaxAgent`):**
  - Sử dụng `evaluation_function(state)` kết hợp điểm số hiện tại, khoảng cách tới hạt gần nhất, phạt nặng khi ma thường áp sát (`dist <= 2`), thưởng khi tiếp cận ma sợ hãi và phạt nhẹ hành động `STOP`.
  - `AlphaBetaAgent` cho giá trị lượng giá tương đương tuyệt đối với `MinimaxAgent` nhưng cắt tỉa được **43% – 70%** số node mở rộng mỗi bước.
