# Kế Hoạch Triển Khai Dự Án Pac-Man AI

## 1. Quy tắc bắt buộc (Agent Guardrails)

* **Giữ ổn định kiến trúc cốt lõi:** Không tự ý thay đổi cấu trúc thư mục, chữ ký hàm (`method signatures`) của `GameState`, `BaseAgent`, hoặc định dạng file bản đồ sau khi Phase 1 đã vượt qua kiểm thử.
* **Tách biệt tuyệt đối Engine và Giao diện:** Mọi file trong `core/` và `agents/` không được `import pygame`. Chế độ `headless` phải chạy độc lập để phục vụ benchmark và unit test.
* **Tối ưu hiệu năng sao chép trạng thái:** Không dùng `copy.deepcopy()` trong hàm sinh trạng thái kế tiếp (`generate_successor`). Giữ bản đồ tường (`walls`) dạng tham chiếu bất biến dùng chung và chỉ sao chép dữ liệu động (`pacman_pos`, `foods`, `capsules`, `ghosts`, `score`, `steps`).
* **Tính tái lập (Deterministic):** Mọi hành vi ngẫu nhiên phải đi qua đối tượng `random.Random(seed)` truyền vào từ ngoài, không gọi trạng thái ngẫu nhiên toàn cục.
* **Cổng kiểm duyệt từng giai đoạn:** Sau mỗi Phase, chạy lệnh kiểm thử tương ứng và đảm bảo toàn bộ test pass trước khi chuyển sang Phase tiếp theo.

---

## 2. Cấu trúc thư mục & Công nghệ

**Môi trường:** Python 3.10 trở lên, thư viện `pygame`, `matplotlib`, `pytest` (khai báo trong `requirements.txt`).

```text
pacman-ai/
├── PLAN.md
├── README.md
├── requirements.txt
├── main.py                      # Điểm khởi chạy giao diện demo Pygame
├── config.py                    # Hằng số điểm số, màu sắc, FPS, kích thước ô
├── maps/
│   ├── 01_small_search.txt      # Mê cung nhỏ không ma (test Search cơ bản)
│   ├── 02_deadend_search.txt    # Mê cung nhiều ngõ cụt (làm rõ chênh lệch BFS/DFS/A*)
│   ├── 03_medium_2ghosts.txt    # Mê cung vừa, 2 ma (test Minimax/Alpha-Beta/Expectimax)
│   ├── 04_open_arena.txt        # Mê cung ít tường, nhiều nhánh rẽ
│   └── 05_classic_4ghosts.txt   # Mê cung lớn đầy đủ 4 ma + viên sức mạnh
├── core/
│   ├── __init__.py
│   ├── types.py                 # Enum Action, AgentMetrics, GhostState
│   ├── maze.py                  # Đọc file .txt và lưu ma trận tường bất biến
│   ├── state.py                 # GameState tối ưu clone() và luật chơi
│   └── engine.py                # Vòng lặp mô phỏng headless (chạy nhanh cho benchmark)
├── agents/
│   ├── __init__.py
│   ├── base.py                  # Lớp trừu tượng BaseAgent & BaseGhost
│   ├── search_agents.py         # BFS, DFS, UCS, A* (đơn mục tiêu & đa mục tiêu)
│   ├── ghosts.py                # RandomGhost, ChasingGhost (BFS/Manhattan)
│   ├── heuristics.py            # Các hàm heuristic (Manhattan, MST food) & evaluation_function
│   └── adversarial_agents.py    # ReflexAgent, MinimaxAgent, AlphaBetaAgent, ExpectimaxAgent
├── ui/
│   ├── __init__.py
│   ├── renderer.py              # Vẽ mê cung, nhân vật, overlay đường đi & ô đã duyệt
│   └── dashboard.py             # Thanh thông số bên phải + xử lý phím tắt demo
├── experiments/
│   ├── run_benchmarks.py        # Chạy hàng loạt ở chế độ headless, xuất CSV
│   └── plot_charts.py           # Đọc CSV, vẽ biểu đồ PNG và xuất bảng Markdown
├── results/                     # Chứa file .csv và ảnh .png đầu ra
└── tests/
    ├── test_engine.py
    ├── test_search.py
    └── test_adversarial.py
```

---

## 3. Quy ước dữ liệu & Hợp đồng giao diện (Core Contracts)

### Định dạng file bản đồ (`.txt`)
* `#`: Tường
* `.`: Hạt điểm (`+10` điểm)
* `o`: Viên sức mạnh (`+50` điểm, kích hoạt trạng thái ma sợ hãi trong 30 bước)
* `P`: Vị trí xuất phát của Pac-Man
* `G`: Vị trí xuất phát của Ma
* Khoảng trắng: Ô trống

### Luật tính điểm mặc định (`config.py`)
* Mỗi bước di chuyển: `-1` điểm (khuyến khích đi đường ngắn).
* Ăn hạt thường: `+10` điểm; ăn viên sức mạnh: `+50` điểm.
* Ăn ma đang trong trạng thái sợ hãi: `+200` điểm (ma quay về ô xuất phát).
* Ăn hết toàn bộ hạt (Thắng): `+500` điểm.
* Chạm ma thường (Thua): `-500` điểm.
* Giới hạn bước tối đa mỗi ván (`max_steps = 500`): quá giới hạn tính là thua để tránh vòng lặp vô hạn khi benchmark.

### Giao diện chuẩn cho mọi Agent (`agents/base.py`)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Set, Tuple
from core.types import Action
from core.state import GameState

@dataclass
class StepTelemetry:
    nodes_expanded: int = 0
    max_frontier: int = 0
    decision_time_ms: float = 0.0
    visited_cells: Set[Tuple[int, int]] = field(default_factory=set)
    planned_path: List[Tuple[int, int]] = field(default_factory=list)

class BaseAgent(ABC):
    name: str = "BaseAgent"

    @abstractmethod
    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        """Trả về hành động tiếp theo cùng dữ liệu đo đạc cho UI và benchmark."""
        raise NotImplementedError
```

---

## 4. Lộ trình thực thi theo từng Phase

| Phase | Mục tiêu chính | Thành phần cần tạo | Lệnh kiểm thử bắt buộc |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Nền tảng & Headless Engine | `requirements.txt`, `config.py`, `maps/*.txt`, `core/*`, `tests/test_engine.py` | `pytest tests/test_engine.py` |
| **Phase 2** | Thuật toán Tìm đường (Search) | `agents/base.py`, `agents/heuristics.py`, `agents/search_agents.py`, `tests/test_search.py` | `pytest tests/test_search.py` |
| **Phase 3** | Ma & Tìm kiếm Đối kháng | `agents/ghosts.py`, `agents/adversarial_agents.py`, `tests/test_adversarial.py` | `pytest tests/test_adversarial.py` |
| **Phase 4** | Giao diện Pygame & Demo UI | `ui/renderer.py`, `ui/dashboard.py`, `main.py` | Chạy `python main.py` và kiểm tra phím tắt |
| **Phase 5** | Benchmark tự động & Biểu đồ | `experiments/run_benchmarks.py`, `experiments/plot_charts.py` | Chạy cả 2 script, kiểm tra `results/*.csv` và `.png` |
| **Phase 6** | Nhật ký phân tích lỗi & Tài liệu | Tính năng lưu log/ảnh tình huống lỗi, `README.md` | Chạy toàn bộ `pytest` + smoke test demo |

### Chi tiết kỹ thuật từng Phase

#### Phase 1 — Nền tảng & Headless Game Engine
* Tạo đủ 5 bản đồ mẫu trong `maps/` đảm bảo hình chữ nhật hợp lệ, bao kín bằng tường `#`, có đúng 1 `P` và đủ số lượng `G` theo mô tả.
* Cài đặt `GameState` với các phương thức: `get_legal_actions(agent_index)`, `generate_successor(agent_index, action)`, `is_win()`, `is_lose()`, `is_terminal()`.
* Xử lý chính xác va chạm hoán đổi vị trí (Pac-Man và Ma đi ngược chiều qua nhau trong cùng 1 lượt vẫn tính là va chạm).
* Viết unit test kiểm tra tường cản, tính điểm, trạng thái ma sợ hãi, và tính bất biến của state gốc sau khi gọi `generate_successor`.

#### Phase 2 — Nhóm thuật toán Tìm đường (`Search`)
* Cài đặt 4 thuật toán: `BFSAgent`, `DFSAgent`, `UCSAgent`, `AStarAgent`.
* Hỗ trợ 2 chế độ bài toán rõ ràng để dễ báo cáo:
  * **Ăn hạt gần nhất / 1 mục tiêu:** Dùng để so sánh trực tiếp `BFS`, `DFS`, `UCS`, `A*` với heuristic khoảng cách Manhattan.
  * **Ăn toàn bộ hạt trên bản đồ:** Dùng `A*` với heuristic nhất quán/chấp nhận được (khoảng cách từ Pac-Man tới hạt gần nhất cộng trọng số cây khung nhỏ nhất MST của các hạt còn lại, hoặc chế độ greedy-replan có ghi chú rõ trong báo cáo để tránh nổ trạng thái trên map lớn).
* Lưu danh sách `visited_cells` và `planned_path` vào `StepTelemetry` để Phase 4 vẽ trực tiếp lên màn hình.
* Test xác minh: trên bản đồ không trọng số, `BFS`, `UCS` và `A*` (heuristic chấp nhận được) phải cho cùng độ dài đường đi ngắn nhất, trong khi số node mở rộng của `A*` không vượt quá `BFS`.

#### Phase 3 — Hành vi Ma & Tác tử Đối kháng (`Adversarial AI`)
* Cài đặt 2 kiểu ma:
  * `RandomGhost`: chọn đều các nước đi hợp lệ (hạn chế quay đầu nếu còn hướng khác).
  * `ChasingGhost`: khoảng 80% xác suất đi nước giảm khoảng cách Manhattan/BFS tới Pac-Man (hoặc tăng khoảng cách khi đang sợ hãi), 20% đi ngẫu nhiên để tạo tình huống thực tế cho Expectimax.
* Cài đặt 4 tác tử Pac-Man:
  * `ReflexAgent`: đánh giá trực tiếp trạng thái kế tiếp ở độ sâu 1 (làm mốc baseline).
  * `MinimaxAgent(depth=2)`: hỗ trợ nhiều ma (Pac-Man là tầng Max, lần lượt từng con ma là tầng Min).
  * `AlphaBetaAgent(depth=2 hoặc 3)`: cắt tỉa Alpha-Beta chuẩn cho nhiều tác tử Min.
  * `ExpectimaxAgent(depth=2)`: thay tầng Min bằng tầng Chance lấy kỳ vọng trung bình các nước đi của ma.
* Thiết kế hàm `evaluation_function(state)` kết hợp: điểm hiện tại, nghịch đảo khoảng cách tới hạt gần nhất, số hạt còn lại, phạt nặng nếu khoảng cách tới ma thường từ 1 đến 2 ô, thưởng khi tiếp cận ma đang sợ hãi, và trừ nhẹ hành động `STOP` để giảm hiện tượng đứng khựng.
* Test xác minh: với cùng bản đồ, độ sâu và hàm đánh giá, `AlphaBetaAgent` phải cho cùng giá trị lượng giá với `MinimaxAgent` nhưng số node mở rộng ít hơn đáng kể.

#### Phase 4 — Giao diện Pygame & Bảng điều khiển Demo
* Chia cửa sổ làm 2 vùng: khung trái hiển thị lưới mê cung; khung phải (khoảng 300px) hiển thị Dashboard trực tiếp.
* Dashboard cập nhật theo từng bước: tên bản đồ, tên thuật toán, kiểu ma, điểm số, số bước, số node mở rộng ở bước gần nhất, tổng node đã mở rộng và thời gian tính toán trung bình (ms/bước).
* Bổ sung lớp phủ trực quan (Overlay): tô màu bán trong suốt các ô AI vừa duyệt (`visited_cells`) và vẽ đường nối dự kiến (`planned_path`).
* Phím tắt phục vụ trình bày trước giáo viên:
  * `Space`: Tạm dừng / Tiếp tục
  * `N`: Chạy từng bước (`Step-by-step`) khi đang tạm dừng
  * `R`: Chơi lại ván hiện tại
  * `1` đến `8`: Đổi nhanh thuật toán (BFS, DFS, UCS, A*, Reflex, Minimax, Alpha-Beta, Expectimax)
  * `M`: Chuyển sang bản đồ tiếp theo
  * `G`: Đổi kiểu ma (`RandomGhost` / `ChasingGhost`)
  * `V`: Bật / Tắt lớp phủ trực quan hóa tìm kiếm
  * `Up` / `Down`: Tăng / Giảm tốc độ mô phỏng (FPS)

#### Phase 5 — Thực nghiệm tự động & Sinh biểu đồ báo cáo
* `experiments/run_benchmarks.py`:
  * **Thí nghiệm 1 (Search):** Chạy `BFS`, `DFS`, `UCS`, `A*` trên `01_small_search.txt` và `02_deadend_search.txt`. Xuất `results/search_metrics.csv` với các cột: `map`, `algorithm`, `path_cost`, `nodes_expanded`, `max_frontier`, `time_ms`.
  * **Thí nghiệm 2 (Adversarial):** Chạy `Reflex`, `Minimax`, `Alpha-Beta`, `Expectimax` trên `03_medium_2ghosts.txt`, `04_open_arena.txt`, `05_classic_4ghosts.txt` với cả 2 kiểu ma, lặp 20 đến 30 seed cố định mỗi cấu hình. Xuất `results/adversarial_metrics.csv` với các cột: `map`, `ghost_type`, `agent`, `seed`, `win`, `score`, `steps`, `avg_nodes_per_move`, `avg_time_ms`.
* `experiments/plot_charts.py`:
  * Sinh tối thiểu 4 biểu đồ PNG rõ nét (có nhãn trục đồng nhất, tiêu đề, số liệu trên cột):
    1. So sánh số node mở rộng và thời gian giữa BFS, DFS, UCS, A*.
    2. So sánh tỷ lệ thắng (%) của các tác tử đối kháng theo từng bản đồ và kiểu ma.
    3. So sánh điểm số trung bình (kèm độ lệch chuẩn) giữa các tác tử.
    4. So sánh số node trung bình/bước giữa Minimax và Alpha-Beta để chứng minh hiệu quả cắt tỉa.
  * In sẵn bảng tổng hợp dạng Markdown ra `results/summary_tables.md` để đưa thẳng vào báo cáo.

#### Phase 6 — Ghi nhận tình huống lỗi & Hoàn thiện tài liệu
* Bổ sung cơ chế phát hiện và ghi log các tình huống điển hình (ví dụ: Pac-Man đi lặp qua lại giữa 2 ô từ 4 lần liên tiếp, hoặc thua trong ngõ cụt) kèm `seed` và `step` để mở lại chụp ảnh phân tích lỗi.
* Viết `README.md` ngắn gọn gồm: hướng dẫn cài đặt, bảng phím tắt demo, lệnh chạy benchmark và giải thích ngắn gọn cấu trúc thuật toán.