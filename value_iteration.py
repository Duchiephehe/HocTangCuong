"""
=============================================================================
ĐỀ TÀI: ỨNG DỤNG HỌC TĂNG CƯỜNG VÀO TỐI ƯU HÓA ĐƯỜNG ĐI CHO ROBOT HÚT BỤI
Môn học: Học tăng cường và ứng dụng - Nhóm 5 (65KTPM)

Thuật toán: VALUE ITERATION (Quy hoạch động - Dynamic Programming, Model-based)
Tương thích 100% với môi trường VacuumGridEnv (nhánh DaoThiYen).

TÓM TẮT MÔ HÌNH MDP KHỚP VỚI vacuum_env.py:
- Không gian trạng thái: s = (x, y, dust_bitmask)
  + (x, y): tọa độ hợp lệ của robot (không nằm trên vật cản).
  + dust_bitmask: số nguyên mã hóa các ô còn bụi theo chỉ số toàn cục của lưới:
        bit của ô (bx, by) = 1 << (by * width + bx)
    Khi robot đi vào ô có bụi, bụi bị hút ngay lập tức nên ô robot đang đứng
    không bao giờ bật bit trong dust_bitmask.
  + Với lưới 5x5, 4 vật cản cố định (21 ô đi được) và tối đa 3 ô bụi:
        |S| = 21 * [C(20,0) + C(20,1) + C(20,2) + C(20,3)] = 21 * 1.351 = 28.371
- Không gian hành động: A = {0: UP, 1: DOWN, 2: LEFT, 3: RIGHT}
  + 0 (UP):    (dx, dy) = ( 0, +1)
  + 1 (DOWN):  (dx, dy) = ( 0, -1)
  + 2 (LEFT):  (dx, dy) = (-1,  0)
  + 3 (RIGHT): (dx, dy) = (+1,  0)
- Hàm phần thưởng R(s, a, s') tính CỘNG DỒN theo sự kiện trong 1 bước:
  + Va chạm biên hoặc vật cản : -20.0 (robot giữ nguyên vị trí)
  + Di chuyển hợp lệ          :  -1.0 (chi phí mỗi bước)
  + Đi vào ô còn bụi          : +20.0 (cộng dồn => -1 + 20 = +19.0)
  + Dọn sạch toàn bộ bụi      : +100.0 (cộng dồn => -1 + 20 + 100 = +119.0)
- Phương trình Bellman tối ưu (cập nhật đồng bộ V_old -> V_new):
  + Trường hợp tất định (stochastic_prob = 0):
        V_{k+1}(s) = max_a [ R(s, a, T(s, a)) + gamma * V_k(T(s, a)) ]
  + Trường hợp có trượt ngẫu nhiên (stochastic_prob = p > 0):
        V_{k+1}(s) = max_a sum_{s'} P(s' | s, a) * [ R(s, a, s') + gamma * V_k(s') ]
  + Trạng thái kết thúc (dust_bitmask == 0): luôn giữ V(s) = 0.
- Trích xuất chính sách tối ưu sau khi hội tụ (delta < theta):
        pi*(s) = argmax_a Q*(s, a)
=============================================================================
"""

import argparse
from itertools import combinations
import math
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from vacuum_env import VacuumGridEnv

# Định nghĩa kiểu dữ liệu để đọc code dễ hơn
Position = Tuple[int, int]
State = Tuple[int, int, int]  # (robot_x, robot_y, dust_bitmask)
Transition = Tuple[float, State, float]  # (xác suất p, trạng thái kế tiếp s', thưởng r)


class ValueIterationAgent:
    """
    Agent giải bài toán Robot hút bụi bằng thuật toán Value Iteration.

    Hỗ trợ 2 chế độ sinh không gian trạng thái:
    1. all_dust_configs=True (mặc định, khuyến nghị cho lưới 5x5 với 3 bụi):
       - Sinh toàn bộ 28.371 trạng thái (mọi tổ hợp 0..num_dust vị trí bụi).
       - Chỉ cần gọi train() MỘT LẦN DUY NHẤT để có chính sách tối ưu pi* cho
         MỌI bản đồ bụi ngẫu nhiên (chạy được nhiều lượt liên tiếp trong
         animate_matplotlib và chấm điểm trên 30 bản đồ trong compare_algorithms).
    2. all_dust_configs=False (chế độ đơn bản đồ):
       - Chỉ sinh các tập con của đúng bộ env.initial_dust hiện tại
         (tối đa 21 * 2^3 = 168, sau khi loại trạng thái robot đứng trên bụi là 156).
       - Rất nhanh (< 0.01 giây) và dùng được cho lưới lớn hơn 5x5, nhưng chỉ áp dụng
         được cho đúng bộ vị trí bụi đó (nếu bụi đổi cần tạo/train lại).
    """

    # Ánh xạ 4 hành động -> độ dịch chuyển (dx, dy), khớp 100% với vacuum_env.py
    ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
        VacuumGridEnv.ACTION_UP: (0, 1),
        VacuumGridEnv.ACTION_DOWN: (0, -1),
        VacuumGridEnv.ACTION_LEFT: (-1, 0),
        VacuumGridEnv.ACTION_RIGHT: (1, 0),
    }

    # Các mức thưởng/phạt, khớp 100% với logic trong VacuumGridEnv.step()
    REWARD_STEP: float = -1.0
    REWARD_COLLISION: float = -20.0
    REWARD_CLEAN_DUST: float = 20.0
    REWARD_ALL_CLEANED: float = 100.0

    # Ngưỡng bảo vệ RAM khi dùng chế độ toàn cục trên lưới lớn / nhiều bụi
    MAX_GLOBAL_STATES: int = 300_000

    def __init__(
        self,
        env: VacuumGridEnv,
        gamma: float = 0.9,
        theta: float = 1e-6,
        all_dust_configs: bool = True,
        max_iterations: int = 10_000,
    ) -> None:
        """
        Khởi tạo Agent Value Iteration từ cấu hình của môi trường.

        Tham số:
            env: Đối tượng VacuumGridEnv (Agent đọc kích thước, vật cản, số bụi,
                 xác suất trượt từ đây để tự dựng mô hình MDP).
            gamma: Hệ số chiết khấu, phải thuộc [0, 1) để đảm bảo hội tụ.
            theta: Ngưỡng hội tụ sai số Bellman (mặc định 1e-6 theo báo cáo).
            all_dust_configs: True -> giải toàn cục (28.371 trạng thái trên 5x5);
                              False -> chỉ giải cho bộ bụi env.initial_dust hiện tại.
            max_iterations: Số vòng lặp tối đa để tránh lặp vô hạn.
        """
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma phải nằm trong nửa khoảng [0, 1) để đảm bảo hội tụ.")
        if theta <= 0.0:
            raise ValueError("theta phải là số dương.")
        if max_iterations <= 0:
            raise ValueError("max_iterations phải là số nguyên dương.")

        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.all_dust_configs = all_dust_configs
        self.max_iterations = max_iterations

        # Bước 1: Đọc toàn bộ thông số bản đồ từ môi trường (vì VI là Model-based)
        self.width: int = env.width
        self.height: int = env.height
        self.obstacles = set(env.obstacles)
        self.num_dust: int = env.num_dust
        self.initial_dust: List[Position] = list(env.initial_dust)
        self.stochastic_prob: float = float(env.stochastic_prob)

        self.actions: Tuple[int, ...] = (
            VacuumGridEnv.ACTION_UP,
            VacuumGridEnv.ACTION_DOWN,
            VacuumGridEnv.ACTION_LEFT,
            VacuumGridEnv.ACTION_RIGHT,
        )

        # Danh sách các ô hợp lệ (không phải vật cản). Với lưới 5x5 có 4 vật cản -> 21 ô.
        self.valid_cells: List[Position] = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.obstacles
        ]

        # Tính trước kết quả di chuyển hình học cho mỗi cặp (ô hợp lệ, hành động)
        # Lưu: (next_x, next_y, is_collision, target_bit)
        # Việc tính trước bảng 21*4 = 84 mục này giúp vòng lặp Bellman chạy rất nhanh
        # mà không làm thay đổi logic toán học.
        self._move_table: Dict[Tuple[int, int, int], Tuple[int, int, bool, int]] = (
            self._build_move_table()
        )

        # Bước 2: Sinh không gian trạng thái S
        self.states: List[State] = self._generate_state_space()

        # Bước 3: Khởi tạo hàm giá trị V(s) = 0 với mọi s thuộc S và bảng chính sách rỗng
        self.V: Dict[State, float] = {state: 0.0 for state in self.states}
        self.policy: Dict[State, int] = {}

        # Lưu thống kê sau khi gọi train()
        self.is_trained: bool = False
        self.iterations: int = 0
        self.last_delta: float = 0.0
        self.train_time_seconds: float = 0.0

    def _cell_bit(self, x: int, y: int) -> int:
        """
        Chuyển tọa độ ô (x, y) thành bit tương ứng trong dust_bitmask.
        Công thức giống hệt VacuumGridEnv._get_dust_bitmask():
            bit = 1 << (y * width + x)
        """
        return 1 << (y * self.width + x)

    def _build_move_table(self) -> Dict[Tuple[int, int, int], Tuple[int, int, bool, int]]:
        """
        Tính trước kết quả di chuyển hình học (chưa xét bụi) cho từng ô hợp lệ và hành động.
        """
        table: Dict[Tuple[int, int, int], Tuple[int, int, bool, int]] = {}
        for x, y in self.valid_cells:
            for action in self.actions:
                dx, dy = self.ACTION_DELTAS[action]
                nx, ny = x + dx, y + dy
                is_collision = (
                    nx < 0
                    or nx >= self.width
                    or ny < 0
                    or ny >= self.height
                    or (nx, ny) in self.obstacles
                )
                if is_collision:
                    # Va chạm biên hoặc vật cản -> giữ nguyên vị trí (x, y)
                    table[(x, y, action)] = (x, y, True, 0)
                else:
                    # Di chuyển hợp lệ -> sang (nx, ny), chuẩn bị sẵn bit của ô đích
                    table[(x, y, action)] = (nx, ny, False, self._cell_bit(nx, ny))
        return table

    def _estimate_global_state_count(self) -> int:
        """
        Ước lượng số trạng thái toàn cục theo đúng công thức tổ hợp trong báo cáo:
            |S| = m * sum_{k=0}^{num_dust} C(m - 1, k)
        với m là số ô hợp lệ (trên 5x5 có 4 vật cản: m = 21, num_dust = 3 -> 28.371).
        """
        m = len(self.valid_cells)
        dust_configs_per_cell = sum(
            math.comb(m - 1, k) for k in range(self.num_dust + 1)
        )
        return m * dust_configs_per_cell

    def _generate_state_space(self) -> List[State]:
        """
        Sinh toàn bộ tập trạng thái S = {(x, y, dust_bitmask)}.

        Lưu ý quan trọng theo mục 3.2.1 báo cáo & logic vacuum_env.py:
        - Ô mà robot đang đứng KHÔNG chứa bụi (vì ngay khi robot bước vào ô bụi,
          môi trường xóa bụi khỏi active_dust trước khi trả về trạng thái mới).
        - Do đó bit của ô (x, y) trong dust_bitmask luôn bằng 0.
        """
        states: List[State] = []

        if self.all_dust_configs:
            # --- CHẾ ĐỘ TOÀN CỤC (khớp báo cáo: 28.371 trạng thái trên lưới 5x5) ---
            estimated = self._estimate_global_state_count()
            if estimated > self.MAX_GLOBAL_STATES:
                raise MemoryError(
                    f"Không gian trạng thái toàn cục quá lớn ({estimated:,} trạng thái, "
                    f"vượt ngưỡng {self.MAX_GLOBAL_STATES:,}). "
                    "Hãy dùng all_dust_configs=False để chỉ giải cho bản đồ bụi hiện tại."
                )

            # Tính sẵn bit cho từng ô hợp lệ để tạo mask nhanh
            cell_bits: Dict[Position, int] = {
                cell: self._cell_bit(cell[0], cell[1]) for cell in self.valid_cells
            }

            # Sinh tất cả các bitmask có từ 0 đến num_dust ô bụi trong tập các ô hợp lệ
            all_masks: List[int] = [0]
            valid_bits = [cell_bits[cell] for cell in self.valid_cells]
            for k in range(1, self.num_dust + 1):
                for combo in combinations(valid_bits, k):
                    mask = 0
                    for bit in combo:
                        mask |= bit
                    all_masks.append(mask)

            # Ghép từng vị trí robot (x, y) với các mask KHÔNG bật bit tại (x, y)
            for x, y in self.valid_cells:
                robot_bit = cell_bits[(x, y)]
                for mask in all_masks:
                    if not (mask & robot_bit):
                        states.append((x, y, mask))
        else:
            # --- CHẾ ĐỘ ĐƠN BẢN ĐỒ (chỉ xét các tập con của env.initial_dust) ---
            # Với 3 ô bụi cố định trên lưới 5x5:
            # - 18 ô không phải bụi: mỗi ô có 2^3 = 8 mask -> 144 trạng thái
            # -  3 ô là vị trí bụi : ô đó đã hút nên còn 2^2 = 4 mask -> 12 trạng thái
            # => Tổng: 156 trạng thái (tập đóng hoàn toàn dưới mọi hành động).
            dust_bits = [self._cell_bit(px, py) for px, py in self.initial_dust]
            subset_masks: List[int] = []
            for subset_idx in range(1 << len(dust_bits)):
                mask = 0
                for bit_pos, cell_bit in enumerate(dust_bits):
                    if (subset_idx >> bit_pos) & 1:
                        mask |= cell_bit
                subset_masks.append(mask)

            for x, y in self.valid_cells:
                robot_bit = self._cell_bit(x, y)
                for mask in subset_masks:
                    if not (mask & robot_bit):
                        states.append((x, y, mask))

        return states

    def deterministic_transition(self, state: State, action: int) -> Tuple[State, float]:
        """
        Mô hình chuyển trạng thái TẤT ĐỊNH T(s, a) -> (s', r).
        Cài đặt giống hệt các bước tính trong VacuumGridEnv.step() (khi không trượt):

        1. Nếu đâm biên hoặc vật cản:
           - Giữ nguyên tọa độ (x, y) và dust_bitmask.
           - Phần thưởng: -20.0.
        2. Nếu di chuyển hợp lệ sang (nx, ny):
           - Cộng chi phí di chuyển: -1.0.
           - Nếu ô (nx, ny) đang có bụi (bit tương ứng đang bật trong mask):
             + Tắt bit đó: next_mask = mask ^ target_bit.
             + Cộng thưởng hút bụi: +20.0 (lúc này tổng là +19.0).
             + Nếu sau khi hút mà next_mask == 0 (hết sạch bụi):
               cộng thêm thưởng hoàn thành +100.0 (lúc này tổng là +119.0).
        """
        x, y, mask = state
        nx, ny, is_collision, target_bit = self._move_table[(x, y, action)]

        if is_collision:
            return (x, y, mask), self.REWARD_COLLISION

        reward = self.REWARD_STEP
        next_mask = mask

        if mask & target_bit:
            next_mask = mask ^ target_bit
            reward += self.REWARD_CLEAN_DUST
            if next_mask == 0:
                reward += self.REWARD_ALL_CLEANED

        return (nx, ny, next_mask), reward

    def get_transitions(self, state: State, action: int) -> List[Transition]:
        """
        Trả về phân phối chuyển trạng thái P(s' | s, a) dưới dạng danh sách:
            [(xác suất p, trạng thái kế tiếp s', phần thưởng r), ...]

        Khớp chính xác với cơ chế trượt trong vacuum_env.py (dòng 258-260):
            if random.random() < stochastic_prob:
                effective_action = random.choice([0, 1, 2, 3])

        Suy ra:
        - Nếu stochastic_prob == 0: xác suất 1.0 thực hiện đúng `action`.
        - Nếu stochastic_prob == p > 0:
          + Thực hiện đúng `action`: xác suất (1 - p) + p/4 = 1 - 0.75*p.
          + Trượt sang mỗi hướng còn lại: xác suất p/4.
        """
        if self.stochastic_prob == 0.0:
            next_state, reward = self.deterministic_transition(state, action)
            return [(1.0, next_state, reward)]

        p = self.stochastic_prob
        slip_each = p / len(self.actions)
        transitions: List[Transition] = []
        for actual_action in self.actions:
            prob = (1.0 - p) + slip_each if actual_action == action else slip_each
            next_state, reward = self.deterministic_transition(state, actual_action)
            transitions.append((prob, next_state, reward))
        return transitions

    def compute_q_value(
        self, state: State, action: int, value_table: Optional[Dict[State, float]] = None
    ) -> float:
        """
        Tính giá trị hành động Q(s, a) từ bảng giá trị trạng thái V hiện có:
            Q(s, a) = sum_{(p, s', r)} p * [ r + gamma * V(s') ]
        """
        v_map = self.V if value_table is None else value_table
        q_val = 0.0
        for prob, next_state, reward in self.get_transitions(state, action):
            q_val += prob * (reward + self.gamma * v_map[next_state])
        return q_val

    def train(self) -> int:
        """
        Chạy thuật toán Value Iteration theo đúng mã giả mục 4.2.1.3 trong báo cáo:
        1. Khởi tạo V_old(s) = 0 với mọi s thuộc S.
        2. Lặp đồng bộ (Synchronous update):
           - Với mỗi trạng thái chưa kết thúc (mask != 0):
                 V_new(s) = max_{a in A} Q(s, a)
                 delta = max(delta, |V_new(s) - V_old(s)|)
           - Trạng thái kết thúc (mask == 0): giữ nguyên V_new(s) = 0.
           - Gán V_old <- V_new.
           - Dừng khi delta < theta (hoặc đạt max_iterations).
        3. Trích xuất chính sách tối ưu:
                 pi*(s) = argmax_{a in A} Q*(s, a)

        Trả về:
            Số vòng lặp cần thiết để hội tụ.
        """
        started_at = time.perf_counter()

        # Reset lại bảng V về 0 mỗi lần gọi train() để đảm bảo sạch sẽ
        v_old: Dict[State, float] = {state: 0.0 for state in self.states}

        # Lọc sẵn các trạng thái chưa kết thúc (mask != 0);
        # Các trạng thái kết thúc (mask == 0) luôn có V = 0 nên không cần tính lại mỗi vòng.
        non_terminal_states: List[State] = [s for s in self.states if s[2] != 0]

        gamma = self.gamma
        actions = self.actions
        move_table = self._move_table
        is_deterministic = self.stochastic_prob == 0.0
        reward_collision = self.REWARD_COLLISION
        reward_step = self.REWARD_STEP
        reward_clean = self.REWARD_CLEAN_DUST
        reward_done = self.REWARD_ALL_CLEANED

        iteration = 0
        delta = 0.0

        # --- PHA 1: LẶP CẬP NHẬT GIÁ TRỊ TRẠNG THÁI (VALUE UPDATE) ---
        while iteration < self.max_iterations:
            iteration += 1
            delta = 0.0
            # Bảng giá trị mới cho vòng lặp k + 1 (trạng thái kết thúc giữ sẵn 0.0)
            v_new: Dict[State, float] = v_old.copy()

            if is_deterministic:
                # Đường chạy nhanh cho môi trường tất định (tương đương 100% compute_q_value)
                for state in non_terminal_states:
                    x, y, mask = state
                    best_q = -float("inf")

                    for action in actions:
                        nx, ny, is_collision, target_bit = move_table[(x, y, action)]
                        if is_collision:
                            q = reward_collision + gamma * v_old[state]
                        else:
                            r = reward_step
                            next_mask = mask
                            if mask & target_bit:
                                next_mask = mask ^ target_bit
                                r += reward_clean
                                if next_mask == 0:
                                    r += reward_done
                            q = r + gamma * v_old[(nx, ny, next_mask)]

                        if q > best_q:
                            best_q = q

                    diff = abs(best_q - v_old[state])
                    if diff > delta:
                        delta = diff
                    v_new[state] = best_q
            else:
                # Đường chạy tổng quát cho môi trường có trượt ngẫu nhiên (stochastic_prob > 0)
                for state in non_terminal_states:
                    best_q = max(
                        self.compute_q_value(state, action, v_old)
                        for action in actions
                    )
                    diff = abs(best_q - v_old[state])
                    if diff > delta:
                        delta = diff
                    v_new[state] = best_q

            # Cập nhật đồng bộ: V_old <- V_new
            v_old = v_new

            # Kiểm tra điều kiện hội tụ: delta < theta
            if delta < self.theta:
                break

        self.V = v_old

        # --- PHA 2: TRÍCH XUẤT CHÍNH SÁCH TỐI ƯU pi*(s) = argmax_a Q*(s, a) ---
        self.policy = {}
        for state in non_terminal_states:
            best_action = actions[0]
            best_q = -float("inf")
            for action in actions:
                q = self.compute_q_value(state, action, self.V)
                if q > best_q:
                    best_q = q
                    best_action = action
            self.policy[state] = best_action

        self.is_trained = True
        self.iterations = iteration
        self.last_delta = delta
        self.train_time_seconds = time.perf_counter() - started_at
        return iteration

    def get_action(self, state: State) -> int:
        """
        Trả về hành động tối ưu pi*(s) tại trạng thái `state = (x, y, dust_bitmask)`.
        Chữ ký hàm này tương thích trực tiếp với `env.animate_matplotlib(policy=agent.get_action)`.
        """
        if not self.is_trained:
            raise RuntimeError("Chưa huấn luyện! Hãy gọi agent.train() trước khi lấy hành động.")
        if state[2] == 0:
            raise ValueError(f"Trạng thái {state} đã sạch hết bụi (trạng thái kết thúc).")
        if state not in self.policy:
            raise KeyError(
                f"Trạng thái {state} không nằm trong bảng chính sách đã tính. "
                "Nếu môi trường đổi vị trí bụi ngẫu nhiên giữa các lượt, hãy khởi tạo "
                "ValueIterationAgent(..., all_dust_configs=True) hoặc gọi lại train()."
            )
        return self.policy[state]

    def policy_for_env(self, env: VacuumGridEnv) -> int:
        """
        Hàm adapter để gắn trực tiếp vào `compare_algorithms.POLICIES`
        (vì `compare_algorithms.py` gọi `policy(env)` thay vì `policy(state)`).
        """
        return self.get_action(env.get_state())

    def run_episode(
        self,
        env: Optional[VacuumGridEnv] = None,
        reset: bool = True,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Chạy thử 1 episode với chính sách tối ưu đã tìm được và trả về các chỉ số đánh giá.
        """
        target_env = self.env if env is None else env
        if reset:
            state, _ = target_env.reset()
        else:
            state = target_env.get_state()

        initial_dust_count = len(target_env.active_dust)
        total_reward = 0.0
        collision_count = 0
        done = False
        is_success = False

        if verbose:
            print("\n" + "=" * 60)
            print(" MÔ PHỎNG ROBOT HÚT BỤI THEO CHÍNH SÁCH VALUE ITERATION")
            print("=" * 60)
            print(f"Vị trí bụi ban đầu: {list(target_env.initial_dust)}")
            print(f"Giá trị tối ưu V*(s0): {self.V.get(state, 0.0):.4f}")
            print(target_env.render_ascii())

        while not done:
            action = self.get_action(state)
            action_name = VacuumGridEnv.ACTION_NAMES[action]
            next_state, reward, terminated, truncated, info = target_env.step(action)

            total_reward += reward
            if info["collision"]:
                collision_count += 1
            is_success = terminated
            done = terminated or truncated

            if verbose:
                print(
                    f"\nBước {info['step']:>2}: [{action_name}] | "
                    f"Reward bước: {reward:+6.1f} | Tổng: {total_reward:+7.1f}"
                )
                if info["cleaned_dust"]:
                    print("  -> Đã hút sạch 1 ô bụi!")
                if info["collision"]:
                    print("  -> Va chạm biên/vật cản!")
                print(target_env.render_ascii())

            state = next_state

        cleaned_count = initial_dust_count - len(target_env.active_dust)
        cleaned_ratio = (
            100.0 * cleaned_count / initial_dust_count if initial_dust_count > 0 else 100.0
        )

        stats: Dict[str, Any] = {
            "is_success": is_success,
            "total_steps": target_env.current_step,
            "total_reward": total_reward,
            "cleaned_ratio": cleaned_ratio,
            "collision_count": collision_count,
            "dust_remaining": len(target_env.active_dust),
        }

        if verbose:
            status_text = "THÀNH CÔNG (Dọn sạch 100% bụi)" if is_success else "HẾT BƯỚC"
            print("\n" + "=" * 60)
            print(" TỔNG KẾT EPISODE")
            print("=" * 60)
            print(f"- Trạng thái kết thúc : {status_text}")
            print(f"- Tổng số bước        : {stats['total_steps']}")
            print(f"- Tổng phần thưởng    : {stats['total_reward']:.1f}")
            print(f"- Tỷ lệ làm sạch      : {stats['cleaned_ratio']:.1f}%")
            print(f"- Số lần va chạm      : {stats['collision_count']}")
            print("=" * 60 + "\n")

        return stats


def compare_with_bfs(
    episodes: int = 30,
    seed: int = 42,
    max_steps: int = 100,
    gamma: float = 0.9,
    theta: float = 1e-6,
    stochastic_prob: float = 0.0,
) -> None:
    """
    So sánh trực tiếp Value Iteration (train 1 lần trên toàn bộ 28.371 trạng thái)
    với chính sách tham lam bụi gần nhất (BFS) trên cùng bộ kịch bản từ compare_algorithms.py.
    """
    from compare_algorithms import make_scenarios, nearest_dust_policy

    # 1. Huấn luyện Value Iteration 1 lần duy nhất cho toàn bộ bản đồ 5x5 (4 vật cản, 3 bụi)
    base_env = VacuumGridEnv(max_steps=max_steps, stochastic_prob=stochastic_prob)
    vi_agent = ValueIterationAgent(
        env=base_env,
        gamma=gamma,
        theta=theta,
        all_dust_configs=True,
    )
    vi_agent.train()

    print(
        f"Value Iteration đã hội tụ sau {vi_agent.iterations} vòng lặp "
        f"trong {vi_agent.train_time_seconds:.3f}s "
        f"({len(vi_agent.states):,} trạng thái, stochastic_prob={stochastic_prob}).\n"
    )

    # 2. Chạy đánh giá trên cùng bộ kịch bản ngẫu nhiên
    scenarios = make_scenarios(episodes=episodes, seed=seed, grid_size=5, num_dust=3)
    policies = {
        "Value Iteration (DP)": vi_agent.policy_for_env,
        "Bụi gần nhất (BFS)": nearest_dust_policy,
    }

    print(f"So sánh trên {episodes} bản đồ ngẫu nhiên (seed={seed}):")
    print(
        f"{'Thuật toán':<24} {'Thành công':>11} {'Bước TB':>10} "
        f"{'Reward TB':>12} {'Va chạm TB':>12}"
    )
    print("-" * 73)

    for name, policy_fn in policies.items():
        success_count = 0
        total_steps = 0
        total_reward = 0.0
        total_collisions = 0

        for dust_positions in scenarios:
            env = VacuumGridEnv(
                width=5,
                height=5,
                num_dust=3,
                dust_positions=dust_positions,
                max_steps=max_steps,
                stochastic_prob=stochastic_prob,
            )
            done = False
            while not done:
                _, reward, terminated, truncated, info = env.step(policy_fn(env))
                total_reward += reward
                total_collisions += int(info["collision"])
                if terminated:
                    success_count += 1
                done = terminated or truncated
            total_steps += env.current_step

        print(
            f"{name:<24} "
            f"{100.0 * success_count / episodes:>10.1f}% "
            f"{total_steps / episodes:>10.2f} "
            f"{total_reward / episodes:>12.2f} "
            f"{total_collisions / episodes:>12.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy thuật toán Value Iteration trên môi trường VacuumGridEnv."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "gui", "compare"),
        default="demo",
        help=(
            "demo: chạy 1 lượt in ASCII trên terminal; "
            "gui: mở cửa sổ Matplotlib animation (tự chạy nhiều lượt bụi ngẫu nhiên); "
            "compare: so sánh VI với BFS trên nhiều bản đồ ngẫu nhiên."
        ),
    )
    parser.add_argument(
        "--single-map",
        action="store_true",
        help="Chỉ giải cho 1 bộ vị trí bụi cố định (156 trạng thái) thay vì toàn cục (28.371).",
    )
    parser.add_argument("--gamma", type=float, default=0.9, help="Hệ số chiết khấu (mặc định: 0.9).")
    parser.add_argument("--theta", type=float, default=1e-6, help="Ngưỡng hội tụ (mặc định: 1e-6).")
    parser.add_argument(
        "--stochastic",
        type=float,
        default=0.0,
        help="Xác suất trượt ngẫu nhiên stochastic_prob (mặc định: 0.0).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=30,
        help="Số bản đồ ngẫu nhiên khi chạy --mode compare (mặc định: 30).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed sinh bản đồ (mặc định: 42).")
    parser.add_argument(
        "--interval-ms",
        type=int,
        default=400,
        help="Độ trễ giữa các bước ở chế độ --mode gui, đơn vị ms (mặc định: 400).",
    )
    return parser.parse_args()


def main() -> None:
    # Hỗ trợ in tiếng Việt UTF-8 trên terminal Windows
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")

    args = parse_args()

    if args.mode == "compare":
        compare_with_bfs(
            episodes=args.episodes,
            seed=args.seed,
            gamma=args.gamma,
            theta=args.theta,
            stochastic_prob=args.stochastic,
        )
        return

    # Khởi tạo môi trường mặc định 5x5 của Đào Thị Yến (4 vật cản cố định, 3 bụi ngẫu nhiên)
    if args.single_map:
        env = VacuumGridEnv(
            dust_positions=[(0, 2), (2, 4), (4, 2)],
            stochastic_prob=args.stochastic,
        )
    else:
        env = VacuumGridEnv(stochastic_prob=args.stochastic)

    agent = ValueIterationAgent(
        env=env,
        gamma=args.gamma,
        theta=args.theta,
        all_dust_configs=not args.single_map,
    )

    print("Đang giải bài toán MDP bằng Value Iteration...")
    agent.train()
    print(f"- Chế độ không gian trạng thái : {'Đơn bản đồ' if args.single_map else 'Toàn cục (mọi 3 bụi ngẫu nhiên)'}")
    print(f"- Tổng số trạng thái |S|       : {len(agent.states):,}")
    print(f"- Số vòng lặp đến khi hội tụ   : {agent.iterations} (delta = {agent.last_delta:.2e})")
    print(f"- Thời gian tính toán          : {agent.train_time_seconds:.3f} giây")

    if args.mode == "gui":
        print("Mở cửa sổ Matplotlib... (đóng cửa sổ để kết thúc)")
        env.animate_matplotlib(policy=agent.get_action, interval_ms=args.interval_ms)
    else:
        agent.run_episode(env=env, reset=False, verbose=True)


if __name__ == "__main__":
    main()
