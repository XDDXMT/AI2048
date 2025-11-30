import pygame, sys, random, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from numba import njit
import pickle
import os

# -------- 游戏设置 --------
SIZE = 4
CELL_SIZE = 120
CELL_PADDING = 15
TOP_PADDING = 120
WIDTH = SIZE * CELL_SIZE + (SIZE + 1) * CELL_PADDING + 250
HEIGHT = SIZE * CELL_SIZE + (SIZE + 1) * CELL_PADDING + TOP_PADDING + 100
FPS = 120
TARGET = 2048
EXPECTIMAX_DEPTH = 3

# -------- 延迟控制 --------
ENABLE_DELAY = False
MOVE_DELAY = 0.1

# -------- 经验系统 --------
EXPERIENCE_FILE = "ai_experience.pkl"


class AIExperience:
    def __init__(self):
        self.games_played = 0
        self.successful_games = 0
        self.failed_games = 0
        self.max_tile_history = []
        self.move_count_history = []
        self.score_history = []
        self.common_failure_patterns = {}  # 存储常见的失败模式
        self.successful_strategies = {}  # 存储成功的策略
        self.learned_weights = {  # 学习到的权重调整
            'empty_weight': 100000,
            'smoothness_weight': 10,
            'monotonicity_weight': 1000,
            'corner_weight': 1,
            'edge_weight': 1,
            'merge_weight': 100,
            'max_weight': 1000,
            'snake_weight': 1
        }

    def load(self):
        """从文件加载经验数据"""
        if os.path.exists(EXPERIENCE_FILE):
            try:
                with open(EXPERIENCE_FILE, 'rb') as f:
                    data = pickle.load(f)
                    self.__dict__.update(data)
                print(f"已加载AI经验数据，已玩{self.games_played}局游戏")
            except:
                print("无法加载经验数据，将使用默认设置")

    def save(self):
        """保存经验数据到文件"""
        try:
            with open(EXPERIENCE_FILE, 'wb') as f:
                pickle.dump(self.__dict__, f)
        except:
            print("无法保存经验数据")

    def record_game(self, max_tile, moves, score, success):
        """记录一局游戏的结果"""
        self.games_played += 1
        self.max_tile_history.append(max_tile)
        self.move_count_history.append(moves)
        self.score_history.append(score)

        if success:
            self.successful_games += 1
        else:
            self.failed_games += 1

        # 每10局游戏调整一次权重
        if self.games_played % 10 == 0:
            self.adjust_weights()

    def adjust_weights(self):
        """根据历史表现调整启发式函数的权重"""
        if len(self.max_tile_history) < 10:
            return

        # 计算最近10局的平均最大方块
        recent_max_tiles = self.max_tile_history[-10:]
        avg_max_tile = sum(recent_max_tiles) / len(recent_max_tiles)

        # 根据表现调整权重
        if avg_max_tile < 512:
            # 表现不佳，增加空单元格和合并潜力的权重
            self.learned_weights['empty_weight'] = min(150000, int(self.learned_weights['empty_weight'] * 1.1))
            self.learned_weights['merge_weight'] = min(150, int(self.learned_weights['merge_weight'] * 1.1))
        elif avg_max_tile > 1024:
            # 表现良好，增加单调性和平滑度权重
            self.learned_weights['monotonicity_weight'] = min(1500,
                                                              int(self.learned_weights['monotonicity_weight'] * 1.05))
            self.learned_weights['smoothness_weight'] = min(15, int(self.learned_weights['smoothness_weight'] * 1.05))

        print(f"调整权重: 平均最大方块={avg_max_tile:.0f}")

    def get_success_rate(self):
        """获取成功率"""
        if self.games_played == 0:
            return 0
        return self.successful_games / self.games_played * 100

    def get_statistics(self):
        """获取统计信息"""
        if not self.max_tile_history:
            return "暂无数据"

        avg_max = sum(self.max_tile_history) / len(self.max_tile_history)
        avg_moves = sum(self.move_count_history) / len(self.move_count_history)
        avg_score = sum(self.score_history) / len(self.score_history)

        return f"总局数: {self.games_played}, 成功率: {self.get_success_rate():.1f}%, 平均最大方块: {avg_max:.0f}, 平均步数: {avg_moves:.0f}, 平均分数: {avg_score:.0f}"


# 初始化经验系统
ai_experience = AIExperience()
ai_experience.load()

# -------- 颜色表 --------
COLOR_DICT = {0: (205, 193, 180), 2: (238, 228, 218), 4: (237, 224, 200),
              8: (242, 177, 121), 16: (245, 149, 99), 32: (246, 124, 95),
              64: (246, 94, 59), 128: (237, 207, 114), 256: (237, 204, 97),
              512: (237, 200, 80), 1024: (237, 197, 63), 2048: (237, 194, 46)}
for i in range(4096, TARGET * 2, 4096):
    COLOR_DICT[i] = (random.randint(50, 250), random.randint(50, 250), random.randint(50, 250))


# -------- 优化后的滑动函数 --------
@njit
def slide_numba(row):
    new_row = row[row != 0]
    merged = []
    score = 0
    i = 0

    while i < len(new_row):
        if i + 1 < len(new_row) and new_row[i] == new_row[i + 1]:
            merged_value = new_row[i] * 2
            merged.append(merged_value)
            score += merged_value
            i += 2
        else:
            merged.append(new_row[i])
            i += 1

    merged += [0] * (len(row) - len(merged))
    return np.array(merged, dtype=np.int32), score


# -------- 游戏逻辑 --------
class Game2048:
    def __init__(self):
        self.board = np.zeros((SIZE, SIZE), dtype=np.int32)
        self.score = 0
        self.moves = 0
        self.max_tile = 0
        self.add_new_tile()
        self.add_new_tile()

    def add_new_tile(self):
        empty_cells = list(zip(*np.where(self.board == 0)))
        if empty_cells:
            y, x = random.choice(empty_cells)
            self.board[y][x] = 2 if random.random() < 0.9 else 4
            self.max_tile = max(self.max_tile, self.board[y][x])

    def move(self, direction):
        original_board = self.board.copy()
        move_score = 0

        if direction == 'left':
            for i in range(SIZE):
                row, score = slide_numba(self.board[i])
                self.board[i] = row
                move_score += score
        elif direction == 'right':
            for i in range(SIZE):
                row, score = slide_numba(self.board[i][::-1])
                self.board[i] = row[::-1]
                move_score += score
        elif direction == 'up':
            for i in range(SIZE):
                col, score = slide_numba(self.board[:, i])
                self.board[:, i] = col
                move_score += score
        elif direction == 'down':
            for i in range(SIZE):
                col, score = slide_numba(self.board[:, i][::-1])
                self.board[:, i] = col[::-1]
                move_score += score

        self.score += move_score
        moved = not np.array_equal(original_board, self.board)

        if moved:
            self.add_new_tile()
            self.moves += 1
            self.max_tile = max(self.max_tile, np.max(self.board))

        return moved

    def is_game_over(self):
        if np.any(self.board == 0):
            return False

        for y in range(SIZE):
            for x in range(SIZE - 1):
                if self.board[y, x] == self.board[y, x + 1]:
                    return False
        for x in range(SIZE):
            for y in range(SIZE - 1):
                if self.board[y, x] == self.board[y + 1, x]:
                    return False

        return True

    def is_target_reached(self, target=TARGET):
        return np.any(self.board >= target)


# -------- 基于经验的启发式评分函数 --------
def calculate_heuristic(board):
    """使用学习到的权重的启发式函数"""
    empty_cells = np.sum(board == 0)
    max_tile = np.max(board)

    # 使用经验系统学习到的权重
    weights = ai_experience.learned_weights

    # 1. 空单元格权重（最重要）
    empty_weight = empty_cells * weights['empty_weight']

    # 2. 平滑度（相邻格子差异越小越好）
    smoothness = 0
    for y in range(SIZE):
        for x in range(SIZE - 1):
            if board[y, x] != 0 and board[y, x + 1] != 0:
                diff = abs(board[y, x] - board[y, x + 1])
                smoothness -= diff
    for y in range(SIZE - 1):
        for x in range(SIZE):
            if board[y, x] != 0 and board[y + 1, x] != 0:
                diff = abs(board[y, x] - board[y + 1, x])
                smoothness -= diff

    # 3. 单调性（鼓励数字按顺序排列）
    monotonicity = 0
    for y in range(SIZE):
        row = board[y]
        left_mono = 0
        for x in range(SIZE - 1):
            if row[x] >= row[x + 1] and row[x] != 0:
                left_mono += 1
        right_mono = 0
        for x in range(SIZE - 1, 0, -1):
            if row[x] >= row[x - 1] and row[x] != 0:
                right_mono += 1
        monotonicity += max(left_mono, right_mono)

    # 4. 角落权重（鼓励大数字在角落）
    corner_bonus = 0
    corners = [(0, 0), (0, SIZE - 1), (SIZE - 1, 0), (SIZE - 1, SIZE - 1)]
    for cy, cx in corners:
        if board[cy, cx] == max_tile:
            corner_bonus += max_tile * weights['corner_weight']

    # 5. 边缘权重（鼓励大数字在边缘）
    edge_bonus = 0
    for y in range(SIZE):
        for x in range(SIZE):
            if (y == 0 or y == SIZE - 1 or x == 0 or x == SIZE - 1) and board[y, x] > 0:
                edge_bonus += board[y, x] * weights['edge_weight']

    # 6. 合并潜力（评估可能的合并机会）
    merge_potential = 0
    for y in range(SIZE):
        for x in range(SIZE):
            if board[y, x] == 0:
                continue
            for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                ny, nx = y + dy, x + dx
                if 0 <= ny < SIZE and 0 <= nx < SIZE and board[ny, nx] == board[y, x]:
                    merge_potential += board[y, x]
                    break

    # 7. 最大数字权重
    max_weight = max_tile * weights['max_weight']

    # 8. 蛇形权重（鼓励蛇形排列，有利于合并）
    snake_weight = 0
    snake_order = []
    for y in range(SIZE):
        if y % 2 == 0:
            for x in range(SIZE):
                snake_order.append((y, x))
        else:
            for x in range(SIZE - 1, -1, -1):
                snake_order.append((y, x))

    for i in range(len(snake_order)):
        y, x = snake_order[i]
        if board[y, x] > 0:
            snake_weight += board[y, x] * (len(snake_order) - i) * weights['snake_weight']

    return (empty_weight +
            smoothness * weights['smoothness_weight'] +
            monotonicity * weights['monotonicity_weight'] +
            corner_bonus +
            edge_bonus +
            merge_potential * weights['merge_weight'] +
            max_weight +
            snake_weight)


def heuristic(board):
    return calculate_heuristic(board)


# -------- 辅助函数 --------
@njit
def is_game_over_static(board):
    """静态检查游戏是否结束"""
    if np.any(board == 0):
        return False

    for y in range(SIZE):
        for x in range(SIZE - 1):
            if board[y, x] == board[y, x + 1]:
                return False
    for x in range(SIZE):
        for y in range(SIZE - 1):
            if board[y, x] == board[y + 1, x]:
                return False

    return True


def simulate_move(board, direction):
    """模拟移动并返回新棋盘、是否移动和得分"""
    new_board = board.copy()
    moved = False
    score = 0

    if direction == 'left':
        for i in range(SIZE):
            row, s = slide_numba(new_board[i])
            new_board[i] = row
            score += s
            if not np.array_equal(row, board[i]):
                moved = True
    elif direction == 'right':
        for i in range(SIZE):
            row, s = slide_numba(new_board[i][::-1])
            new_board[i] = row[::-1]
            score += s
            if not np.array_equal(row[::-1], board[i]):
                moved = True
    elif direction == 'up':
        for i in range(SIZE):
            col, s = slide_numba(new_board[:, i])
            new_board[:, i] = col
            score += s
            if not np.array_equal(col, board[:, i]):
                moved = True
    elif direction == 'down':
        for i in range(SIZE):
            col, s = slide_numba(new_board[:, i][::-1])
            new_board[:, i] = col[::-1]
            score += s
            if not np.array_equal(col[::-1], board[:, i]):
                moved = True

    return new_board, moved, score


def max_tile_distance(board, pos):
    """计算位置与最大数字的距离，距离越小越好"""
    max_tile = np.max(board)
    max_positions = list(zip(*np.where(board == max_tile)))
    if not max_positions:
        return 0

    min_distance = float('inf')
    for mp in max_positions:
        distance = abs(mp[0] - pos[0]) + abs(mp[1] - pos[1])
        if distance < min_distance:
            min_distance = distance

    return -min_distance


# -------- 基于经验的Expectimax算法 --------
def expectimax(board, depth, is_player=True, alpha=-float('inf'), beta=float('inf')):
    # 根据经验调整搜索深度
    adjusted_depth = EXPECTIMAX_DEPTH
    if ai_experience.games_played > 10:
        # 如果成功率低，增加搜索深度
        if ai_experience.get_success_rate() < 20:
            adjusted_depth = min(4, EXPECTIMAX_DEPTH + 1)
        # 如果成功率高，可以稍微降低深度以提高速度
        elif ai_experience.get_success_rate() > 50:
            adjusted_depth = max(2, EXPECTIMAX_DEPTH - 1)

    if depth == 0 or adjusted_depth == 0:
        return heuristic(board)

    if is_game_over_static(board):
        return heuristic(board)

    if is_player:
        max_eval = -float('inf')
        # 根据经验调整移动顺序
        moves = ['up', 'left', 'down', 'right']
        if ai_experience.games_played > 5:
            # 如果向上移动通常更有效，优先尝试
            if ai_experience.successful_games > ai_experience.failed_games:
                moves = ['up', 'left', 'right', 'down']  # 调整顺序

        for move in moves:
            new_board, moved, _ = simulate_move(board, move)
            if moved:
                eval_score = expectimax(new_board, depth - 1, False, alpha, beta)
                if eval_score > max_eval:
                    max_eval = eval_score
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
        return max_eval
    else:
        empty_cells = list(zip(*np.where(board == 0)))
        if not empty_cells:
            return heuristic(board)

        total_eval = 0
        count = 0

        # 根据经验调整空位选择策略
        empty_cells = sorted(empty_cells,
                             key=lambda pos: max_tile_distance(board, pos),
                             reverse=True)

        # 根据经验调整考虑的空位数
        num_positions = 2
        if ai_experience.games_played > 10 and ai_experience.get_success_rate() < 30:
            num_positions = 3  # 如果成功率低，考虑更多可能性

        for y, x in empty_cells[:min(num_positions, len(empty_cells))]:
            for tile, prob in [(2, 0.9), (4, 0.1)]:
                new_board = board.copy()
                new_board[y, x] = tile
                eval_score = expectimax(new_board, depth - 1, True, alpha, beta)
                total_eval += prob * eval_score
                count += prob

        return total_eval / count if count > 0 else heuristic(board)


# -------- 基于经验的AI移动选择 --------
def ai_move_expectimax(game):
    directions = ['up', 'left', 'down', 'right']
    best_direction = None
    best_eval = -float('inf')

    # 快速预评估
    quick_evals = {}
    for direction in directions:
        new_board, moved, score = simulate_move(game.board, direction)
        if moved:
            quick_evals[direction] = heuristic(new_board) + score * 10
        else:
            quick_evals[direction] = -float('inf')

    # 根据经验调整方向排序
    sorted_directions = sorted(directions, key=lambda d: quick_evals[d], reverse=True)

    # 根据经验调整搜索深度
    search_depth = EXPECTIMAX_DEPTH
    if ai_experience.games_played > 10:
        if ai_experience.get_success_rate() < 20:
            search_depth = min(4, EXPECTIMAX_DEPTH + 1)

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_dir = {}

        # 根据经验调整评估的方向数量
        num_directions = 3
        if ai_experience.games_played > 5 and ai_experience.get_success_rate() < 30:
            num_directions = 4  # 如果成功率低，评估所有方向

        for direction in sorted_directions[:num_directions]:
            if quick_evals[direction] == -float('inf'):
                continue

            temp_game = Game2048()
            temp_game.board = game.board.copy()

            if temp_game.move(direction):
                future = executor.submit(expectimax, temp_game.board, search_depth - 1, False)
                future_to_dir[future] = direction

        # 获取结果
        for future in future_to_dir:
            try:
                eval_score = future.result(timeout=3)
                direction = future_to_dir[future]

                if eval_score > best_eval:
                    best_eval = eval_score
                    best_direction = direction
            except:
                continue

    # 如果没有找到有效移动，使用预评估结果
    if best_direction is None and any(v > -float('inf') for v in quick_evals.values()):
        best_direction = max(quick_evals, key=quick_evals.get)

    return best_direction


# -------- 游戏可视化 --------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("2048 AI with Experience Learning")
clock = pygame.time.Clock()


# 尝试加载中文字体
def get_font(size, bold=False):
    """获取支持中文的字体"""
    # 尝试加载系统中可能的中文字体
    chinese_fonts = [
        'SimHei',  # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'SimSun',  # 宋体
        'KaiTi',  # 楷体
        'FangSong',  # 仿宋
        'Arial Unicode MS',  # 国际字体
        'Arial'  # 备用
    ]

    for font_name in chinese_fonts:
        try:
            if bold:
                return pygame.font.SysFont(font_name, size, bold=True)
            else:
                return pygame.font.SysFont(font_name, size)
        except:
            continue

    # 如果都失败，使用默认字体
    return pygame.font.Font(None, size)


# 创建字体对象
font_large = get_font(40, bold=True)
font_medium = get_font(30)
font_small = get_font(24)
font_tiny = get_font(16)

start_time = time.time()
deadlock_count = 0
success_count = 0
game_paused = False


def draw_board(game, deadlock_count, success_count, game_paused, enable_delay):
    screen.fill((187, 173, 160))

    # 游戏信息 - 使用中文文本
    title_text = font_medium.render("2048 AI (经验学习)", True, (0, 0, 0))
    steps_text = font_medium.render(f"步数: {game.moves}", True, (0, 0, 0))
    score_text = font_medium.render(f"分数: {game.score}", True, (0, 0, 0))
    max_tile_text = font_medium.render(f"最大方块: {game.max_tile}", True, (0, 0, 0))

    elapsed = int(time.time() - start_time)
    minutes, seconds = divmod(elapsed, 60)
    time_text = font_medium.render(f"时间: {minutes:02d}:{seconds:02d}", True, (0, 0, 0))

    stats_text = font_small.render(f"死局: {deadlock_count} | 成功: {success_count}", True, (0, 0, 0))
    exp_text = font_tiny.render(ai_experience.get_statistics(), True, (0, 0, 0))

    screen.blit(title_text, (CELL_PADDING, CELL_PADDING // 2))
    screen.blit(steps_text, (CELL_PADDING, CELL_PADDING // 2 + 30))
    screen.blit(score_text, (WIDTH // 4, CELL_PADDING // 2 + 30))
    screen.blit(max_tile_text, (WIDTH // 2, CELL_PADDING // 2 + 30))
    screen.blit(time_text, (WIDTH * 3 // 4, CELL_PADDING // 2 + 30))
    screen.blit(stats_text, (WIDTH // 2 - 80, CELL_PADDING // 2 + 60))
    screen.blit(exp_text, (CELL_PADDING, CELL_PADDING // 2 + 90))

    # 控制提示 - 使用中文
    controls_text = font_tiny.render("空格: 暂停/继续 | R: 重置 | D: 切换延迟 | S: 保存经验", True, (0, 0, 0))
    screen.blit(controls_text, (WIDTH // 2 - 150, CELL_PADDING // 2 + 110))

    delay_status = font_tiny.render(f"延迟: {'开' if enable_delay else '关'} (D键切换)", True, (0, 0, 0))
    screen.blit(delay_status, (WIDTH - 150, CELL_PADDING // 2 + 110))

    # 如果游戏暂停，显示暂停信息
    if game_paused:
        pause_bg = pygame.Surface((WIDTH - 40, 60), pygame.SRCALPHA)
        pause_bg.fill((0, 0, 0, 180))
        screen.blit(pause_bg, (20, HEIGHT // 2 - 30))

        pause_text = font_medium.render("目标达成! 按空格继续", True, (255, 255, 255))
        screen.blit(pause_text, (WIDTH // 2 - pause_text.get_width() // 2, HEIGHT // 2 - 10))

    # 绘制棋盘
    for y in range(SIZE):
        for x in range(SIZE):
            val = game.board[y][x]
            color = COLOR_DICT.get(val, (60, 58, 50))

            rect = pygame.Rect(
                x * CELL_SIZE + (x + 1) * CELL_PADDING,
                y * CELL_SIZE + (y + 1) * CELL_PADDING + TOP_PADDING,
                CELL_SIZE, CELL_SIZE
            )

            pygame.draw.rect(screen, color, rect, border_radius=8)

            if val != 0:
                # 根据数字大小调整字体大小
                if val < 10:
                    text_size = 50
                elif val < 100:
                    text_size = 45
                elif val < 1000:
                    text_size = 40
                else:
                    text_size = 35

                # 创建合适大小的字体
                number_font = get_font(text_size, bold=True)

                # 选择文字颜色
                text_color = (119, 110, 101) if val <= 4 else (249, 246, 242)

                # 渲染文字
                text = number_font.render(str(val), True, text_color)
                text_rect = text.get_rect(center=rect.center)
                screen.blit(text, text_rect)


# -------- 主循环 --------
game = Game2048()
running = True
auto_play = True
last_move_time = time.time() if ENABLE_DELAY else 0

print("AI 2048游戏开始！目标：达到2048")
print(f"窗口大小: {WIDTH}x{HEIGHT}")
print(f"延迟设置: {'启用' if ENABLE_DELAY else '禁用'}")
print(f"AI经验: {ai_experience.get_statistics()}")

while running:
    clock.tick(FPS)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                if game_paused:
                    game_paused = False
                    auto_play = True
                    game = Game2048()
                    print("开始新游戏")
                else:
                    auto_play = not auto_play
                    print("自动游戏：" + ("开启" if auto_play else "关闭"))
            elif event.key == pygame.K_r:
                game = Game2048()
                game_paused = False
                auto_play = True
                print("游戏重置")
            elif event.key == pygame.K_d:
                ENABLE_DELAY = not ENABLE_DELAY
                if ENABLE_DELAY:
                    last_move_time = time.time()
                print(f"延迟设置: {'启用' if ENABLE_DELAY else '禁用'}")
            elif event.key == pygame.K_s:
                ai_experience.save()
                print("经验数据已保存")

    should_move = False
    if ENABLE_DELAY:
        should_move = auto_play and not game_paused and (time.time() - last_move_time > MOVE_DELAY)
    else:
        should_move = auto_play and not game_paused

    if should_move:
        if game.is_game_over():
            print(f"游戏结束！最大方块: {game.max_tile}, 步数: {game.moves}")
            # 记录失败经验
            ai_experience.record_game(game.max_tile, game.moves, game.score, False)
            deadlock_count += 1
            game = Game2048()
        elif game.is_target_reached():
            print(f"成功达到目标！最大方块: {game.max_tile}")
            # 记录成功经验
            ai_experience.record_game(game.max_tile, game.moves, game.score, True)
            success_count += 1
            game_paused = True
            auto_play = False
        else:
            move = ai_move_expectimax(game)
            if move:
                game.move(move)
                if ENABLE_DELAY:
                    last_move_time = time.time()
            else:
                print("无有效移动，重置游戏")
                ai_experience.record_game(game.max_tile, game.moves, game.score, False)
                deadlock_count += 1
                game = Game2048()

    draw_board(game, deadlock_count, success_count, game_paused, ENABLE_DELAY)
    pygame.display.flip()

# 游戏结束时保存经验
ai_experience.save()
print(f"\n游戏统计:")
print(f"总死局次数: {deadlock_count}")
print(f"成功次数: {success_count}")
if deadlock_count + success_count > 0:
    print(f"成功率: {success_count / (deadlock_count + success_count) * 100:.1f}%")
print(f"AI经验总结: {ai_experience.get_statistics()}")
pygame.quit()
sys.exit()
