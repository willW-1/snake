# Snake DQN

用 PyTorch 手写 DQN，训练一个自己会玩贪吃蛇的 AI。

## 环境

需要 Python 3.14+：

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## 运行

    python -m snake_rl.train     # 训练
    python -m snake_rl.play      # 观战

## 进度
已完成
B1	RL 框架（MDP 五元组、策略、回报、V/Q、自举、on/off-policy）
B2	贝尔曼方程（期望 vs 最优、δ 的来源、收缩映射、DQN loss 的来历）
B3	Q-learning / TD 误差 / ε-greedy（含四个实现陷阱）
B4	为什么需要函数逼近（表格的容量与不共享、泛化的两面性）
C1	env.py：8 个事件、frozen StepResult、bonus 道具
C2	render.py：分数栏 + bonus 数字 + 倒计时配色
C3	state.py：15 维特征 + FEATURES 表
C4	reward.py：纯函数 + TYPE_CHECKING
测试	25 个用例，3 个测试文件
C0 几何下沉：新建 geometry.py（Board(grid_size, wrap)、next_pos / signed_delta / dist、death_reason）；env.py 与 state.py 改为统一调用；StepResult 增加 board 字段；state.build(obs) 不再传 grid_size；新增 tests/test_geometry.py（含 wrap=True 绕圈、环上最短路径、size=1 等）
B5–B7：PyTorch 张量与形状、requires_grad / 自动求导 / no_grad；损失（MSE）、Adam、zero_grad → backward → step；经验回放的“打破相关性”与目标网络的“固定目标”
C5 replay.py：deque(maxlen=capacity) 环形存储，sample 返回 (states, actions, rewards, next_states, dones) 五个 numpy 数组并统一 dtype
C6 network.py：QNetwork（15 → 64 → 4），forward 纯张量、predict（no_grad + argmax + .item()）、save/load（state_dict）、clone
C7 agent.py：ε-greedy，eps 按调用 act(training=True) 的步数线性衰减、评估模式不衰减；eps 只读
C8 train.py：td_target（done 掩码）、train_step（取动作 Q、no_grad 算目标、MSE、更新）、train() 完整循环（回放、逐 step 训练、每 target_sync_steps 用 load_state_dict 同步目标网络、种子可复现、保存权重）
C9 plot.py：matplotlib（Agg，先设 MPLCONFIGDIR），得分/损失/ε 三子图存到 runs/
测试：51 个全绿（C0 后 32 → network 后 36 → replay 后 40 → agent 后 48 → train 后 51）

- [x] A 准备工作：环境、Git、项目骨架
- [x] M1 环境可用：随机策略能跑完一局
- [x] M2 环境与状态定型
- [x] M3 组件齐备（回放 / 网络 / 动作选择）
- [x] M4 闭环跑通（能训练、能出曲线）
- [ ] M5 学会玩（平均分超过随机基线）
- [ ] M6 交付（观战程序 + 测试 + README 完稿）
