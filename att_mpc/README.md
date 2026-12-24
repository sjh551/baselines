# ATT-MPC：安全多智能体协同导航基线

基于 Dawood、Pan、Dengler、Zhou、Schoellig 和 Bennewitz 的 *Safe Multi-Agent Reinforcement Learning for Behavior-Based Cooperative Navigation*，RA-L 2025。保留共享 SAC actor、集中注意力双 critic、两邻居相对距离与质心目标、逐车 MPC。默认使用 affine_rl 的前三台 Ranger，两阶段均只有这三台车。 [论文](https://doi.org/10.1109/LRA.2025.3560830) · [作者实现](https://github.com/Murad275/Behavior-based_Navigation/tree/12b120c8881c72a6b9b1107266866bd3a75a8536)

## 运行

从 `Code` 目录用已能运行 affine_rl 的 Python 执行。Windows 实测环境为 `D:\Softwares\anaconda3\envs\general\python.exe`。本基线直接导入旁边的 `affine_rl/src`，使用项目已有的 PyBullet、Gymnasium、NumPy、SciPy、PyTorch、PyYAML 和 TensorBoard。

```powershell
# 12 步 CPU 验证，实际更新网络，默认不保存产物
python baselines/att_mpc/scripts/train.py --smoke

# 第一阶段，空场地三车预训练
python baselines/att_mpc/scripts/train.py --stage 1 --no-followers --seed 0 --timesteps 1000000

# 第二阶段，三车在障碍物场景中继续训练。将 <阶段一运行目录> 替换为第一条命令打印的 run_dir
python baselines/att_mpc/scripts/train.py --stage 2 --no-followers --map car-like-random --seed 0 --init-from "<阶段一运行目录>/att_mpc.pt"

# ATT 对照：训练时关闭 MPC
python baselines/att_mpc/scripts/train.py --map car-like-random --seed 0 --no-mpc

# 按 checkpoint 内的实验配置，用种子 1000–1099 作确定性评估
python baselines/att_mpc/scripts/evaluate.py "baselines/att_mpc/outputs/<运行目录>/att_mpc.pt"
python scripts/evaluate.py --stage 1 "outputs/att_mpc_s1_mzftqagi/att_mpc.pt"
```

`--stage 1` 无内部障碍，默认保留场地边界。`--stage 2` 默认使用 `car-like-random`，也可指定 `car-like` 或 `forest`。默认实验的 `followers: false` 对两个阶段生效，`--followers` 可恢复七车版本。七车版本中七台车均由 ATT-MPC 控制。训练支持 `--timesteps`、`--max-steps`、`--device` 和 `--output-dir`。上述命令分别用 100 万步和默认的 500 万步，可按实验预算调整。评估按 checkpoint 恢复车数，带有 `--map`、`--episodes`、`--first-seed`、`--render` 与 `--no-mpc` 选项。评估时关闭 MPC 考察已训练策略对安全层的依赖，训练时关闭 MPC 得到 ATT 对照。

训练默认在本方法的 `outputs/` 创建独立运行目录，保存生效 YAML、运行设置、TensorBoard、分段和最终 checkpoint。`--init-from` 加载同车数、同动作与观测设置的 ATT-MPC checkpoint，移植 actor、critic 和两个优化器，使用 critic 初始权重重建目标网络，并重新收集经验、学习温度参数。旧 checkpoint 缺少 `followers` 字段时按七车读取。预热期间由当前策略随机采样，预热步数控制何时开始更新。评估默认在 checkpoint 同目录生成 `evaluation.json`，如需保存多个变体可用 `--output` 指定不同路径。

## 目录与对照条件

| 路径 | 内容 |
|---|---|
| `scripts/`、`configs/experiments/` | CLI、默认实验参数 |
| `src/att_mpc/tasks/cooperative_navigation/` | 环境、局部观测、行为奖励 |
| `src/att_mpc/controllers/mpc.py` | 逐台求解预测控制问题 |
| `src/att_mpc/sim/world.py` | 利用 Ranger 轮子执行器执行机体前向速度与偏航角速度 |
| `src/att_mpc/training/` | 注意力 SAC、经验回放、训练和固定种子评估 |
| `tests/` | MPC 梯度与干预、环境动作和训练数据的回归检查 |

- 作者源代码的 actor 和 critic 针对三车及定长批次。迁移版按当前车数和实际 batch 组织注意力，保留每车查询和共享键值。actor 逐车读取自身局部观测，critic 训练时读取全队数据。候选动作写入回放，过滤后指令写入下一次观测。动作在网络与回放中用归一化的 `[v, ω]`，到达仿真执行器前转换成 m/s、rad/s。
- 保留作者使用的 sigmoid 前向速度和 tanh 转速分布。标准差用 SAC 常见的对数参数化，概率密度分别使用 sigmoid 和 tanh 的变量变换修正。直接截断原标准差头会使本地 seed 0 在初始状态的七个转向通道落到下限，迁移版测试覆盖了两类动作都有探索波动。
- 环境复用 affine_rl 的起终点采样、箱体和圆柱地图、0.1 秒动作周期、物理接触检查及基本到达判据。三车版要求质心距目标小于 2 m、领导车形状误差不超过 1 m、三车速度均不超过 0.05 m/s 并连续保持 5 步。三车版的 `formation_error` 按 affine_rl 的约定记为 0，队形误差读 `shape_error` 和 `mean_neighbor_distance_error`。每车的两个邻居在初始化时由标称构型确定。与 `stage1_parking.yaml` 对比时，需考虑 PPO 专用的近目标练习采样、减速包络和回合时限。
- 原仓库使用 ROS/Gazebo、TurtleBot 和 acados。这里用 Ranger、PyBullet 和 SciPy SLSQP，单重射击按论文式 (1) 的离散预测模型求解，保留首步动作偏差、后续控制代价、局部障碍与邻居距离代价及输入和场地约束。障碍近似为最近 LiDAR 命中点，邻居在预测时域内冻结。距离代价的阈值随 Ranger 尺寸调整，求解失败置零并单独计数。这是软距离代价过滤器，求解成功只代表优化器的退出状态。
- 测得的车体中心已进入墙边预留带时，预测模型允许车退回，限制轨迹继续朝同一墙面深入。此恢复规则处理仿真惯性造成的越界，实际接触仍由 PyBullet 检测。
- 逐车奖励沿用作者 `setReward` 中的距离误差、质心距离和干预惩罚，使用工程的一次到达即终止。批次大小采用正文所报 128；体坐标速度范围、LiDAR 量程、机器人数量、评估协议均按此工程适配。和当前 PPO 对比时，应注明观测范围、速度上限及全向速度与前向速度加转速的接口差异。不要横向直接比较训练回报，各自的奖励定义不同。

首次部署与修订后的验证见 [CHECKLIST.md](CHECKLIST.md)。评估分别记录工程的严格成功率、无碰撞质心到达率，以及相对邻居距离误差。指标定义见 [metric_contract.json](json/metric_contract.json)。两套基线的复查见 [REPRODUCTION_AUDIT.md](../REPRODUCTION_AUDIT.md)。
