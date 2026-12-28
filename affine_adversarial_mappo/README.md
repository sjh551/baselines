# 仿射编队的受限对抗训练

本目录与 `affine_mappo` 并列，两者共同依赖 `Code/affine_rl`。使用与原 MAPPO 相同的 Python 环境。训练和评估入口位于 `scripts/`，模型、TensorBoard 和 JSON 默认写入本目录的 `outputs/`。没有额外的软件包依赖。

## 任务与依据

第一阶段直接调用原 MAPPO 空场训练。第二阶段沿用原静态地图、机器人动力学、固定任务坐标系、三领导者共享 Actor、集中式 Critic、原始 LiDAR、团队奖励与停车判据。可选的四台跟随车仍执行分布式仿射控制。新增一个独立的 PPO 智能体，控制红色圆柱在一条短线段上横向移动。领导者只能通过原传感器观察场景变化，Actor 和 Critic 不读取对手私有特征。开启原有 CBF-QP 时，控制器也可读取圆柱的当前几何位置。

- [Pinto 等，Robust Adversarial Reinforcement Learning，ICML 2017](https://proceedings.mlr.press/v70/pinto17a.html) 的算法 1 提供交替优化思路。这里使用 MAPPO 与 PPO，以实体障碍物取代外部扰动力。
- [Ye 等，Collision-free Navigation of Human-centered Robots via Markov Games，ICRA 2020](https://qinjielin-nu.github.io/data-qinjie/2020-ICRA.pdf) 提供将动态障碍物建模为竞争智能体的依据。本文目录使用自定义运动限制、奖励和更新调度，没有复刻其路径跟随训练算法。

训练双方都采样动作。默认连续三批只更新编队，再采一批只更新障碍物。每批数据只用于当轮更新，轮换时不强制中断回合。总步数包含双方的采样，每四批中约三批用于更新编队。要比较样本效率，需区分仿真总步数与编队更新所用步数。默认每次 reset 有 20% 概率保留原地图。这些回合和未进入感知范围的步都不产生对手更新样本。若对手整批没有有效样本，记录 `opponent/updated=0`，轮换继续。

## 障碍物能够做什么

配置在 [adversary.yaml](configs/experiments/adversary.yaml)，实现见 [limits.py](src/affine_adversarial_mappo/limits.py) 和 [arena.py](src/affine_adversarial_mappo/arena.py)。数值为实验初值，尚未做难度标定。

| 限制 | 默认设置 |
|---|---|
| 数量与尺寸 | 1 个，半径 0.35 m，高 1 m |
| 活动范围 | 固定任务坐标系横轴方向垂直的线段，锚点两侧各 1.25 m，不可纵向追逐 |
| 最大速度与加速度 | 0.35 m/s 和 0.50 m/s²，分别在每个物理子步限幅 |
| 回合累计路程 | 3 m，来回移动均计入，耗尽后留在原地 |
| 可见信息 | 自身横向偏移、速度、剩余预算、6 m 内最近一辆车的相对位置和该车速度、有效标志，共 8 维。按距离判断，不模拟遮挡 |
| 动作 | 一个经 tanh 压缩的目标横向速度比例。看不到车辆时目标速度归零，按加速度约束制动 |
| 初始位置 | 优先在起点前方 5 至 6.5 m 采样。无合适位置时扩大搜索。整段轨迹与原障碍物和墙至少留 0.5 m，与初始车中心及目标点分别留 2 m 和 5 m，已扣圆柱半径 |

每个物理子步按剩余活动空间和路程预算预留制动距离。PyBullet 以运动学方式更新圆柱，原 LiDAR、物理接触、距离奖励、跟随者预测净距和原 CBF 几何查询使用同一位置。接触即终止，不模拟接触后的推挤行为。原 CBF 没有动态障碍物相对速度项，不能据此宣称动态安全。几何留空也无法保证整支编队一定有可行路径。

障碍物使用独立 Actor 和 Critic。令 `d0` 和 `d1` 为同一组步末机器人位置到圆柱旧、新中心的最小距离，`u` 为归一化指令。有效步奖励为 `5*(d0-d1) - 0.002*u² + 3*I(与新增圆柱接触)`。这鼓励对手通过自身移动缩小距离，同时减弱无效大指令。撞墙、队内碰撞、静态障碍物碰撞没有额外奖励。该代理目标没有直接优化编队的负回报，属于非零和训练，存在对手只追求局部接近的可能。

## 运行

以下命令在 `Code/baselines/affine_adversarial_mappo` 中运行。把尖括号路径替换为上一步打印的 checkpoint。正式训练前先用已能完成空场导航的编队权重，已有合适的第二阶段静态场景权重时也可直接使用。

```powershell
python -m unittest discover -s tests -v
python scripts/train.py --smoke
python scripts/train.py --smoke --followers --num-envs 2 --cbf-qp

# 第一阶段保持原空场三车训练
python scripts/train.py --stage 1 --timesteps 1000000 --num-envs 16 --device auto

# 第二阶段默认三车，car-like-random 静态地图加受限对手
python scripts/train.py --stage 2 --init-from "<空场或静态场景模型.pt>" --num-envs 16 --timesteps 5000000 --device auto

# 七车可选，原任务 YAML 和对手 YAML 分开设置
python scripts/train.py --stage 2 --followers --config ../affine_mappo/configs/experiments/stage2_followers_parking.yaml --adversary-config configs/experiments/adversary.yaml --init-from "<已有编队模型.pt>" --device auto --timesteps 2000000

# 在原设置上继续，timesteps 表示额外采样量
python scripts/train.py --resume-from "<联合模型.pt>" --timesteps 1000000
```

`--init-from` 仅导入原 MAPPO 编队权重，重新初始化障碍物和优化器。第二阶段 `--resume-from` 恢复双方模型、优化器、编队奖励归一化统计、步数和轮换位置，重新开始仿真回合。保留运行目录中的 `experiment.yaml`、`adversary.yaml`。联合文件顶层保持原 MAPPO v2 格式，可由原评估入口单独加载编队。集中式 PPO 和 `affine_null_mappo` 权重不兼容。短测将每局上限改为 8 步，第二阶段关闭原地图单独采样，不能直接把短测续训当作正式训练。

## 评估

```powershell
# 同种子四组，默认四局一组。批量测试时显式指定局数和输出位置
python scripts/evaluate.py "<联合模型.pt>" --mode all --episodes 100 --first-seed 1000 --sustained-parking --output outputs/paired.json

# 用同一个冻结对手评估未参加对抗训练的 MAPPO
python scripts/evaluate.py "<原MAPPO模型.pt>" --stage 2 --map car-like-random --opponent-from "<联合模型.pt>" --mode all --episodes 100 --first-seed 1000 --output outputs/reference.json

# 可视化一个回合
python scripts/evaluate.py "<联合模型.pt>" --mode learned --episodes 1 --first-seed 1001 --render
```

`clean` 只用原静态地图，`static` 增加固定圆柱，`random` 每 10 个有效决策步随机改变目标速度，`learned` 使用冻结 PPO 均值。后三组共用相同种子和锚点，均受相同物理限制。评估时须保持地图、机器人集合、控制方式、停车配置、最大步数与种子一致，可通过同一个 `--config` 明确指定。短测模型可用 `--max-steps 1500` 覆盖回合时限。原第一阶段模型的空场评估使用原 `../affine_mappo/scripts/evaluate.py`。

对比同一冻结对手下两种编队的成功率、碰撞率、进入目标区比例和停车率，同时检查 `clean` 性能是否退化。关注 `encounter_rate`、`mean_travel_m`、`added_obstacle_hit_rate` 和逐局最小中心距。若没有相遇或障碍物几乎静止，低碰撞率不能说明动态避障有效。持续停车开启时，原任务成功率统计首次停车，新障碍物的轨迹和接触记录包含后续 5 秒。训练日志可用 `tensorboard --logdir outputs` 查看。
