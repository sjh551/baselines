# Affine MAPPO

在同一套 `affine_rl` PyBullet 任务中，三台领导车共享 Actor 参数，各自输出两个速度控制量。训练使用独立的集中式 Critic 和每步一个团队奖励。默认只训练三台领导车。加入 `--followers` 后，四台跟随车执行原有分布式仿射控制，邻居速度用实测值。集中式 PPO 仍通过 `affine_rl` 原入口运行。

## 运行

在 `Code` 目录使用已能运行 `affine_rl` 的 Python。Windows 短测使用 `D:/Softwares/anaconda3/envs/general/python.exe`。训练脚本按以下默认设置从空场地训练，再加载权重进入静态障碍场地。

```powershell
# 短测。两个 PyBullet 子进程共 32 个环境步，实际更新并保存模型
python baselines/affine_mappo/scripts/train.py --smoke --num-envs 2 --output-dir outputs/verification

# 第一阶段。空场地，三台领导车
python baselines/affine_mappo/scripts/train.py --stage 1 --timesteps 1000000 --num-envs 16 --device auto

# 第二阶段。新场景从第一阶段的 Actor 和 Critic 权重初始化
python baselines/affine_mappo/scripts/train.py --stage 2 --map car-like-random --timesteps 5000000 --num-envs 16 --init-from "<stage1>/formation_mappo.pt"
python scripts/train.py --stage 2 --map car-like-random --timesteps 5000000 --num-envs 16 --init-from "<stage1>/formation_mappo.pt"

# 同阶段续训。timesteps 是新增的环境步数
python baselines/affine_mappo/scripts/train.py --resume-from "<stage2>/formation_mappo.pt" --timesteps 1000000

# 用默认种子 1000 到 1099 评估。可用 --episodes 和 --first-seed 指定子集
python baselines/affine_mappo/scripts/evaluate.py "<stage2>/formation_mappo.pt"

# 持续停车评估
python baselines/affine_mappo/scripts/evaluate.py "<stage2>/formation_mappo.pt" --sustained-parking

# 用 v1 权重初始化固定坐标系的 v2 三车训练
python baselines/affine_mappo/scripts/train.py --stage 1 --no-followers --init-from "<v1>/formation_mappo.pt" --timesteps 1000000

# 打开原工程的 PyBullet GUI，或加 --headless 保存平面轨迹图
python baselines/affine_mappo/scripts/play.py "<stage2>/formation_mappo.pt"

# 随机领导者训练（三车模式，每回合从 7 车标称构型中随机抽取 3 台非共线领导者）
python scripts/train.py --stage 2 --map car-like-random --randomize-leaders --timesteps 5000000 --num-envs 16 --device cuda --init-from "<stage2>/formation_mappo.pt" --reset-action-std 0.3

# 指定或随机领导者评估与回放（支持 --cbf-qp）
python scripts/evaluate.py "<stage2>/formation_mappo.pt" --leaders 0,5,6 --cbf-qp --device cuda
python scripts/evaluate.py "<stage2>/formation_mappo.pt" --randomize-leaders --cbf-qp --device cuda
python scripts/play.py "<stage2>/formation_mappo.pt" --leaders 0,5,6 --cbf-qp --seed 1000
```

每次训练写入独立的运行目录，包含 `experiment.yaml`、`run_settings.json`、TensorBoard、周期 checkpoint 和最终模型。移动 checkpoint 时请保留运行目录的 `experiment.yaml`，或用 `--config` 指定对应配置。v2 用 `--resume-from` 恢复网络、优化器、奖励归一化统计和累计步数，PyBullet 从新回合开始。用 `--init-from` 可加载 v1 或 v2 的网络权重，从新的优化器、步数和奖励统计开始。v1 新增的四项输入权重初始化为零，原全局标准差用于初始化新探索头的偏置。v1 的动作以动态坐标系解释，直接续训、评估和回放请使用 v2 checkpoint。旧运行目录可能保存了七车设置，按需要明确传 `--no-followers` 或 `--followers`。

地图、回合时限、停车配置和 CBF 开关继续由原环境配置解释。需要原有近目标练习时，可用 `--config affine_rl/configs/experiments/stage1_parking.yaml`。MAPPO 更新使用共享优势裁剪目标，独立于原 PPO 专用的 CBF 辅助损失。

## 信息流和坐标

- 每回合用初始实际队伍质心作为原点，以质心指向最终目标作为 x 轴。直到下一次 reset，实际位置、速度、偏航、扫描方向和 Actor 动作都使用这一固定坐标系。底层执行时将速度转到世界坐标系。归一化标称坐标仍在标称构型坐标系表达。
- 保留领导车到全队目标的二维偏差。个体终点等于全队目标加上按当前活动车辆重新居中的标称偏移，再将个体终点减去该车当前位置，得到两维误差。另追加上一步自身的两维归一化策略动作，首次观测为零。
- 每台车沿用原仿真射线碰撞层、7 m 量程和 0.32 m 发射高度。360° 的 180 个原始量程比例直接输入 CNN，卷积在角度首尾使用环形填充。扫描由仿真统一批量采样，按车分包。
- 固定拓扑在环境构建时运行 BFS，跟随者选择最少跳数对应的领导者。同跳数取领导者索引最小的路径，索引仅用于路由与对齐消息顺序。跟随者包包含标称坐标、实际位置、速度和原始扫描。仿真采用同步通信，每个决策步按离线归属交付，保存完整转发路径。无线延迟和丢包未建模。
- 每台领导车首先用共享 CNN 编码自己的扫描和所属跟随者扫描。Cross-Attention 用自身运动、目标、标称坐标及扫描编码作为 Query，所属跟随者包作为 Key/Value。每台领导车广播一个 64 维向量。空分组返回零向量，padding 通过掩码排除。每台领导车用自己的编码、另外两台领导车的相对位置及速度、三条聚合消息决定自己的动作。执行 API 可按车分别调用。Actor 输入没有智能体 ID 特征。
- Critic 用独立的 CNN 编码全队 LiDAR，用真实位姿、实测速度、标称坐标和跟随误差构成机器人 token，再用目标、编队误差和形状误差做 Attention Pooling，输出一个全局价值标量。执行时只加载 Actor。
- 每个环境步用一个团队奖励和一个全局值估计计算 GAE，并给三个领导者广播同一个优势。每个领导者在自己的二维动作上计算联合对数概率，三台车各自做 PPO 比率裁剪。真正终止的 bootstrap 为零，时限截断从截断时的观测 bootstrap，并在回合边界切断 GAE。

## 探索与持续停车

Actor 从自身状态和收到的消息输出二维均值与二维 `log_std`。默认初始标准差约为 0.4，限制在 0.03 到 1.0。可以用 `--reset-action-std` 重设初始标准差。熵奖励使用当前高斯分布的可重参数化采样，并通过带 tanh Jacobian 的对数概率估计压缩后动作熵。PPO 的概率比继续用 rollout 时保存的动作计算。

控制台和 TensorBoard 按编队质心距终点的 [0, 2)、[2, 4)、[4, 8)、[8, ∞) m 区间记录样本数及两个动作分量的标准差。`latent_std_*` 为高斯输出的标准差，`action_std_*` 为 tanh 后归一化动作的标准差，后者用高斯求积估计。空区间只记录样本数。

`--sustained-parking` 在首次达到原任务成功条件后继续由策略控制 5 秒，对应 50 个控制步。整个窗口要求无碰撞，并持续满足原目标距离、全队最大速度、形状及跟踪误差门槛。碰撞会提前结束记录。报告包含窗口内各指标峰值、终点距离和形状误差，以及按全体回合和首次成功回合分别统计的持续停车成功率。报告默认写入 `mappo_parking_evaluation.json`。训练的终止判据沿用原工程。

## 验证

- 三车空场地和两个 PyBullet 子进程的七车障碍场地各完成 32 步训练。标准差头及 Actor/Critic CNN 梯度非零，七车 Cross-Attention 的 Query/Key/Value 梯度非零。另在近目标练习中采样并写出了目标 2 m 内的动作标准差。
- 8 项 MAPPO 测试覆盖坐标转换、穿过目标时的连续性、个体目标、历史动作、标准差和有梯度的压缩后动作熵。受控 PyBullet 测试在首次停稳后验证了完整 50 步，驶离的车辆判为持续停车失败。原 `affine_rl` 24 项测试通过。
- 实际验证 v1 热启动、v2 从 32 步续训到 64 步、七车 checkpoint 的评估加载和三车无窗口回放。短测不用于推断策略收敛或任务成功率。

```powershell
python -m unittest discover -s baselines/affine_mappo/tests -v
```
