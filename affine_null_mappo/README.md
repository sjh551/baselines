# 仿射零空间 MAPPO

在 `Code/baselines/affine_null_mappo` 目录下运行以下 PowerShell 命令。工程复用 `../../affine_rl` 的 PyBullet 场景、奖励和分布式控制器。

## 训练顺序

默认先训练 4 名领导者，原始编号为 **1、2、5、6**，对应命令行的零基索引 `0,1,4,5` `0,2,3,6`。这是七车图的一组最小点覆盖。两个阶段都只生成 4 台领导车。每车输出二维速度，合计 8 个动作分量。默认关闭 CBF-QP。

| 步骤 | 场地 | 领导车 | 跟随车 | 操作 |
|---|---|---|---|---|
| 第一阶段 | 空场，无内部障碍物，保留边界墙 | 4 | 0 | 从头训练 |
| 第二阶段 | 随机静态障碍物 | 4 | 0 | 加载第一阶段模型，训练避障 |
| 全队验证与微调 | 同一类障碍物地图 | 4 | 3 | 打开分布式跟随，先评估，再按需微调领导者 |

每次训练会新建运行目录。以下命令中的模型路径取自训练结束时的 `checkpoint=` 输出，只复制等号右侧的路径。使用当前二维动作 v3 模型。

```powershell
$py = "D:/Softwares/anaconda3/envs/general/python.exe"
```

### 第一阶段 · 无障碍，训练四名领导者

```powershell
& $py scripts/train.py --stage 1 --leaders "0,1,4,5" --no-followers --num-envs 8 --timesteps 1000000
```

如需同时去掉边界墙，在第一条训练命令后加 `--no-walls`。如需在第一阶段就观察七车跟随，将 `--no-followers` 换成 `--followers --follower-control distributed --neighbor-velocity command`。

### 第二阶段 · 随机障碍物，仍只训练四名领导者

```powershell
$stage1 = Read-Host "粘贴第一阶段的 formation_mappo.pt 路径"
& $py scripts/train.py --config configs/experiments/formation_mappo.yaml --stage 2 --map car-like-random --leaders "0,1,4,5" --no-followers --init-from "$stage1" --num-envs 8 --timesteps 5000000
```

先检查领导者策略的表现，再加入跟随车。

```powershell
$stage2 = Read-Host "粘贴第二阶段的 formation_mappo.pt 路径"
& $py scripts/evaluate.py "$stage2" --no-followers --episodes 100 --first-seed 1000 --output "$(Split-Path $stage2)/eval_leaders.json"
```

### 加入三台跟随车 · 先评估，按需微调

跟随者为 3、4、7 号车。启用 `--followers` 后，各车使用邻接领导者当前拍的速度指令和相对位置独立计算控制量。默认 `distributed` 与 `command` 已写入配置。跟随者不运行学习策略。七车环境会新增跟随者观测和碰撞风险，需单独检查全队表现。新训练的四车模型将跟随者消息分支的输出层初始化为零，避免首次接入时出现随机动作偏移。只有在七车环境中微调后，策略才能学会利用这部分消息。四车模式下跟踪误差固定为零，不能用于衡量跟随效果。

```powershell
& $py scripts/evaluate.py "$stage2" --followers --follower-control distributed --neighbor-velocity command --episodes 100 --first-seed 1000 --output "$(Split-Path $stage2)/eval_full_team.json"
& $py scripts/play.py "$stage2" --followers --follower-control distributed --neighbor-velocity command
```

如需让领导者适应七车环境，可在第二阶段地图上继续微调。下面的 100 万步为示例预算。

```powershell
& $py scripts/train.py --config configs/experiments/formation_mappo.yaml --stage 2 --map car-like-random --leaders "0,1,4,5" --followers --follower-control distributed --neighbor-velocity command --init-from "$stage2" --num-envs 8 --timesteps 1000000
```

### 参数与短测

- `--init-from` 用于切换阶段或增减跟随者，加载 Actor 和 Critic 权重，重新建立优化器。上面的命令显式指定配置和训练步数，以免沿用旧模型的环境与步数。
- `--resume-from` 用于同阶段中断续训，恢复优化器、计步与奖励统计。未指定 `--config` 时，加载模型会优先使用模型目录中的 `experiment.yaml`，已有七车模型也会沿用原设置。命令行的 `--followers` 和 `--no-followers` 优先级最高。
- 默认训练配置为 `configs/experiments/formation_mappo.yaml`。专用的 `stage2_followers_parking.yaml` 仍用于七车停车微调。用每次运行目录内的 `experiment.yaml` 核对实际配置。

```powershell
& $py -m unittest discover -s tests -v
& $py scripts/train.py --smoke --stage 1 --num-envs 2
# 仅用于同阶段续训，下面的步数为新增训练量
# & $py scripts/train.py --resume-from "$stage2" --timesteps 1000000
```

## 信息与控制

- 默认四车，加入跟随者后共七车。命令行从 0 数，使用 --leaders "0,1,4,5" 或 --leaders 0,2,3,6。可指定更大的覆盖集。--randomize-leaders 每回合从两个最小覆盖中抽取。小图离线枚举，未做大规模求解优化。内部排列先放领导者，评估 JSON 的 robot_order 给出原始零基编号。
- 每名领导者共享 Actor 权重，读取本车状态、雷达、其他领导者相对状态和汇总后的跟随者消息。对领导者消息以及同伴特征分别池化。每步每人输出二维 tanh 速度提案。MAPPO 用各自投影前的采样动作计算概率比，共享团队优势。旧六维 v2 模型与当前 v3 模型不兼容，请重新训练。
- 动作按 robot_order 中的领导者顺序排成 [vx1, vy1, vx2, vy2, ...]。每个分量在 [-1,1]，乘以领导者速度上限和停车减速系数得到期望速度 v。默认四名领导者的动作长度为 8。仿真假设所有领导者收到同一拍的全部二维提案，不模拟网络丢包或延迟。原有观测信息交换保持不变。
- 选定领导者后计算 K = pinv(N_l)。每一拍先求 alpha = K @ v，再由 N_i @ alpha 计算各领导者速度。六维参数只在控制层使用。限速和可选 CBF 之前，该映射是满足仿射约束的最小二乘速度解。下一步观测保留上一拍实际下发的归一化领导者速度。
- 任务坐标系按起点至目标方向固定。标称坐标除以全队最大标称半径得到 x,y。共享系数 a 按 xx,yx,xy,yy,tx,ty 排列，速度为 (x a0 + y a2 + a4, x a1 + y a3 + a5)。速度超限前整体缩放系数，考虑所有机器人的理想前馈速度。乘同一旋转矩阵转到世界系。
- 默认 command 在本副本表示当前拍邻居领导者的速度指令。跟随者执行局部应力律，使用邻接领导者速度和相对位置，含增益 1 的位置纠偏及独立物理限速。--neighbor-velocity measured 可做实测速度对照。--no-followers 只训练领导车。
- 默认关闭 CBF。--cbf-qp 在六个公共系数及一个公共松弛量上优化。基于每个 RL 周期开始时的全队位置、静态障碍物和墙，约束全队两两间距、障碍物距离和内接多边形速度上限。预测包含跟随者纠偏。需汇总全队信息，要求跟随者使用 command。求解失败将公共系数置零，跟随者仍执行纠偏。仅环境端过滤，无 QP 反传。松弛、采样和执行器动态会影响实际安全性。
- 评估记录每回合领导者指令与实际位置相对最佳仿射拟合的最大单车残差、跟随者峰值指令、饱和次数和 QP 失败步数。残差在 RL 采样时刻统计，跟随者指令按控制子步统计。兼容速度保证理想积分器从相容初值保持仿射关系，不能保证形状非退化或实际车辆无偏差。
- --smoke 将每回合限制到 8 步，仅用于检查更新、存储、加载。正式训练从普通配置起步。
