# Xie Formation MAPPO

本基线将 Xie、Yu、Zang 等的 *Multi-UAV Formation Control with Static and Dynamic Obstacle Avoidance via Reinforcement Learning* 移植到 affine_rl 的 PyBullet 场景。默认使用标称构型中的前三台 Ranger。实现参考了作者的 `FormationUnified`、注意力编码、MAPPO 和权重搜索，源码版本为 c4f1a6b73cde79ddbad96d7956475d3fb929c3ba。 [IROS 2025 论文](https://doi.org/10.1109/IROS60139.2025.11246743) · [方法全文](https://arxiv.org/html/2410.18495) · [作者代码](https://github.com/YQXie99/UAV-formation/tree/c4f1a6b73cde79ddbad96d7956475d3fb929c3ba)

## 使用

从 `Code` 目录使用运行 affine_rl 的相同 Python。实际验证使用 `D:\Softwares\anaconda3\envs\general\python.exe`。依赖复用现有环境的 PyBullet、Gymnasium、NumPy、PyTorch、PyYAML、TensorBoard。脚本加载相邻的 `affine_rl/src`。

```powershell
# 快速检查：在默认静态地图运行 12 步、2 次 MAPPO 更新
python baselines/xie_formation_mappo/scripts/train.py --smoke

# 三车课程：空场地 → 静态障碍，自动交接权重
python baselines/xie_formation_mappo/scripts/train.py --curriculum --no-followers --map car-like-random --seed 0

# 分开启动两个阶段。第二条命令的路径填第一阶段打印的 run_dir
python baselines/xie_formation_mappo/scripts/train.py --scenario open --no-followers --seed 0 --timesteps 1000000
python baselines/xie_formation_mappo/scripts/train.py --scenario static --no-followers --map car-like-random --seed 0 --init-from "<阶段一运行目录>/formation_mappo.pt"

# 从训练目录加载 checkpoint，默认评估种子 1000–1099
python baselines/xie_formation_mappo/scripts/evaluate.py "baselines/xie_formation_mappo/outputs/<运行目录>/formation_mappo.pt"
```

课程默认用 100 万步训练空场地和 500 万步训练静态障碍。用 `--curriculum-steps OPEN STATIC` 可调整预算，提供第三个预算时追加混合障碍阶段。每阶段传递 actor 和 value 网络权重并重新初始化优化器。`--init-from` 可单独接续同车数的 checkpoint。用 `--followers` 可恢复七车设置，七台车均运行 MAPPO 策略。评估按 checkpoint 恢复车数，缺少 `followers` 的旧文件按七车读取。

训练可设置 `--timesteps`、`--max-steps`、`--num-envs`、`--device` 和 `--output-dir`。即使配置多个独立 PyBullet 场景，物理步也在当前 Python 进程依次执行。环境步数须整除环境数。评估可切换 `--scenario open/static/dynamic/mixed`、修改 `--dynamic-count` 或加 `--render`。每个运行目录保存 YAML、运行设置、TensorBoard、checkpoint 和训练记录。

## 重新搜索奖励权重

默认 YAML 使用作者仓库提供的四项权重，顺序为编队、定向运动、避障、动作平滑。改用地面车辆后，这套数值是初始配置。以下命令以同一训练种子及验证布局比较独立训练的候选权重。

```powershell
python baselines/xie_formation_mappo/scripts/search_weights.py --candidates 20 --timesteps 100000 --episodes 20
python baselines/xie_formation_mappo/scripts/train.py --config "baselines/xie_formation_mappo/outputs/<搜索目录>/selected_experiment.yaml" --curriculum
```

搜索阶段使用仅含三个移动障碍的简化场景。评价要求无碰撞进入目标区，且四项目标分数达到 YAML 阈值。每个候选的训练与逐回合结果均独立保存。全部候选的满意率为零时，搜索报告为 `no_satisfying_candidate`，不给出正式的 `selected_experiment.yaml`。`--smoke` 只验证搜索流程，输出文件带 `smoke_` 前缀。默认验证种子从 2000 开始，与正式评估的 1000–1099 分开。

## 接口和迁移差异

- 原版从三架无人机的集合推力及机体角速率决策，迁移版让 Ranger 分别在起终点连线坐标系下输出二维速度。沿用原有车体驱动、速度限幅、0.1 秒决策周期和物理碰撞检测。与同 seed 的 affine_rl 复用场景几何、起点、目标及初始编队。三车版的形状误差以三台领导车的质心为参考，`formation_error` 按 affine_rl 的约定记为 0。与 PPO 的 `stage1_parking.yaml` 对比时，需考虑它的近目标练习采样、减速包络和回合时限。
- 保留机器人自身、队友相对位置和速度、三乘三静态网格距离、移动障碍位置和速度四类输入。静态网格距离来自仿真几何查询，队友与动态障碍特征读取仿真状态，超出范围的动态 token 被掩蔽。自注意力编码实体，自身特征查询其余实体。对照实验应注明静态距离和队友状态的来源。
- 共享高斯 actor 使用 tanh 输出二维动作，并以采样前变量计算 PPO 概率比。value 网络与 actor 分别用相同类型的注意力编码器，对应原发布配置的 `critic_input: obs`。实现使用裁剪 PPO、GAE、优势归一化和 Huber value loss，省去作者工程的 TorchRL 包装、ValueNorm 与 Isaac Sim 环境。
- 空场地、静态障碍和混合障碍可分别运行。混合场景默认加入两个有物理碰撞的地面横穿体，在仿真子步内沿预设路径往返。仅动态场景可用于权重搜索。移动体的运动模型、障碍大小、步长预算和奖励阈值是地面适配，不宜与原论文的抛物线球和无人机结果直接对比。
- 布置移动障碍时，检查整条中心线段的最小距离是否至少为两个半径。在森林密集设置中，这可防止两个移动体的扫掠区域互相穿过。
- 编队项按实际车数计算归一化与非归一化图拉普拉斯度量，定向运动适配为地面速度跟踪和接近目标减速。避障用距离与碰撞，平滑用速度指令幅值和变化。主任务成功率按 affine_rl 的全队到达、编队误差和停稳保持条件评估，论文风格的无碰撞到达率和成功样本上的拉普拉斯误差另行记录。

`scripts/` 放命令入口，`configs/experiments/` 放运行配置，`src/xie_formation_mappo/` 内的 `tasks/`、`sim/`、`training/` 分别实现环境、物理和学习。验证见 [CHECKLIST.md](CHECKLIST.md)，指标定义见 [metric_contract.json](json/metric_contract.json)。两套基线的复查见 [REPRODUCTION_AUDIT.md](../REPRODUCTION_AUDIT.md)。
