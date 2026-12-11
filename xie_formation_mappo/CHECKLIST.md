# 部署检查

- [x] 核验论文、作者代码和 affine_rl 工程约定。
- [x] 地面场景、奖励、注意力 MAPPO 和独立命令入口。
- [x] 权重搜索、三段课程、checkpoint 和固定种子评估。
- [x] 记录验证及差异。

## 验证记录

- 基线 5 项测试通过。固定 seed 的静态场景与 affine_rl 的初始状态、目标和障碍一致。验证了移动障碍的确定性、物理接触、掩码效果、GAE 的截断处理及拉普拉斯度量。
- 在 `car-like-random`、`car-like`、`forest` 上测试各 20 个混合场景种子，共 60 次成功初始化。每个场景实际生成两个带碰撞的移动体。
- `open → static → mixed` 各跑 12 个物理环境步、2 次 MAPPO 更新，三段保存各自的 checkpoint。用混合段权重在 seed 1000 和 1001 重新加载并各跑 12 步的确定性评估，两局均按诊断步数上限结束。
- 默认静态地图另跑两个独立环境、总计 32 步，完成一次含四个 epoch 的 MAPPO 更新并保存 checkpoint。
- 验证两组随机权重，各训练 12 步并评估一个短回合。两组无达标样本，搜索输出标明 `diagnostic`，生成独立的 `smoke_selected_experiment.yaml`。

| 产物 | 相对于本目录的位置 |
|---|---|
| 三段短跑记录 | `outputs/verification/curriculum_zkpomt_0/curriculum_summary.json` |
| 混合段 checkpoint 与评估 | `outputs/verification/curriculum_zkpomt_0/mixed_mappo_zvx9j8t6/` |
| 两环境静态训练 | `outputs/verification/static_mappo_f1jwrr6a/` |
| 权重搜索诊断记录 | `outputs/verification/weight_search_dfmfrgq5/weight_search.json` |

验证环境为已有的 `general` Python 环境，使用 PyBullet、PyTorch 和工程现有依赖。短程检查验证训练、切换和评估的可运行性。学习收敛、正式成功率和与原论文的定量对照有待完整实验。

2026-12-10 复查修订后，6 项测试通过。三图、两种密度（2 和 5 个移动障碍）、各 100 个评估 seed 的 600 组几何布置均通过扫掠距离检查，最小中心线段距约 0.876 m。另用真实 PyBullet 复跑三段短程训练，并在森林场景、5 个移动障碍、seed 1029 和 1030 重载评估。新记录位于 `outputs/reproduction_audit/curriculum_fitebcl2/`。
