# 验收清单

- [x] 查阅论文方法、训练接口和作者源码。
- [x] 确认 affine_rl 布局、Ranger 接口和 Python 依赖。
- [x] 完成七车环境、注意力 SAC、预测控制及训练评估入口。
- [x] 验证真实物理仿真、更新、保存和加载评估。
- [x] 记录迁移差异及验证范围。

## 本地验证

- 基线 5 项测试通过。有限差分复核了 MPC 目标和场地约束的导数；障碍在正前方时，优化确实降低前向速度。
- `car-like-random`、seed 0、MPC 开启，12 个 PyBullet 环境步，8 次有限 SAC 更新、0 次 MPC 求解失败、6 次逐车动作修正（计数阈值见指标定义），最终 checkpoint 已保存。
- 使用 checkpoint 在固定种子 1000、1001 下重新加载，各验证 12 步。两轮都达到诊断步数上限并写出 JSON。这两轮只检查评估入口，样本量和执行时长均不用于报告任务成功率。
- affine_rl 自带 24 项测试及 128 步 PPO 冒烟通过。
- 使用现有 general 环境中的 Python。uv 创建缓存目录失败，回退到直接调用原环境解释器。无新增依赖安装。

验证产物：`outputs/final_verification/att_mpc_s2_phx881ys/`，包括 `att_mpc.pt`、`training_summary.json` 和 `evaluation_smoke.json`。验收状态为接口和短程训练已验证。完整训练、收敛水平及与论文或 PPO 的定量比较待正式实验。

2026-12-10 复查修订后重跑 6 项基线测试、空场地到障碍阶段的权重初始化及各 12 步、8 次更新的训练验证，并加载后一阶段的 checkpoint 做两组固定种子评估。新验证结果位于 `outputs/reproduction_audit/att_mpc_s1_tvmng9dd/` 和 `outputs/reproduction_audit/att_mpc_s2_2org5kgb/`。旧运行保留为首次部署记录。

## 三领导车验证

- [x] 7 项测试通过。同种子下，两阶段分别生成 0 和 23 个障碍物及三台 Ranger，初始位置、目标和形状误差与 `affine_rl` 三车模式一致。
- [x] 空场地和障碍场地各跑 12 个 PyBullet 环境步、8 次 SAC 更新。第二阶段从第一阶段 checkpoint 初始化，两段均保存 checkpoint。跨车数初始化会在训练开始前报错。
- [x] 加载第二阶段 checkpoint 以种子 1000、1001 各评估 12 步。用省略 `followers` 的旧格式测试 checkpoint 验证七车评估入口。

运行记录在 `outputs/three_leader_verification/`。以上为环境和权重衔接验证。训练收敛和两种方法的任务成功率需通过正式训练和完整回合评估获得。
