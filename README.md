# TRON2_wrench_estimation
Proprioceptive payload wrench estimation for TRON2 during active arm motion and locomotion, with PAINT baselines, residual models, and reproducible evaluation.

[中文开发计划：E0–E6 实验、资产迁移与交付顺序](DEVELOPMENT_PLAN.md)


## 实验记录与后续工作

后续外力估计实验统一在本仓库开展。TRON2 的 E0–E6 沿用[开发计划](DEVELOPMENT_PLAN.md)中的 Isaac Lab 协议。OLI 的双机搬运实验保存在 [experiments/oli_wrench](experiments/oli_wrench/README.md)，复跑时由 [run_all.py](experiments/oli_wrench/run_all.py) 在该目录下创建独立的运行目录。新实验按平台分别记录模型、传感器、评估窗口与指标。

|实验|估计量与坐标系|当前证据|
|---|---|---|
|TRON2 · Isaac Lab|负载质心处、底座坐标轴下的 `[Fx, Fy, Mz]`|[E0 固定臂和单关节换向参考回放](DEVELOPMENT_PLAN.md)|
|OLI · MuJoCo|四个托板中心各自的世界系六维力与力矩|[实验报告](experiments/oli_wrench/refine-logs/EXPERIMENT_RESULTS.md) · [结果图](experiments/oli_wrench/results/summary.png) · [审计](experiments/oli_wrench/EXPERIMENT_AUDIT.md)|

### 2027-01-01 · OLI 双机协同搬运

共 20 条物理轨迹，含 3 条开发、9 条主测及两批各 4 条留出。下表为主测站立、低速直行和转向的合并单手分量 RMSE。三次传感器噪声重放共享同一物理轨迹。MuJoCo 接触标签用于开发集选参、残差训练与离线核验，推理不读取真值。

|方法|力 RMSE（N）|力矩 RMSE（N·m）|
|---|---:|---:|
|A 固定基座近似 GMO|1.938|0.2505|
|B 浮动基座 GMO|0.781|0.0896|
|C 浮动动量 KF|0.700|0.0606|
|D 浮动 GMO 加学习残差|0.609|0.0677|
|P 假设质心居中的共享动力学融合|1.299|0.0858|
|Padapt 起步前静持 1 s 标定质心后融合|0.440|0.0467|

**主测的关键发现**　在 ±16 cm 偏载下，P 相对 C 将四手合力误差从 1.572 N 降至 0.373 N，却将双机竖向承载差的误差从 1.759 N 放大到 9.369 N。静持标定后，承载差误差降至 0.666 N。详见[主测数据](experiments/oli_wrench/results/summary.csv)。

**冻结规则后的追加验证**　在 ±12 cm 偏载的 4 条全新转弯轨迹上，检测到动力学不一致就回退 C，单手力 RMSE 为 0.484 N。C 和 Padapt 分别为 0.720 和 0.555 N。收益集中于额外接触窗口，干净窗口误差从 0.453 略升至 0.461 N。详见[转弯分组数据](experiments/oli_wrench/results/challenge.csv)。

融合需要箱体位姿、IMU 和质量先验。ARIS 审计为 WARN，主要限制包括轨迹数量、传感假设及离线计时。OLI 结果仅作 TRON2 E6 物理分支的方法参考。两平台的载荷作用点、坐标系、观测通道和标签维度不同，TRON2 各阶段的验收以本平台实验为准。
