# OLI 双机四手实验文件索引

本目录保留 2027-01-01 的基线结果。后续 OLI 实验从这里运行，默认写入独立的 `reruns/时间戳/`。原始实验的目录名、审阅请求和日期保留在审计记录中。

|内容|入口|
|---|---|
|实验方案与进度|[计划](refine-logs/EXPERIMENT_PLAN.md) · [进度](refine-logs/EXPERIMENT_TRACKER.md) · [完整报告](refine-logs/EXPERIMENT_RESULTS.md)|
|环境与复现|[运行说明](README.md) · [全流程脚本](run_all.py) · [结果核验](check_results.py)|
|数据生成|[工况定义](common.py) · [物理采集](collect.py) · [传感信号](signals.py) · [逐条工况](data/test/checks/)|
|估计器|[算法](estimators.py) · [训练](train.py) · [预测](predict.py) · [参数](model/hyperparameters.json) · [训练搜索](model/train_sweep.json) · [D 权重](model/ridge.npz)|
|主测|[结果图](results/summary.png) · [汇总](results/summary.csv) · [每次回放](results/per_run.csv) · [手与轴](results/axes.csv) · [质心标定](results/calibration.csv)|
|留出与回退|[第一次留出](results/holdout.csv) · [诊断](results/diagnostics.csv) · [门控分析](results/gate.csv) · [冻结后新转弯](results/challenge.csv) · [明细](results/challenge_runs.csv)|
|物理与计时|[主测和首次留出](results/physics_checks.json) · [新转弯](results/challenge_checks.json) · [主测耗时](results/timing.json) · [回退耗时](results/timing_gate.json)|
|复核证据|[审阅结论](EXPERIMENT_AUDIT.md) · [输入文件哈希](EXPERIMENT_AUDIT.json) · [124 个文件的复跑对照](results/reproduction.json) · [原始执行日志](results/reproduction.log)|

## 本机数据

`data/{train,test}/gt/` 保存独立的 MuJoCo 真值，`data/{train,test}/kinematics/` 保存传感器源数据，`cache/` 保存动力学特征，`pred/` 保存每次回放的预测。上述目录和新复跑目录均被 Git 忽略。工况元数据、评分表、图、脚本以及小型模型随实验保留。大文件可从本地 SDK 重新生成。原始复跑的第二份数据留在历史归档中，当前目录保存首轮数据和复跑对照。
