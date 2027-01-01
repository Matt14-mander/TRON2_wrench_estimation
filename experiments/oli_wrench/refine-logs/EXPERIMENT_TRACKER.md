# 外力估计实验进度 · 2027-01-01

|编号|状态|证据|
|---|---|---|
|1 浮动基座惯性矩阵、广义速度、接触参考点校验|DONE|verify.py，results/physics_checks.json|
|2 四手各自 13 维增广 KF|DONE|estimators.py，predict.py，pred/|
|3 站立、低速、转向五组配对|DONE|data/test，results/summary.csv|
|4 RMSE、偏差、延迟、CPU|DONE|results/axes.csv，per_run.csv，timing.json|
|5 共享箱体合力与合力矩约束|DONE|estimators.py，P 及另列的 Padapt|
|6 偏载与模型误差|DONE|results/summary.csv，calibration.csv，holdout.csv，diagnostics.csv|

初次质心写入预检未通过，已改为 XML 编译前设置并重跑全部采集。主试验 3 开发轨迹和 9 条测试轨迹，每条测试三组传感噪声。额外 4 条留出运动每条两组新噪声，未重新拟合。范围限 OLI P4 托板平地仿真离线估计。

冻结回退阈值后再跑 4 条 ±12 cm 偏载的双向转弯，见 [挑战集](../results/challenge.csv)。最终共 20 条不同的物理轨迹。

在本机从零运行 [run_all.py](../run_all.py)，隔离目录 20270101_124007_866289 的 124 个文件与首轮 SHA-256 完全一致，包括 20 份接触真值、20 份运动学记录、70 份预测、3 份模型文件、9 张 CSV 与 2 份物理核验记录。耗时相关文件不比较。见[对照记录](../results/reproduction.json)与[执行日志](../results/reproduction.log)。
