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
