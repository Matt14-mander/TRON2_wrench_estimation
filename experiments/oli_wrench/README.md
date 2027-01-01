# OLI 双机四手外力估计实验

[完整结果与方案取舍](refine-logs/EXPERIMENT_RESULTS.md) · [结果图](results/summary.png) · [核验报告](EXPERIMENT_AUDIT.md) · [文件索引](MANIFEST.md)

在已有 OLI P4 平托场景运行 20 条 MuJoCo 物理仿真，包括 3 条开发、9 条主测和两批各 4 条新轨迹。每条均为两台自由基座 HU_D04_01、四只托板和一个自由箱体。采用 SDK 自带的移动策略、编队引导与双臂控制，未接入实机或改变控制回路。P4 能取得求解器原生接触力，适合本次评估。未在 TRON2 复跑，当前可用的 TRON2 双机固定基座场景无法提供同样的步行对照。

[回到仓库首页](../../README.md) · [TRON2 实验计划](../../DEVELOPMENT_PLAN.md)

## 复跑

Windows 本机 SDK 为 `E:\Robot\oli_multi_robot_sim_v2.6.5\mujoco_sim\transport`，该模块所在仓库提交 96d5406。路径改变时，可将环境变量 `OLI_TRANSPORT` 指向相应的 transport 目录，保留 SDK 相对资产布局。本机 Python 3.12.3、MuJoCo 3.2.7、NumPy 1.26.4、SciPy 1.13.1、pandas 2.2.2、Matplotlib 3.10.8、ONNX Runtime 1.22.1（SDK 的 .deps），另需 PyYAML、threadpoolctl 与微软雅黑字体。

```powershell
Set-Location -LiteralPath 'E:\Robot\Sustech-多人形协作\TRON2_wrench_estimation\experiments\oli_wrench'
& 'E:\anaconda3\python.exe' -B .\check_results.py
& 'E:\anaconda3\python.exe' -B .\run_all.py
```

本机已保留首轮原始数据、动力学缓存和预测，第一条 Python 命令可直接核对分组、预测和回退。这些大文件由 Git 忽略。在新克隆中可直接执行第二条 Python 命令，复跑结束时会自动核验新生成的数据。第二条从头运行实验，在 `reruns/时间戳/` 新建独立目录，约需 640 MB。执行日志保存在该目录的 execution.log。计时随系统负载改变。脚本只复制实验代码，运行时读取 SDK 资产。逐个直接执行采集与评分脚本会覆盖当前目录同名数据，复现优先使用 run_all.py。

## 数据与信号边界

1. [采集](collect.py)调用原生 `mj_contactForce` 读取箱体各接触点的六维力，按 geom 次序确定符号，用接触坐标系旋到世界系，叠加力臂叉乘后转到各托板几何中心。每手真值是箱体作用于手的力和力矩，顺序 AL、AR、BL、BR。非托板接触仅计入箱体整体平衡核算和离线分组。接口见 [MuJoCo 3.2.7 API](https://mujoco.readthedocs.io/en/3.2.7/APIreference/APIfunctions.html#mj-contactforce)。
2. [测量与建模](signals.py)只读 kinematics 下的机器人状态、力矩代理和箱体传感器。传感器由仿真状态合成，箱体几何中心比力由线速度增量减重力得到。臂力矩取控制量，已逐步核验当前仿真下等于执行器广义力。加入位置、速度和姿态噪声，关节力矩白噪声 0.04 N·m、每条轨迹固定零偏标准差 0.018 N·m，箱体比力白噪声 0.12 m/s²、零偏标准差 0.018 m/s²。未模拟完整电机摩擦、基座状态估计漂移、IMU 饱和、通信时延和不同步。
3. [训练](train.py)使用独立开发轨迹 3.3 / 4.7 / 3.7 kg，箱体偏心 +6 / −8 / +10 cm。A、B、C 各 15 组参数，开发目标为分量力 MSE 加 100 倍分量力矩 MSE。D 用三折留一轨迹选岭系数，标准化和学习权重仅用开发集。见[选参轨迹](model/train_sweep.json)和[最终参数](model/hyperparameters.json)。
4. [推理](predict.py)不接收接触、求解器约束力、真实偏心量或测试标签。A–D 只接收机器人特征，P 及其扩展额外使用箱体位姿、陀螺仪、比力和质量先验。仿真真值保存在独立 gt 目录。评估、验证和附加测试脚本可读标签，预测函数不访问这些文件。
5. [计分](evaluate.py)、[第一次留出](holdout.py)、[诊断](diagnostics.py)、[门控](gate.py)、[双向转弯复验](challenge.py)保留全部任务窗。主测每条物理轨迹重放 11、37、89 三个噪声种子。站立、低速直行、转向的主测前进指令分别为 0、0.22、0.22，转向角速度指令 5°/s 持续 4 s。输入为策略指令，箱体实测位移和航向另见逐条 checks JSON。传感器噪声重放不增加物理轨迹数量。

## 动力学与估计器

MuJoCo 状态维度 nq=143、nv=128、nu=62。两台机器人各有 68 个位置参数和 61 个速度分量，箱体 7 个位置参数和 6 个速度分量。自由关节的位置和线速度在世界系，角速度在局部系，四元数采用 wxyz。见 [MuJoCo 坐标约定](https://mujoco.readthedocs.io/en/3.2.7/overview.html)及[动力学方程](https://mujoco.readthedocs.io/en/3.2.7/computation/index.html)。

对每只手取臂关节对应的七行动量 p = M_arm(q)v。离散积分包含相邻质量矩阵之差乘新速度、驱动力矩、偏置和隐式阻尼。M 和雅可比每 1 ms 更新，10 步合并为一个 100 Hz 输出窗。令 G 为该手雅可比转置的窗均值，u 为已知项积分，有 p⁺ ≈ p + u + 0.01 G w。区间内力和雅可比乘积用均值近似。各实现见 [estimators.py](estimators.py)。

- A 去除自由基座速度列的贡献并在根速度为零时重算偏置，保留当前姿态。B 使用完整浮动耦合。两者均做动量创新指数平滑和正则化最小二乘反演。
- C 每手 13 维状态为七维广义动量和六维世界系力旋量，力旋量按随机游走，观测为动量，以 Joseph 形式更新协方差。方法背景可参阅[广义动量与卡尔曼滤波接触力估计](https://www.research-collection.ethz.ch/items/847da1cf-cc07-4fbc-9307-d7b44df6e335)。本实现面向当前 OLI 离散模型。
- D 在 B 上学习每手残差。34 维输入含当前估计、相邻差值、非线性变换、雅可比子块和已知动量变化率。没有使用物体信息。
- P 将四手结果搬移到箱体几何中心，用箱体牛顿–欧拉平衡给出的合力与合力矩作六维软观测。取四手局部 KF 后验协方差的块对角近似做一次更新。共享修正仅用于输出。四手共 24 个力旋量分量，单靠 6 个合力约束无法唯一恢复内力，依然需要各手局部观测。
- Padapt 在 0.40–1.40 s 静持段用 C 的合力与力矩拟合箱体长轴偏心 y，最小二乘拟合 M_O ≈ y(e_y × F)，限幅 ±0.30 m，从 1.40 s 起修正质心加速度、惯量和力矩。Gate 另按每窗标准化创新判断是否回退 C。两个扩展均单列，未替换原提案 P。

## 物理核验

[verify.py](verify.py)在前 16 条轨迹间隔 31 个物理步抽样，核验虚功、广义速度索引和接触参考点，箱体平衡则按整窗核验。质量矩阵检查帧正定，最小特征值约 2.0×10⁻⁶。四元数差分与记录速度最大误差 1.36×10⁻¹³，干净传感器的臂关节方程残差 RMS 最大约 4.61×10⁻¹⁵ N·m。箱体合力和合力矩平衡 RMS 最大约 0.00020 N 和 0.00041 N·m。这些检查使用校验真值，与估计器的带噪预测误差分开报告。

turn_2 的五个不同长度前缀输出与全轨迹对应前缀一致，修改箱体加速度和位置输入不会改变 A–D。另四条新转弯单独核算。原始记录见 [physics_checks.json](results/physics_checks.json) 和 [challenge_checks.json](results/challenge_checks.json)。

## 独立目录复跑

在本机从零运行 [run_all.py](run_all.py)，隔离目录 20270101_124007_866289 的 124 个文件与首轮 SHA-256 完全一致，包括 20 份接触真值、20 份运动学记录、70 份预测、3 份模型文件、9 张 CSV 与 2 份物理核验记录。耗时相关文件不比较。见[对照记录](results/reproduction.json)与[执行日志](results/reproduction.log)。
