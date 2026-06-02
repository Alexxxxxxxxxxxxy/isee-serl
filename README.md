# isee-serl

`isee-serl` 现在收敛为面向 `Piper` 真实机械臂的训练工程，核心能力只有四件事：

- `3D 鼠标` 遥操作与人工 demo 采集
- 基于相机图像的像素观测训练
- `Actor/Learner + online/demo 双 buffer` 异步训练
- 在线 intervention 与手动奖励

当前版本已经明确去掉：

- `AprilTag`
- 手眼标定
- 相机坐标对齐
- 模拟环境

项目参数入口统一为 `argparse`，不再使用 YAML 配置。

## 安装

```bash
pip install -r requirements.txt
pip install -e .
```

真实机器人通常还需要：

- `piper_sdk`
- `pyrealsense2`
- `pyspacemouse`

安装后可直接使用：

- `isee-serl-collect`
- `isee-serl-record-demos`
- `isee-serl-train-piper`
- `isee-serl-train-rlpd`

## 真实流程

推荐按下面顺序使用：

1. 先用 `teleop_piper_spacemouse.py` 确认 3D 鼠标和机械臂方向一致。
2. 用 `collect_piper_demos.py` 或 `record_demos.py` 采集人工 demo。
3. 采集脚本自动导出训练可用的 `npz` / `pkl`。
4. 用 `train_piper.py --demo_path ...` 启动真实训练。
5. 训练中如果需要人工接管，追加 `--enable_spacemouse_expert`。
6. 训练中如果需要人工奖励，在终端或可视化窗口按 `Space`。

## 硬件与控制

### 机械臂

- 默认使用 `can0` 连接 `Piper`
- 初始位姿与 `teleop_piper_spacemouse.py` 和采集脚本一致

### 相机

- 当前实现面向 `RealSense`
- 相机只负责提供 RGB 像素观测

### 3D 鼠标

- 平移三轴控制 `x/y/z`
- 左键打开夹爪
- 右键关闭夹爪
- 当前动作空间固定为 4 维：`[dx, dy, dz, gripper]`
- 旋转轴不参与训练动作

## 数据采集

推荐命令：

```bash
python collect_piper_demos.py --exp-name piper_push --successes-needed 10 --export-format both
```

兼容入口：

```bash
python record_demos.py --exp-name piper_push --successes-needed 10 --export-format both
```

### 采集控制

- 3D 鼠标移动：控制机械臂平移
- 按钮 0：夹爪打开
- 按钮 1：夹爪关闭
- 可视化窗口 `Space`：记录当前成功并结束本条 episode
- 可视化窗口 `Q`：退出并保存已有数据

### 采集建议

- 初始先收 5 到 10 条高质量成功 demo
- 成功样本优先保证稳定、慢、少抖动
- 成功只在动作明确完成时按 `Space`
- 先提升 demo 质量，再扩数量

### 常用示例

采集 5 条成功 demo：

```bash
python collect_piper_demos.py --exp-name piper_push --successes-needed 5
```

固定采集 20 个 episode，并导出 `npz` 和 `pkl`：

```bash
python collect_piper_demos.py --num-episodes 20 --export-format both --export-dir demo_data
```

### 导出结果

采集阶段会生成：

- `buffer/*.npz`
- `demo_data/*.npz`
- `demo_data/*.pkl`

训练兼容 `npz` 中的关键字段：

- `observations`
- `next_observations`
- `actions`
- `rewards`
- `discounts`
- `dones`
- `is_demo`

## 真实训练

### 训练结构

训练链路采用 `Actor/Learner` 异步结构：

- actor 进程与真实环境交互
- learner 进程执行更新
- 在线数据写入 `online_buffer`
- demo 和 intervention 数据写入 `demo_buffer`
- learner 从两路 buffer 采样并拼接 batch

### 使用 demo 训练真实 Piper

```bash
python train_piper.py ^
  --demo_path demo_data/piper_push_10_demos.npz ^
  --learner_device cuda ^
  --actor_device cpu ^
  --num_actors 1 ^
  --total_env_steps 50000
```

### 在线训练时启用 3D 鼠标 intervention

```bash
python train_piper.py ^
  --demo_path demo_data/piper_push_10_demos.npz ^
  --num_actors 1 ^
  --enable_spacemouse_expert ^
  --visualize
```

启用后：

- policy 正常给出动作
- 人移动 3D 鼠标时，expert 动作覆盖 policy 动作
- intervention transition 被写入 `demo_buffer`
- learner 继续从 `online_buffer + demo_buffer` 混合训练

## 手动奖励

当前真实机器人训练里，奖励主要来自人工触发。

### 触发方式

- 终端聚焦时按 `Space`
- 可视化窗口聚焦时按 `Space`

### 奖励行为

- 每次触发累计 `+10.0`
- 在下一次 `env.step()` 中被消耗
- 控制台会打印 `[手动奖励]` 日志

### 成功判定

- 当前真实训练中，`reward > 0` 会被视为一次成功信号
- 项目不再依赖外部物体定位，也不再自动计算目标距离奖励

## 异步 Buffer 与异步更新

### replay 写入

- actor 先把 transition 写进多进程 queue
- learner 主循环从 queue 取数据
- 数据分别送入 `online_replay` 和 `demo_replay`
- replay 内部有单独写线程异步落入内存

### replay 采样

- `online_batch_size = batch_size * (1 - demo_batch_ratio)`
- 剩余 batch 从 `demo_replay` 采样
- 两路 batch 用 `concat_batches()` 拼接

### 策略更新

- learner 按 `updates_per_step` 执行 SAC update
- critic、actor、alpha 分别更新
- target 网络通过 soft update 同步
- actor 权重按 `sync_every_env_steps` 广播给 actor 进程

## 常见排查

### 相机打不开

- 检查 `pyrealsense2` 是否安装
- 检查 RealSense 是否被其他程序占用
- 检查当前分辨率/帧率是否被设备支持

### 3D 鼠标能动但训练没有记录 intervention

- 检查是否加了 `--enable_spacemouse_expert`
- 检查当前 actor 是否就是正在连接真实机器人
- 检查移动或按键是否超过 deadzone

### 手动奖励没反应

- 检查终端或 OpenCV 窗口是否在焦点上
- 检查后续是否真正执行了下一次 `env.step()`
- 检查控制台是否打印 `[手动奖励]`

## 当前静态结论

从代码结构推理，当前真实链路是通的：

1. `collect_piper_demos.py` 采集 3D 鼠标轨迹并落盘到 episode buffer。
2. `save_npz()` 会把 episode 重新拼成训练兼容格式。
3. `train_piper.py` 把 demo 读进 `demo_replay`。
4. actor 在线采样写入 `online_replay`。
5. learner 从 `online/demo` 两路 buffer 混合采样并更新策略。
6. 如果打开 `--enable_spacemouse_expert`，intervention 轨迹会进入 `demo_buffer`。

当前真实模式下的重要前提是：

- 默认更适合 `num_actors=1`
- 成功信号依赖人工奖励
- 不再存在自动目标奖励、模拟环境或自动物体对齐模块
