# PhoneBot 八轴版与飞特 C018 舵机模型

## 仿真模型

每条腿保留髋侧倾、髋俯仰、膝俯仰、踝俯仰。原 J01、J06、J07、J12、J13 在 MJCF 中固定，动作和观测里只有八个主动关节。原腿长和碰撞包络用于第一版。每个省掉的舵机用 **20 g** 的固定件近似，估算总重 **1.536 kg**。两种舵机共用这个机械近似，正式 CAD 需要再替换重量、安装位置和碰撞体。

飞特沿用 PhoneBot 的位置反馈和速度相关力矩限幅形式。C018 的 **45 rpm（约 4.71 rad/s，12 V 空载）**来自规格书。**0.80 N·m** 低速驱动力矩、1.15 N·m 制动力矩、位置环增益、等效齿隙和 0–20 ms 指令延迟都是训练先验。初版沿用原版的等效转动惯量和机械摩擦。C018 的标称 2.94 N·m 是堵转瞬时值。完整参数和随机化范围见 [训练配置](../training/phonebot_walk_env.py)。 [飞特规格书](https://www.feetech.cn/Data/feetechrc/upload/file/20240507/6385067068652648096680943.pdf#page=3) · [PhoneBot 舵机模型](https://arxiv.org/html/2610.08737v1#S4)

台架先做空载、已知负载下的小角度阶跃和反向往返，记录目标角、实测角、时间戳、电压、电流和温度。用砝码质量和力臂算负载力矩，再据此更新延迟、速度相关限幅和位置环响应。测不到的参数先保留范围。单颗通过后再检查整机同步读写、供电压降和温升。

## Ubuntu 无头训练

用现有已经跑通基准测试的 Python 环境，在仓库根目录执行。保存目录放在仓库外。首轮默认只练直走和站立。可将 `sts3215-8` 换成 `xl430-8` 做同结构对照。

```bash
python -B training/train_phonebot_walk.py check --variant sts3215-8
python -B training/train_phonebot_walk.py train --variant sts3215-8 --smoke --mirror \
  --out ~/phonebot-checkpoints/sts3215-8-smoke

python -B training/train_phonebot_walk.py train --variant sts3215-8 --mirror \
  --num-envs 512 --num-eval-envs 32 --num-evals 2 --steps 10000000 \
  --out ~/phonebot-checkpoints/sts3215-8-first

run=~/phonebot-checkpoints/sts3215-8-first
checkpoint=$(find "$run" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort | tail -n 1)
python -B training/eval_push_sweep.py "$run/$checkpoint" --robots 16 --push 0 0.20 0.35
```

Smoke 只验证训练管线。10 M 步按 6000 步/秒估算，编译和评估之外约 **28 分钟**，实际以日志中的 `training/sps` 为准。先看无推时的前进速度和摔倒率，再决定要不要加步数或提高侧推。八轴检查点可以用上述无头评估，等实测校准后再做真机导出。
