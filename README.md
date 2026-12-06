# PhoneBot locomotion in MJX — an unofficial reimplementation

Reinforcement-learning locomotion for **PhoneBot**, a 48 cm, 1.8 kg, 13-DoF humanoid that uses a smartphone as its brain ([Hou et al., UCLA RoMeLa, arXiv:2610.08737](https://arxiv.org/abs/2610.08737), [phonebot.dev](https://phonebot.dev)).
The authors published the hardware design but not the training code. This repository rebuilds the simulation model from their CAD, implements the paper's torque-aware servo model and sagittal-mirror PPO in MuJoCo MJX + Brax, and then studies push recovery in more depth than the paper.

> Unofficial and not affiliated with the PhoneBot authors. Robot design files are © the PhoneBot authors under CC BY-NC 4.0, see [NOTICE.md](NOTICE.md).

<p align="center">
  <img src="media/walk_push_0.4.gif" width="300" alt="PhoneBot walking at 0.3 m/s in MuJoCo and recovering from 0.4 m/s pushes">
  <br><em>Walking at 0.3 m/s and absorbing random 0.4 m/s pushes (policy v1, CAD visual model).</em>
</p>

## Highlights

| What | Result |
|---|---|
| **Sim model from CAD** | Official assembly → Onshape → URDF (13 revolute joints J01–J13) → MJCF. Mass budget 1.722 kg vs 1.8 kg in the paper. Collision pairs cut from 186 to 2 for training, later 16 leg–leg pairs added back. |
| **Servo model** | Paper Sec. IV-A / Table IV for the Dynamixel XL430: PD → speed-dependent asymmetric torque clamp, back-drive stiffening ρ, per-episode offset, load-dependent encoder backlash, randomized parameters. |
| **Speed** | ~370k env steps/s (2048 envs) on a laptop RTX 4060 (8 GB, WSL2); ~180k once leg–leg contacts are added (v2+). A full 100 M-step run takes ~95 min including compilation and periodic evaluation, so one experiment fits in one night. |
| **Sagittal mirroring** | Mirror-augmented PPO (paper Sec. IV-C) by patching Brax's PPO loss. Joint sign map *measured* by a kinematic + dynamic test, not copied. Mirror RMSE of the gait: median 3.4° over four non-mirrored seeds/variants → 0.9° (v2, mirrored, with leg contacts). |
| **Push robustness** | 7 policy versions, 2–3 seeds where it matters. Falls under random 0.6 m/s pushes: **84 % → 28 %**. |
| **Physics limit** | A capture-point (LIPM) measurement shows the remaining failure, a 0.6 m/s push toward the stance foot, is at the robot's zero-step capture limit, not a reward-design problem. |

## Results

![Gait symmetry and push robustness across versions](media/results.png)

<p align="center">
  <img src="media/mirror_vs_nomirror.gif" width="600" alt="Side-by-side walk: without mirroring one foot leads, with mirroring the gait is symmetric">
  <br><em>Left: no mirroring, the policy settles into a gait with the right foot leading. Right: with mirror augmentation.</em>
</p>

What each version changed, and what it taught (full numbers in the [development log](docs/training_log_zh.md), in Chinese):

| Version | Change | Outcome |
|---|---|---|
| v0 | Walking env: Berkeley Humanoid joystick template + paper's servo model, observations (actor 52 / critic 120 dims) and rewards | Learns to walk; collapses beyond the trained push range (0.4 m/s) |
| v1 | Pushes up to 1.0 m/s, CoM-centred home pose | 73 % falls at 0.6 m/s, yet the same config with **only the seed changed** gives 37 %. Lesson: compare methods with ≥ 2 seeds |
| mirror1–3 | Mirror-augmented PPO | 1st diverged (NaN), 2nd silently clipped every mirrored sample, 3rd, with the paper's old-log-prob rule, worked: symmetry 3.6° (v1) → 0.48°, partly thanks to legs passing through each other (see v2) |
| v2 | Manual testing showed legs passing through each other → added 16 leg–leg contacts | Showed mirror3's good push score (30 %) relied on interpenetration; honest baseline 68 % |
| v3 | Relaxed gait clock and a 0.7 s grace window after pushes | Forward pushes fully learned; random 0.6 m/s falls 29–40 % |
| v4 | Policy controls its own gait frequency (14th action) | Uses it sensibly (speeds up to ~1.4× after a push), but no robustness gain |
| v5 / v5b | Narrower foot soles | **No effect**. An intervention test (leg contacts disabled at eval) showed foot clashes are a symptom of failed recovery, not the cause |
| v5c | Wider nominal stance | Best and most consistent: 28 % / 28 % on two seeds |

### Servo model, one joint at a time

Before training, a single knee was simulated under five actuator models, from ideal PD to the full paper model (`mjcf/knee_step_demo.py`). The ideal PD asks for 9.4 N·m at the first instant; the real servo can give 0.93.

<p align="center"><img src="notes/assets/knee-step-45.png" width="560" alt="45 degree knee step response under five actuator models (labels in Chinese)"><br><em>45° knee step under five actuator models. Labels in Chinese.</em></p>

## Repository layout

```
urdf/        phonebot.urdf: cleaned Onshape export, 13 joints J01–J13 (CC BY-NC 4.0)
meshes/      509 STL files for visualization (CC BY-NC 4.0)
mjcf/        build_*.py turn the URDF into MuJoCo models; phonebot_walk.xml is the training model
training/    environment, PPO, evaluation and export scripts
  phonebot_walk_env.py    MJX walking environment (servo model, obs, rewards, pushes)
  train_phonebot_walk.py  training entry point (check / train, --mirror, --seed, ...)
  brax_ppo_mirror.py      Brax PPO with mirror augmentation (Apache-2.0, modified)
  phonebot_mirror.py      left-right mirror map; test_mirror.py verifies it
  eval_*.py               push sweeps, phase-locked pushes, symmetry, capture-point margin
  policies/*.npz          exported policies, runnable without JAX
media/       figures and GIFs for this page
notes/       servo-modelling notes and figures (Chinese)
docs/        development log (Chinese)
```

## Running it

Training needs JAX with a GPU, which on Windows means WSL2. Tested with Brax 0.14.2 and MuJoCo Playground; MuJoCo 3.6 in WSL, 4.0 on Windows.

```bash
# in WSL, from the repository root
python -B training/train_phonebot_walk.py check                       # environment self-test
python -B training/train_phonebot_walk.py train --smoke               # 1-minute pipeline test
python -B training/train_phonebot_walk.py train --mirror --seed 1 --min-feet-lateral 0.08   # v5c recipe, ~100 M steps
python -B training/eval_push_sweep.py <checkpoint_dir>                # falls vs push size
python -B training/export_walk_policy.py <checkpoint_dir> training/policies/my_policy.npz
```

Watching a policy needs only `mujoco` and `numpy`, no GPU:

```bash
python -B training/view_phonebot_walk.py training/policies/walk-v5c-wide-s2-102M.npz
```

The viewer has velocity sliders and push buttons; Ctrl + right-drag pushes the robot with the mouse.

### Eight-actuator experiment

Use `--variant xl430-8` or `--variant sts3215-8` for flat-ground forward walking
with fixed torso yaw, hip yaw and ankle roll. The STS3215-C018 actuator parameters
are provisional until bench measurement. The [Chinese field checklist and headless
training guide](docs/phonebot_8axis_zh.md) includes a short Ubuntu run and evaluation.

## Status and next steps

- [x] Simulation model, servo model, walking, mirror PPO, push-recovery study
- [ ] Single-joint test bench: compare the simulated XL430 step response with a real servo
- [ ] Assemble the robot (all parts printed) and deploy a policy on hardware

## License

Code: [MIT](LICENSE). Robot design files (`urdf/`, `meshes/`, `mjcf/*.xml`): CC BY-NC 4.0 from the PhoneBot authors. `training/brax_ppo_mirror.py`: Apache-2.0. Details in [NOTICE.md](NOTICE.md).

## Credits

- PhoneBot design and paper: Ruochen Hou, Quanyou Wang, Daniel Koh, Dennis W. Hong (UCLA RoMeLa).
- Environment template: Berkeley Humanoid joystick task in [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground). PPO: [Brax](https://github.com/google/brax).
- Developed with AI coding assistance (Claude). Experiment design, analysis and decisions are my own.

Built by Babean-cloud.
