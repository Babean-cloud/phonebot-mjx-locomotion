# Third-party notices

This is an **unofficial** reimplementation. It is not affiliated with or endorsed by the PhoneBot authors or UCLA RoMeLa.

The MIT [LICENSE](LICENSE) covers the original code in this repository only. It does **not** cover the robot design files (CC BY-NC 4.0) or `training/brax_ppo_mirror.py` (Apache-2.0), described below.

## PhoneBot design (CC BY-NC 4.0)

- Source: PhoneBot by Ruochen Hou, Quanyou Wang, Daniel Koh and Dennis W. Hong (UCLA RoMeLa), <https://phonebot.dev>. Paper: *PhoneBot: A Low-Cost Open Humanoid Robot Platform Reusing Smartphones*, arXiv:2610.08737.
- License: [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (as stated on phonebot.dev, checked 2026-10-29).
- Files derived from it: `urdf/phonebot.urdf`, `meshes/*.stl`, and the generated models `mjcf/*.xml`, except `mjcf/pb8_*.xml`. The PB8 body is built from primitive shapes by `mjcf/build_pb8.py` and does not use the PhoneBot design files; it is covered by the MIT license.
- Changes made: exported from the official assembly via Onshape, renamed and re-oriented the 13 joints (J01–J13), added simplified collision boxes, an estimated mass distribution (1.722 kg), actuator, sensor and keyframe definitions for MuJoCo. The official STEP assembly and BOM are not redistributed here; get them from phonebot.dev.
- These files may not be used for commercial purposes.

## Brax (Apache License 2.0)

- `training/brax_ppo_mirror.py` is a modified copy of `brax/training/agents/ppo/train.py` from [Brax](https://github.com/google/brax) 0.14.2, Copyright The Brax Authors, licensed under the [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0). The original header is kept; the modification (sagittal-mirror sample augmentation) is marked `PhoneBot mirror` in the file.

## MuJoCo Playground (Apache License 2.0)

- `training/phonebot_walk_env.py` follows the structure of the Berkeley Humanoid joystick task in [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), and `training/reference_berkeley_walk.py` runs that task unchanged as a reference.
