"""π0.5 on the Cube pose benchmark, or on iiwa 14 pushing with VLA_ROBOT=iiwa, with openpi
(github.com/Physical-Intelligence/openpi, Apache-2.0).

Runs in the openpi environment (openpi's scripts/ are imported from its repository):
    python /path/bench/vla/pi05_cube.py norm-stats                 # once per dataset
    python /path/bench/vla/pi05_cube.py train --exp run1           # resumes if run1 has checkpoints
    python /path/bench/vla/pi05_cube.py serve --exp run1 [--step N] --port 8000

The config follows openpi's pi05_libero fine-tune, with Cube inputs: the camera image goes to the
base camera slot, the goal image to the (left) wrist slot, the third slot is masked. State is the
5-D proprioception from bench/vla_io.py; actions are the env's 5-D relative commands (already
deltas, so no delta transform), predicted 10 at a time. With VLA_ROBOT=iiwa the same holds with the
iiwa's 3-D tip state and 3-D actions; that config is named pi05_iiwa, so its norm stats and
checkpoints sit apart from Cube's.
Paths: HF_LEROBOT_HOME (dataset), OPENPI_DATA_HOME (base weights, tokenizer), PI05_WORK (assets, checkpoints).
"""
import argparse
import dataclasses
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vla_io import ACTION_DIM, PROMPT, ROBOT  # noqa: E402

from openpi import transforms as _transforms  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models import pi0_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402
from openpi.training import optimizer as _optimizer  # noqa: E402
from openpi.training import weight_loaders  # noqa: E402

REPO_ID = os.environ.get("CUBE_REPO_ID", {"cube": "local/cube_goal", "iiwa": "local/iiwa_push_goal"}[ROBOT])
WORK = pathlib.Path(os.environ.get("PI05_WORK", "."))


def _parse_image(image):
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


@dataclasses.dataclass(frozen=True)
class CubeInputs(_transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base = _parse_image(data["observation/image"])
        goal = _parse_image(data["observation/goal_image"])
        inputs = {
            "state": data["observation/state"],
            "image": {"base_0_rgb": base, "left_wrist_0_rgb": goal, "right_wrist_0_rgb": np.zeros_like(base)},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_,
                           "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_},
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class CubeOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}


@dataclasses.dataclass(frozen=True)
class CubeDataConfig(_config.DataConfigFactory):
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "image", "observation/goal_image": "goal_image",
            "observation/state": "state", "actions": "actions", "prompt": "prompt"})])
        data_transforms = _transforms.Group(inputs=[CubeInputs(model_type=model_config.model_type)],
                                            outputs=[CubeOutputs()])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=data_transforms,
                                   model_transforms=_config.ModelTransformFactory()(model_config))


def make_config(exp="run1", steps=20_000, batch=64, lr=5e-5, smoke=False):
    """smoke: openpi's tiny "dummy" model with random weights, to check the pipeline end to end quickly."""
    model = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False,
                                 **(dict(paligemma_variant="dummy", action_expert_variant="dummy") if smoke else {}))
    return _config.TrainConfig(
        name=f"pi05_{ROBOT}_smoke" if smoke else f"pi05_{ROBOT}",
        exp_name=exp,
        model=model,
        data=CubeDataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True)),
        batch_size=batch,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(1_000, steps // 10), peak_lr=lr,
                                                   decay_steps=steps, decay_lr=lr / 10),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None if smoke else 0.999,
        weight_loader=(weight_loaders.NoOpWeightLoader() if smoke else
                       weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params")),
        num_train_steps=steps,
        save_interval=steps if smoke else 2_500,
        keep_period=5_000,
        log_interval=1 if smoke else 100,
        num_workers=0 if smoke else 8,
        wandb_enabled=False,
        assets_base_dir=str(WORK / "assets"),
        checkpoint_base_dir=str(WORK / "checkpoints"),
    )


def latest_step(ckpt_dir: pathlib.Path):
    steps = [int(p.name) for p in ckpt_dir.iterdir() if p.name.isdigit()] if ckpt_dir.is_dir() else []
    return max(steps) if steps else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["norm-stats", "train", "serve"])
    p.add_argument("--exp", default="run1")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--step", type=int, default=None, help="serve: checkpoint step (default: latest)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max_frames", type=int, default=None, help="norm-stats: frames to sample (default: all)")
    p.add_argument("--smoke", action="store_true", help="tiny dummy model, no base weights (pipeline check)")
    a = p.parse_args()
    cfg = make_config(a.exp, a.steps, a.batch, a.lr, a.smoke)
    _config._CONFIGS_DICT[cfg.name] = cfg  # so openpi's own scripts find it by name
    import openpi
    sys.path.insert(0, str(pathlib.Path(openpi.__file__).resolve().parents[2]))  # repo root, for scripts.*

    if a.cmd == "norm-stats":
        import scripts.compute_norm_stats as norm_stats
        norm_stats.main(cfg.name, max_frames=a.max_frames)
    elif a.cmd == "train":
        import scripts.train as train
        if latest_step(cfg.checkpoint_dir) is not None:
            cfg = dataclasses.replace(cfg, resume=True)
            print(f"resuming {cfg.checkpoint_dir} from step {latest_step(cfg.checkpoint_dir)}")
        elif cfg.checkpoint_dir.exists():  # left by a run stopped before its first checkpoint: nothing to keep
            cfg = dataclasses.replace(cfg, overwrite=True)
        train.main(cfg)
    else:
        from openpi.policies import policy_config
        from openpi.serving import websocket_policy_server
        step = a.step if a.step is not None else latest_step(cfg.checkpoint_dir)
        if step is None:
            sys.exit(f"no checkpoint in {cfg.checkpoint_dir}")
        policy = policy_config.create_trained_policy(cfg, cfg.checkpoint_dir / str(step), default_prompt=PROMPT)
        print(f"serving {cfg.checkpoint_dir / str(step)} on port {a.port}", flush=True)
        websocket_policy_server.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=a.port,
                                                      metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
