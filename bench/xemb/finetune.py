"""Fine-tune a released Cube H-JEPA on another arm's data, with the authors' own training script.

Run from their h_jepa/ folder, with the fine-tune config copied into config/train/:
    XEMB_INIT_CKPT=$HJEPA_HOME/ckpts/cube/cube_hjepa_l3/seed42/cube_hjepa_l3_object.ckpt \
        python bench/xemb/finetune.py --config-name cube_hjepa_l3_ft_panda seed=42

main_hjepa.py builds the model from the config and trains it from random weights. This wrapper changes
one thing: right after the model is built, the released weights are loaded into it (all levels,
encoders, predictors, action encoders), so training continues from the UR5e model instead of starting
over. Everything else, including resuming after a time limit (from lightning_resume/last.ckpt, which
then takes precedence over these weights), is their script unchanged.
"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())  # their h_jepa/ folder

import main_hjepa  # noqa: E402

INIT = os.environ.get("XEMB_INIT_CKPT")
_build = main_hjepa.create_world_model


def create_from_released(cfg):
    model, losses = _build(cfg)
    if not INIT:
        raise SystemExit("XEMB_INIT_CKPT is not set: the path of the released *_object.ckpt to start from")
    src = torch.load(INIT, map_location="cpu", weights_only=False)
    state = src.state_dict()
    own = model.state_dict()
    shape_mismatch = [k for k in state if k in own and own[k].shape != state[k].shape]
    if shape_mismatch:
        raise SystemExit(f"released weights do not fit this config: {shape_mismatch[:5]}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[finetune] loaded {len(state) - len(unexpected)} tensors from {INIT}; "
          f"missing {len(missing)}: {missing[:5]}; unexpected {len(unexpected)}: {unexpected[:5]}", flush=True)
    if len(missing) > 0.05 * len(own):
        raise SystemExit("more than 5% of the model's tensors were not in the released checkpoint")
    return model, losses


main_hjepa.create_world_model = create_from_released

if __name__ == "__main__":
    main_hjepa.run()
