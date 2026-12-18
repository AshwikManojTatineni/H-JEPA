"""Fine-tune a released Cube H-JEPA on another arm's data, with the authors' own training script.

Run from their h_jepa/ folder, with the fine-tune config copied into config/train/:
    XEMB_INIT_CKPT=$HJEPA_HOME/ckpts/cube/cube_hjepa_l3/seed42/cube_hjepa_l3_object.ckpt \
        python bench/xemb/finetune.py --config-name cube_hjepa_l3_ft_panda seed=42

main_hjepa.py builds the model from the config and trains it from random weights. This wrapper changes
one thing: right after the model is built, the released weights are loaded into it (all levels,
encoders, predictors, action encoders), so training continues from the UR5e model instead of starting
over. It patches hjepa_utils.create_world_model, then runs main_hjepa.py as a script (as
scripts/official_video.py runs eval.py), so Hydra finds config/train exactly as in a normal run. Everything else, including resuming after a time limit (from lightning_resume/last.ckpt, which
then takes precedence over these weights), is their script unchanged.
"""
import os
import runpy
import sys

import torch

sys.path.insert(0, os.getcwd())  # their h_jepa/ folder

import hjepa_utils  # noqa: E402  (main_hjepa.py takes create_world_model from here)

INIT = os.environ.get("XEMB_INIT_CKPT")
_build = hjepa_utils.create_world_model


def create_from_released(cfg):
    model, losses = _build(cfg)
    if not INIT:
        raise SystemExit("XEMB_INIT_CKPT is not set: the path of the released *_object.ckpt to start from")
    src = torch.load(INIT, map_location="cpu", weights_only=False)
    # latent_action_queue (levels 2+) is a running buffer of recent macro-actions, not a learned weight; its
    # length is however full it was when saved. The new model keeps its own empty one, which refills.
    buffers = [k for k in src.state_dict() if k.endswith("latent_action_queue")]
    state = {k: v for k, v in src.state_dict().items() if k not in buffers}
    own = model.state_dict()
    shape_mismatch = [k for k in state if k in own and own[k].shape != state[k].shape]
    if shape_mismatch:
        raise SystemExit(f"released weights do not fit this config: {shape_mismatch[:5]}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k not in buffers]
    print(f"[finetune] loaded {len(state) - len(unexpected)} tensors from {INIT} (skipped running buffers: "
          f"{buffers}); missing {len(missing)}: {missing[:5]}; unexpected {len(unexpected)}: {unexpected[:5]}", flush=True)
    if len(missing) > 0.05 * len(own):
        raise SystemExit("more than 5% of the model's tensors were not in the released checkpoint")
    return model, losses


if __name__ == "__main__":
    # Patch where main_hjepa.py imports it from, then run main_hjepa.py as the script it is: Hydra finds
    # config/train next to the script only when it runs as __main__ (imported, it looks for a package).
    hjepa_utils.create_world_model = create_from_released
    script = os.path.join(os.getcwd(), "main_hjepa.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
