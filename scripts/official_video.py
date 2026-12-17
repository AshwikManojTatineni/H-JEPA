"""Record planning episodes of a released H-JEPA checkpoint as videos, using the authors' eval.py.

Run from the official repo's h_jepa/ directory with its venv (official_eval.slurm does this):
    python /workspace/run/scripts/official_video.py --env fourroom --model hjepa_l3 --seed 42 \
        --tasks 4 --out /workspace/run/logs/official/videos

Their eval plans each task in its own one-environment World (eval.chunk_size defaults to 1). This
script runs their eval.py unchanged on the first --tasks tasks and only listens in: every frame the
simulator renders during the episode (MuJoCo for AntMaze and Cube, the 2-D renderer for FourRoom) is
kept at the renderer's own resolution, and when the World closes it is written as
task_<i>_<success|fail>.mp4 with the goal image beside it. Planning results go to a scratch
eval_video_* folder next to the checkpoint, never to the eval_<planner> folders the tables read.
"""
import argparse
import os
import re
import runpy
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--env", required=True, help="fourroom | ant | cube | pusht")
p.add_argument("--model", required=True, help="lewm | hjepa_l2..4 | hwm_l2..4")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--tasks", type=int, default=4, help="first N of the 50 evaluation tasks")
p.add_argument("--out", required=True)
p.add_argument("--fps", type=int, default=None, help="default 5 for cube (30-step episodes), else 10")
p.add_argument("--after", type=int, default=10, help="frames kept after the goal is reached")
p.add_argument("--tag", default="", help="suffix for the output folders, e.g. pose (cube pose benchmark)")
p.add_argument("overrides", nargs="*", help="extra eval.py overrides, e.g. load_eval_trajs_path=... eval.eval_budget=100")
a = p.parse_args()
a.fps = a.fps or (5 if a.env == "cube" else 10)

plan = "flat" if a.model == "lewm" else "l" + re.search(r"_l(\d+)", a.model).group(1)  # hjepa_l3(_ft_panda)
run = os.path.join(os.environ["HJEPA_HOME"], "ckpts", a.env, f"{a.env}_{a.model}", f"seed{a.seed}")
ckpt = os.path.join(run, f"{a.env}_{a.model}_object.ckpt")
tag = f"_{a.tag}" if a.tag else ""
scratch = os.path.join(run, f"eval_video{tag}_{plan}")
shutil.rmtree(scratch, ignore_errors=True)  # finished chunks are skipped, so start clean
out = os.path.join(a.out, f"{a.env}{tag}_{a.model}_s{a.seed}")
os.makedirs(out, exist_ok=True)

sys.path[0] = os.getcwd()  # their h_jepa/ modules, not this scripts/ folder
import stable_worldmodel.world as swm_world  # noqa: E402
import stable_worldmodel.wrapper as swm_wrapper  # noqa: E402


def to_rgb(x):
    """Any image-like array (HWC/CHW, uint8/float, with leading history dims) -> HxWx3 uint8."""
    x = np.asarray(x.detach().cpu() if hasattr(x, "detach") else x)
    while x.ndim > 3:
        x = x[-1]
    if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
        x = x.transpose(1, 2, 0)
    if x.dtype != np.uint8:
        x = x.astype(np.float32)
        if x.min() < 0:
            x = (x + 1) / 2 if x.min() >= -1.01 else (x - x.min()) / max(np.ptp(x), 1e-6)
        x = (np.clip(x if x.max() > 1.5 else x * 255, 0, 255)).astype(np.uint8)
    if x.ndim == 2 or x.shape[-1] == 1:
        x = np.repeat(x.reshape(x.shape[0], x.shape[1], 1), 3, axis=-1)
    return x[..., :3]


state = {"recording": False, "frames": [], "goal": None, "success_at": None, "task": 0}

orig_get_pixels = swm_wrapper.AddPixelsWrapper._get_pixels


def get_pixels(self):
    if state["recording"]:
        render = getattr(self.env.unwrapped, "render_multiview", None)
        img = (render if callable(render) else self.env.render)()
        if isinstance(img, dict):
            img = next(iter(img.values()))
        elif isinstance(img, (list, tuple)):
            img = img[0]
        state["frames"].append(to_rgb(img))
    return orig_get_pixels(self)


orig_step = swm_world.World.step


def step(self):
    if not state["frames"] and "pixels" in self.infos:  # start view and goal, before the first action
        state["frames"].append(to_rgb(self.infos["pixels"][0]))
        if "goal" in self.infos:
            state["goal"] = to_rgb(self.infos["goal"][0])
    state["recording"] = True
    try:
        orig_step(self)
    finally:
        state["recording"] = False
    if state["success_at"] is None and self.terminateds is not None and bool(self.terminateds[0]):
        state["success_at"] = len(state["frames"])


orig_close = swm_world.World.close


def write_video(frames, path, fps):
    try:
        import imageio.v2 as imageio
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
            for f in frames:
                w.append_data(f)
        return path
    except Exception as e:  # no ffmpeg backend: fall back to a GIF
        gif = path[:-4] + ".gif"
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
        print(f"(mp4 failed: {e}; wrote GIF instead)")
        return gif


def close(self, **kw):
    frames, ok = state["frames"], state["success_at"] is not None
    if frames:
        if ok:
            frames = frames[: state["success_at"] + a.after]
        h = max(256, frames[-1].shape[0])
        size = lambda im: im.resize((round(im.width * h / im.height), h), Image.NEAREST if im.height < h / 2 else Image.BILINEAR)
        goal = size(Image.fromarray(state["goal"])) if state["goal"] is not None else None
        tiles = []
        for t, f in enumerate(frames):
            cur = size(Image.fromarray(f))
            w = cur.width + (goal.width + 8 if goal else 0)
            top = 40
            canvas = Image.new("RGB", (w + (w % 2), h + top + (h % 2)), (255, 255, 255))
            canvas.paste(cur, (0, top))
            if goal:
                canvas.paste(goal, (cur.width + 8, top))
            reached = ok and t >= state["success_at"]
            d = ImageDraw.Draw(canvas)
            d.text((6, 6), f"{a.env} {a.model} seed {a.seed} | task {state['task']}", fill=(0, 0, 0))
            d.text((6, 22), f"step {t}" + ("  GOAL REACHED" if reached else ""),
                   fill=(0, 120, 0) if reached else (0, 0, 0))
            if goal:
                d.text((cur.width + 14, 22), "goal", fill=(0, 0, 0))
            tiles.append(np.asarray(canvas))
        path = write_video(tiles, os.path.join(out, f"task_{state['task']:02d}_{'success' if ok else 'fail'}.mp4"), a.fps)
        print(f"video: {path} ({len(tiles)} frames, {'reached the goal' if ok else 'did not reach the goal'})")
    state.update(frames=[], goal=None, success_at=None, task=state["task"] + 1)
    return orig_close(self, **kw)


swm_wrapper.AddPixelsWrapper._get_pixels = get_pixels
swm_world.World.step = step
swm_world.World.close = close

sys.argv = ["eval.py", f"--config-name={a.env}_{plan}", f"seed={a.seed}", f"policy={ckpt}",
            f"output.dir={scratch}", f"eval.num_eval={a.tasks}", *a.overrides]
runpy.run_path(os.path.abspath("eval.py"), run_name="__main__")
print(f"videos in {out}")
