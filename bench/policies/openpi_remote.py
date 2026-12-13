"""Harness policy that queries an openpi policy server (bench/vla/pi05_cube.py serve) over a websocket.

    ./bench.sh-style:  harness.py --policy bench.policies.openpi_remote:OpenPIPolicy --policy_kwargs '{"port": 8000}'

Needs openpi's client package on PYTHONPATH (<openpi>/packages/openpi-client/src) and websockets +
msgpack in this environment; the model itself runs in the openpi environment. The server returns a
chunk of 10 actions; the first `replan` of them are executed before asking again (openpi's LIBERO
evaluation does the same with 5).
"""
import collections

import numpy as np

from bench.vla_io import PROMPT, state_from_env


class OpenPIPolicy:
    def __init__(self, env, host="127.0.0.1", port=8000, replan=5):
        from openpi_client import websocket_client_policy
        # waits until the server accepts connections (the job script checks the server is alive)
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.replan = replan
        self.queue = collections.deque()

    def reset(self, meta):
        self.queue.clear()

    def act(self, obs):
        if not self.queue:
            out = self.client.infer({
                "observation/image": np.ascontiguousarray(obs["pixels"]),
                "observation/goal_image": np.ascontiguousarray(obs["goal"]),
                "observation/state": state_from_env(obs["state"]),
                "prompt": PROMPT,
            })
            self.queue.extend(np.asarray(out["actions"])[: self.replan])
        return np.clip(self.queue.popleft(), -1, 1).astype(np.float32)
