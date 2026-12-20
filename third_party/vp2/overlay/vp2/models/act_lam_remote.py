"""VP2 model plugin that delegates ACT-LAM inference to an ACT-LAM worker."""

from __future__ import print_function

import os
import pickle
import struct
import subprocess
from pathlib import Path

import numpy as np

from vp2.models.model import VideoPredictionModel


HEADER = struct.Struct(">Q")


def _read_exact(stream, size):
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError("ACT-LAM worker exited before returning a response")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class ACTLAMRemoteModel(VideoPredictionModel):
    """Generic VP2 model adapter for any ACT-LAM checkpoint with the VP2 contract."""

    base_prediction_modality = "rgb"

    def __init__(
        self,
        checkpoint,
        python,
        code_root,
        precision="fp32",
        model_batch_size=8,
        n_past=2,
        device="cuda",
        planning_modalities=None,
    ):
        del planning_modalities
        self.checkpoint = str(Path(checkpoint).expanduser())
        self.code_root = str(Path(code_root).expanduser())
        self.num_context = int(n_past)
        self.model_batch_size = int(model_batch_size)
        if self.num_context < 1 or self.model_batch_size < 1:
            raise ValueError("n_past and model_batch_size must be positive")
        script = Path(self.code_root) / "scripts" / "downstream" / "vp2_lam_worker.py"
        if not script.is_file():
            raise FileNotFoundError("ACT-LAM worker script not found: {}".format(script))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [self.code_root, env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        env["ACT_LAM_ROOT"] = self.code_root
        self._process = subprocess.Popen(
            [str(python), str(script)],
            cwd=self.code_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
            bufsize=0,
        )
        self._closed = False
        metadata = self._request(
            "init",
            checkpoint=self.checkpoint,
            precision=str(precision).lower(),
            model_batch_size=self.model_batch_size,
            n_past=self.num_context,
            device=str(device),
        )
        self.model_metadata = dict(metadata)
        if int(self.model_metadata.get("num_context", self.num_context)) != self.num_context:
            raise ValueError("ACT-LAM worker n_past does not match VP2 model config")
        self.action_dimension = int(self.model_metadata["action_dim"])

    def _request(self, command, **payload):
        if self._closed or self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("ACT-LAM worker is closed")
        message = pickle.dumps({"command": command, "payload": payload}, protocol=4)
        self._process.stdin.write(HEADER.pack(len(message)))
        self._process.stdin.write(message)
        self._process.stdin.flush()
        size = HEADER.unpack(_read_exact(self._process.stdout, HEADER.size))[0]
        response = pickle.loads(_read_exact(self._process.stdout, size))
        if not response.get("ok", False):
            raise RuntimeError(response.get("error", "ACT-LAM worker request failed"))
        return response.get("result")

    def __call__(self, batch):
        video = np.asarray(batch.get("video"), dtype=np.float32)
        actions = np.asarray(batch.get("actions"), dtype=np.float32)
        if video.ndim != 5 or video.shape[-1] != 3:
            raise ValueError("VP2 video must be [B,T,H,W,3], got {}".format(video.shape))
        if actions.ndim != 3 or actions.shape[0] != video.shape[0]:
            raise ValueError("VP2 actions must be [B,T,A], got {}".format(actions.shape))
        if actions.shape[-1] != self.action_dimension:
            raise ValueError(
                "ACT-LAM checkpoint action_dim={} but VP2 action_dim={}".format(
                    self.action_dimension, actions.shape[-1]
                )
            )
        predictions = np.asarray(self._request("predict", video=video, actions=actions))
        expected = (video.shape[0], actions.shape[1], video.shape[2], video.shape[3], 3)
        if predictions.shape != expected:
            raise ValueError("ACT-LAM worker returned {}, expected {}".format(predictions.shape, expected))
        if not np.isfinite(predictions).all() or predictions.min() < -1e-4 or predictions.max() > 1.0001:
            raise ValueError("ACT-LAM worker returned invalid RGB values")
        return {"rgb": predictions.astype(np.float32, copy=False)}

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.poll() is None and self._process.stdin is not None:
                message = pickle.dumps({"command": "close", "payload": {}}, protocol=4)
                self._process.stdin.write(HEADER.pack(len(message)))
                self._process.stdin.write(message)
                self._process.stdin.flush()
                if self._process.stdout is not None:
                    size = HEADER.unpack(_read_exact(self._process.stdout, HEADER.size))[0]
                    _read_exact(self._process.stdout, size)
        except (EOFError, OSError, RuntimeError, BrokenPipeError):
            pass
        finally:
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
