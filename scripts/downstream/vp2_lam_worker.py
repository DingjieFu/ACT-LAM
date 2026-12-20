"""Persistent ACT-LAM model worker for the official VP2 model plugin.

The process is intentionally started with ACT-LAM's Python runtime. VP2 only
serializes NumPy batches over stdin/stdout and never imports ACT-LAM or its
PyTorch version. The protocol is length-prefixed pickle with three commands:
``init``, ``predict`` and ``close``.
"""

from __future__ import print_function

import hashlib
import os
import pickle
import struct
import sys
import traceback

import numpy as np


HEADER = struct.Struct(">Q")


def _read_exact(stream, size):
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("VP2 ACT-LAM worker parent closed the stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send(stream, value):
    payload = pickle.dumps(value, protocol=4)
    stream.write(HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def _checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_video(video):
    video = np.asarray(video, dtype=np.float32)
    if video.ndim != 5 or video.shape[-1] != 3:
        raise ValueError(
            "video must have shape [B,T,H,W,3], got {}".format(video.shape)
        )
    if video.size and not np.isfinite(video).all():
        raise ValueError("video contains non-finite values")
    if video.size and float(video.max()) > 1.5:
        video = video / 255.0
    if video.size and (float(video.min()) < -1e-4 or float(video.max()) > 1.0001):
        raise ValueError("video must be RGB in [0,1] or uint8-like [0,255]")
    return np.ascontiguousarray(video)


class ACTLAMBackend(object):
    def __init__(self, payload):
        # Import ACT-LAM only after stdout has been redirected by main().
        import torch

        from act_lam.downstream.adapters import build_action_adapter
        from act_lam.downstream.runtime import load_downstream_runtime

        self.torch = torch
        self.device = torch.device(
            str(payload.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        )
        self.precision = str(payload.get("precision", "fp32")).lower()
        self.model_batch_size = int(payload.get("model_batch_size", 8))
        self.n_context = int(payload.get("n_past", 2))
        if self.model_batch_size < 1 or self.n_context < 1:
            raise ValueError("model_batch_size and n_past must be positive")
        checkpoint = os.path.abspath(os.path.expanduser(str(payload["checkpoint"])))
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError("ACT-LAM checkpoint does not exist: {}".format(checkpoint))
        self.runtime = load_downstream_runtime(
            checkpoint,
            device=self.device,
            precision=self.precision,
            need_decoder=True,
            required_methods=("rollout_from_context",),
        )
        self.adapter = build_action_adapter(self.runtime.payload, self.device)
        self.adapter.eval()
        self.adapter.requires_grad_(False)
        if not self.runtime.representation.rgb_visualization_available:
            raise TypeError("ACT-LAM representation must provide an RGB decoder for VP2")
        self.checkpoint = checkpoint
        self.checkpoint_hash = _checkpoint_hash(checkpoint)
        model_meta = self.runtime.payload.get("model", {})
        self.model_name = str(model_meta.get("name", type(self.runtime.model).__name__))
        self.action_dim = int(self.adapter.action_dim)
        self.latent_dim = int(self.adapter.latent_dim)

    def metadata(self):
        return {
            "model_name": self.model_name,
            "action_dim": self.action_dim,
            "latent_dim": self.latent_dim,
            "num_context": self.n_context,
            "checkpoint_hash": self.checkpoint_hash,
            "precision": self.precision,
            "device": str(self.device),
        }

    def _predict_chunk(self, video, actions):
        torch = self.torch
        frames = torch.from_numpy(video).permute(0, 1, 4, 2, 3).contiguous()
        frames = frames.to(self.device, dtype=torch.float32, non_blocking=True)
        raw = torch.from_numpy(actions).to(self.device, dtype=torch.float32, non_blocking=True)
        history_count = self.n_context - 1
        # VP2 supplies context actions for observed transitions followed by
        # candidate planning actions. Only candidates enter the LAM rollout.
        context = frames[:, -self.n_context :]
        initial = self.runtime.representation.encode_video(context[:, -1:])[:, 0]
        candidate_raw = raw[:, history_count:]
        latent = self.adapter.encode_actions(candidate_raw)
        rollout = self.runtime.model.rollout_from_context(initial, latent)
        rollout_states = getattr(rollout, "rollout_states", None)
        if rollout_states is None or rollout_states.ndim != 5:
            raise TypeError("LAM rollout_from_context() must return rollout_states [B,T,C,H,W]")
        future_states = rollout_states[:, 1:]
        future = self.runtime.representation.decode_video(future_states)
        observed = context[:, 1:]
        # ACT-LAM decoders may emit their native resolution (the RAE decoder emits 256x256),
        # while the official VP2 environment can request a smaller camera
        # resolution (for example 64x64). Match the observed frame resolution
        # before satisfying VP2's [B,T,H,W,3] contract.
        if future.shape[-2:] != observed.shape[-2:]:
            future = torch.nn.functional.interpolate(
                future.flatten(0, 1),
                size=observed.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).reshape(
                future.shape[0], future.shape[1], future.shape[2],
                observed.shape[-2], observed.shape[-1]
            )
        output = torch.cat((observed, future), dim=1)
        output = output.clamp(0.0, 1.0).permute(0, 1, 3, 4, 2)
        return output.float().cpu().numpy()

    def predict(self, payload):
        video = _normalise_video(payload.get("video"))
        actions = np.asarray(payload.get("actions"), dtype=np.float32)
        if actions.ndim != 3 or actions.shape[0] != video.shape[0]:
            raise ValueError(
                "actions must have shape [B,T,A] aligned with video; got {}".format(actions.shape)
            )
        if video.shape[1] < self.n_context:
            raise ValueError("video has fewer frames than n_past={}".format(self.n_context))
        if actions.shape[1] <= self.n_context - 1:
            raise ValueError("actions must contain history and at least one candidate action")
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                "checkpoint action_dim={} but VP2 sent {}".format(
                    self.action_dim, actions.shape[-1]
                )
            )
        if not np.isfinite(actions).all():
            raise ValueError("actions contain non-finite values")
        outputs = []
        with self.torch.inference_mode():
            for start in range(0, video.shape[0], self.model_batch_size):
                end = min(start + self.model_batch_size, video.shape[0])
                outputs.append(self._predict_chunk(video[start:end], actions[start:end]))
        result = np.concatenate(outputs, axis=0)
        expected_length = actions.shape[1]
        if result.shape != (video.shape[0], expected_length, video.shape[2], video.shape[3], 3):
            raise ValueError(
                "LAM returned {} but VP2 expects [{},{},{},{},3]".format(
                    result.shape,
                    video.shape[0],
                    expected_length,
                    video.shape[2],
                    video.shape[3],
                )
            )
        return result


def main():
    # ACT-LAM/Hugging Face modules may print diagnostics while loading. Keep binary
    # protocol bytes on the original stdout descriptor only.
    sys.stdout = sys.stderr
    backend = None
    while True:
        try:
            header = _read_exact(sys.stdin.buffer, HEADER.size)
        except EOFError:
            return
        try:
            request = pickle.loads(_read_exact(sys.stdin.buffer, HEADER.unpack(header)[0]))
            command = request.get("command")
            payload = request.get("payload") or {}
            if command == "init":
                backend = ACTLAMBackend(payload)
                result = backend.metadata()
            elif command == "predict":
                if backend is None:
                    raise RuntimeError("worker must receive init before predict")
                result = backend.predict(payload)
            elif command == "close":
                _send(sys.__stdout__.buffer, {"ok": True, "result": None})
                return
            else:
                raise ValueError("unknown command: {}".format(command))
            _send(sys.__stdout__.buffer, {"ok": True, "result": result})
        except Exception:
            _send(
                sys.__stdout__.buffer,
                {"ok": False, "error": traceback.format_exc()},
            )


if __name__ == "__main__":
    main()
