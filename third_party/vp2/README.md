# VP2 Official Integration

This directory contains the ACT-LAM integration layer for the official VP2
benchmark. It does not contain a copy of the VP2 source tree.

This bundle is intentionally retained because the stock VP2 model interface
cannot load ACT-LAM checkpoints. The overlay is the versioned source of
the official VP2 model-interface changes that delegate prediction to ACT-LAM. It
is not a ACT-LAM-owned environment, planner, benchmark runner, or scoring path.

## Boundary

The official benchmark process runs in the external VP2 checkout:

```text
VP2 Python 3.7 + official run_control.py
    -> VP2 ACTLAMRemoteModel plugin
    -> persistent ACT-LAM worker
    -> ACT-LAM Python 3.10 + checkpoint/decoder/ActionMLP/LAM
```

The two Python environments must remain separate. Do not import ACT-LAM from the
VP2 process and do not install VP2's legacy dependencies into the ACT-LAM
environment.

The files maintained here are:

```text
version.yaml
patches/0001-vp2-runtime-paths.patch
overlay/vp2/models/act_lam_remote.py
overlay/vp2/scripts/configs/model/act_lam_remote.yaml
setup_vp2_integration.sh
```

The overlay files are copied into the external VP2 checkout. The patch adds
the mounted-volume temporary directory and experiment-directory behavior to
the official VP2 entrypoint. The official MPPI, environment reset, goal
loading, and score logic remain in VP2.

The external checkout is a generated integration target, not the source of
truth for the overlay. After applying the bundle, verify synchronization with:

```bash
cmp -s "$ACT_LAM_ROOT/third_party/vp2/overlay/vp2/models/act_lam_remote.py" \
  "$ACT_LAM_VP2_ROOT/vp2/models/act_lam_remote.py"
cmp -s "$ACT_LAM_ROOT/third_party/vp2/overlay/vp2/scripts/configs/model/act_lam_remote.yaml" \
  "$ACT_LAM_VP2_ROOT/vp2/scripts/configs/model/act_lam_remote.yaml"
git -C "$ACT_LAM_VP2_ROOT" apply --reverse --check \
  "$ACT_LAM_ROOT/third_party/vp2/patches/0001-vp2-runtime-paths.patch"
```

All three checks must succeed before a benchmark. If the official VP2
checkout is updated, do not edit its untracked overlay in place and continue:
update the pinned commit or patch in this bundle, run the setup script on a
clean checkout, and repeat both environment smoke tests.

## Pinned version

The current validated integration uses:

```text
VP2:       b0eb69dc3e2a5dc45993e1b3aecb731922ac48b3
RoboSuite: 163e4d42866ecbb42c439fe0be4d5d52bb8320a1
VP2 env:   Python 3.7.9 / PyTorch 1.10.1 / Hydra 1.1.2
ACT-LAM model: Python 3.10 lam environment
```

The setup script rejects a different VP2 commit by default. For temporary
development only, `VP2_ALLOW_UNPINNED=1` can bypass that check; such a run
must not be treated as the reproducible benchmark configuration.

## New server setup

First prepare the two external repositories and their environments. Then set
paths for the new server:

```bash
export ACT_LAM_ROOT=/path/to/ACT-LAM
export ACT_LAM_EXTERNAL_ROOT=/mounted/LAM/external
export ACT_LAM_VP2_ROOT="$ACT_LAM_EXTERNAL_ROOT/vp2"
export ACT_LAM_VP2_ROBOSUITE_ROOT="$ACT_LAM_EXTERNAL_ROOT/robosuite-vp2"
export VP2_PYTHON=/path/to/conda/envs/vp2/bin/python
export ACT_LAM_PYTHON=/path/to/conda/envs/lam/bin/python
export ACT_LAM_TMP_ROOT=/mounted/LAM/tmp
export ACT_LAM_VP2_EXPERIMENT_ROOT=/mounted/LAM/experiments/VP2
```

Apply the ACT-LAM integration:

```bash
bash "$ACT_LAM_ROOT/third_party/vp2/setup_vp2_integration.sh"
```

The script checks the pinned VP2 commit, applies the runtime patch only once,
and refuses to overwrite a different existing plugin/config file. It is safe
to run again after a failed setup.

Verify the external packages before a benchmark:

```bash
"$VP2_PYTHON" -c 'import vp2, hydra, mujoco_py; print(vp2.__file__)'
"$ACT_LAM_PYTHON" -c 'import act_lam, torch; print(act_lam.__file__, torch.__version__)'
```

## Official benchmark entrypoint

Run the official command from the external VP2 checkout. The ACT-LAM checkpoint
is passed through the VP2 plugin. ACT-LAM does not provide a replacement benchmark
runner; use the external official entrypoint for any formal success-rate result.

```bash
cd "$ACT_LAM_VP2_ROOT"
export PYTHONPATH="$ACT_LAM_VP2_ROOT:$ACT_LAM_ROOT:${PYTHONPATH:-}"
export ACT_LAM_ROOT ACT_LAM_PYTHON ACT_LAM_TMP_ROOT ACT_LAM_VP2_EXPERIMENT_ROOT
export ACT_LAM_VP2_ROOT ACT_LAM_VP2_ROBOSUITE_ROOT

"$VP2_PYTHON" -m vp2.scripts.run_control \
  model=act_lam_remote \
  model.checkpoint=/path/to/adapted_lam_checkpoint_best.pt \
  model.python="$ACT_LAM_PYTHON" \
  model.code_root="$ACT_LAM_ROOT" \
  model.device=cuda:0 \
  model.precision=fp32 \
  model.model_batch_size=8 \
  seed=0 num_trajectories=100 max_traj_length=15 \
  n_context=2 planning_horizon=10 \
  agent.optimizer.num_samples=200 \
  agent.replan_interval=1 \
  agent.optimizer.gamma=0.05 \
  env=robosuite \
  env.goals_dataset=/path/to/robosuite_benchmark_tasks/combined/rendered_256.hdf5
```

For RoboDesk, use `env=robodesk`, the task-specific goals file, and a
checkpoint trained with the matching 5D action adapter. Do not reuse the
RoboSuite 4D adapter checkpoint.

## Updating the integration

When changing the official VP2 commit:

1. Check out the new commit in the external VP2 directory.
2. Reapply or regenerate the runtime patch.
3. Update `version.yaml` and this README.
4. Run the setup script on a clean checkout.
5. Run the official `run_control.py --help` and a one-trajectory smoke test.
6. Record the VP2, RoboSuite, ACT-LAM, environment, checkpoint, and goals versions
   with the resulting benchmark.

Do not update the VP2 commit by editing files in place without updating this
bundle.
