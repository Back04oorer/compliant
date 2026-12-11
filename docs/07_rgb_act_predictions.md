# RGB ACT predictions without robot movement

This is a predictions-only diagnostic adapter for the current three-camera,
bimanual Piper RGB ACT contract: state28 and action14. It has no actuator
publisher, robot service client, CAN access, mux switching, or execution flag.
It does not start arm drivers, cameras, recording, or training.

Choose `m` in the project menu to run an existing PiPER checkpoint on a saved
observation NPZ. The NERO driver and MoveIt use the [ROS 2 startup commands](01_startup.md).

Both processes now run inside `piper-control`, with ROS Python 3.8 isolated from
`/opt/piper-inference/bin/python` (Python 3.11). See [Docker inference setup](09_docker_inference.md).

- `scripts/rgb_act_ros_observer.py`: ROS subscribers and a loopback-only HTTP server.
- `scripts/predict_rgb_act.py`: standard LeRobot ACT checkpoint loading and predictions.

Prediction defaults are CUDA, one PyTorch CPU thread, 1 prediction/second, and 10
predictions. These are diagnostic settings, not a robot control rate. Use
`--device cpu` for CPU inference. A checkpoint must already have
finished saving; this adapter does not create or reload checkpoints.

## Offline check first

The checkpoint argument is its `pretrained_model` directory, containing
`config.json`, `model.safetensors`, `policy_preprocessor.json`,
`policy_postprocessor.json`, and their referenced processor state files.
Saved normalization, image resizing, and action denormalization are restored.
For the current materialized 256px dataset, the adapter also reads
`resize_provenance.json` from the dataset root in `train_config.json` and
applies its area resize before the saved processor. Preserve this provenance
when moving the checkpoint/dataset. Repository-relative `data/` paths are relocated
using the original `output_dir` in `train_config.json`, so host paths work with
the `/opt/piper/data` mount. Missing referenced datasets fail explicitly.
Without a provenance file, only the saved checkpoint preprocessing applies.

An offline observation NPZ contains these arrays, without a batch dimension:

- `observation.state`: float32 `[28]`, in physical/raw units before normalization.
- `observation.image`: uint8 RGB `[H,W,3]` (Top).
- `observation.left_wrist_image`: uint8 RGB `[H,W,3]`.
- `observation.right_wrist_image`: uint8 RGB `[H,W,3]`.

For example, inside the container, from `/opt/piper`:

```bash
env -u PYTHONPATH -u PYTHONHOME /opt/piper-inference/bin/python scripts/predict_rgb_act.py \
  --checkpoint outputs/experiment1_rgb_25_256_rgb_act_bf16/checkpoints/080000/pretrained_model \
  --observation-npz outputs/diagnostics/rgb_act_prediction_verification_20261021/recorded_observation.npz \
  --output-dir outputs/predictions/rgb_act_offline_080000
```

The example NPZ is an ignored local verification artifact, not a bundled
dataset. To create your own from a converted dataset, use the training Python:

```python
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("experiment1_rgb_25", root="data/lerobot/experiment1_rgb_25",
                         video_backend="torchcodec")
sample = dataset[1000]
observation = {"observation.state": sample["observation.state"].numpy()}
for key in ("observation.image", "observation.left_wrist_image", "observation.right_wrist_image"):
    observation[key] = (sample[key].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
np.savez_compressed("observation.npz", **observation)
```

## Inspect results

Each new output directory contains:

- `contract.json`: checkpoint, device, image/state/action shapes, ordered names,
  and any dataset area-resize step.
- `prediction_000000.npy`, etc.: finite, denormalized float32 `[50,14]` action
  chunks for the current model. Action order is left joint1..joint6/gripper,
  then right joint1..joint6/gripper; units follow the recorded action labels.
- `predictions.jsonl`: observation timestamps, input state, observation/prediction time,
  first predicted action, and first-action differences from measured positions.

State order is left position7 + left raw effort7 + right position7 + right
raw effort7, exactly matching the RGB converter. The API and offline checks
do not clip or hide anomalous predictions. Predicted chunks are saved to disk
only: they are not certified safe commands, and this adapter is not a robot
execution or safety controller.
