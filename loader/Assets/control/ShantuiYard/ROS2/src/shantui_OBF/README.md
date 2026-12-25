# Shantui OBF

This package reproduces the world-model bucket-filling method from Eriksson et al., *Optimizing bucket-filling strategies for wheel loaders inside a dream environment*, Automation in Construction 168 (2024) 105804.

## Scope

The package has four separable parts.

1. `dataset.py` extracts Loading segments from the existing AGX Unity logs and resamples them to the paper's 15 ms interval.
2. `world_model.py` implements the one-layer 512-unit LSTM and three-component diagonal MDN. It predicts the next six Shantui signals and the terminal bucket mass.
3. `dream_env.py` primes the recurrent state with ten percent of an expert trajectory and provides the sparse terminal mass reward used by the paper.
4. `policy.py` and `obf_node.py` load the PPO policy and expose it as a ROS 2 Loading controller. The existing Mission continues to own approach, exit, weighing, navigation, and safety interlocks.

The paper uses hydraulic tilt and lift angles, cylinder forces, wheel speed, and rimpull torque. The Shantui prototype exposes electric-cylinder strokes and calibrated forces instead. The six-dimensional mapping is `curl`, `lift`, `curl_n`, mean lift-cylinder force, vehicle speed, and wheel speed. Actions remain three normalized values and are integrated through the current speed, lift, and curl command limits. No synthetic rimpull sensor is added.

The default `target_mass_kg` is `800 kg`, calibrated from the existing dry-sand Unity reports where one bucket is roughly `700–830 kg`. It is a configuration value and should be replaced with a measured full-bucket target before real-machine deployment.

## Build and collect simulation data

```bash
cd /home/zhaoshuai/workspace/loader/agx/loader/Assets/control/ShantuiYard/ROS2
bash build.sh
python3 -m pip install -r requirements-obf.txt
source .install/setup.bash
ros2 run shantui_obf collect_dataset.py \
  --output data/obf_expert.npz \
  ../Reports
```

The collector uses the public `coordination_run*.csv` Unity reports. New AGX runs can be added to the same directory before collection. The output contains one resampled trajectory per cycle, the reconstructed normalized actions, and the measured bucket mass label.

To collect physically simulated expert trajectories with controlled action
perturbations, leave the OBF model paths unset and put
`SHANTUI_OBF_ACTION_NOISE=0.05` in `ROS2/.env`. The yard controller then wraps
the existing admittance law with deterministic multiplicative noise while the
AGX vehicle and sand remain in the loop. `SHANTUI_OBF_ACTION_SEED` selects the
repeatable noise sequence.

## Train the world model and PPO policy

```bash
ros2 run shantui_obf train_world_model.py data/obf_expert.npz \
  --output models/obf_world.pt
ros2 run shantui_obf train_policy.py models/obf_world.pt data/obf_expert.npz \
  --output models/obf_policy
```

The PPO defaults follow the paper. The first Unity validation uses a shorter training budget and a single Loading episode. With a small simulation-only dataset, `--bc-epochs` provides an optional expert-action warm start before PPO. This is a bootstrap for the Shantui prototype, while the default `0` keeps the paper's random-policy initialization. A full paper-scale run can increase `--timesteps` after the model error and closed-loop behavior have been checked.

## Runtime boundary

The standalone node publishes `obf_command` for a Loading-only integration test. Production integration uses the existing `yard_controller` parameters `obf_world_model` and `obf_policy`, which inject `OBFLaw` into the `Scoop` factory. The current Mission remains the sole owner of phase transitions and safety checks. The policy output is always passed through the existing 100 Hz command limits.

For a local Unity run, place model paths in the ignored `ROS2/.env` file. Set `SHANTUI_OBF_WORLD=/absolute/path/obf_world.pt` and `SHANTUI_OBF_POLICY=/absolute/path/obf_policy.zip`. `sim.sh` loads this file before starting the ROS 2 bridge.
