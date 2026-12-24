# TactileGrasp: Slip Detection with Vision and Touch

Code from my MSc thesis, *Visuo-Tactile Perception of Object Slippage in In-Hand Manipulation Tasks*. A simulated Franka Emika FR3 arm picks up an object while a camera and two tactile sensors on the fingertips record every step. The question is what touch adds when the gripper hides the object from the camera.

| | |
|---|---|
| Author | Hussein Loubani |
| Degree | MSc in Computer Vision and Robotics, University of Burgundy, 2023 |
| Laboratory | ImViA (ViBot), Le Creusot |
| Supervisor | Prof. Carlos Mateo |
| Simulation | PyBullet with TACTO for the tactile sensors |
| Robots | Franka Emika FR3, with the Sawyer model included |

Read more in the [thesis (PDF)](https://drive.google.com/file/d/1h1Y3Q_jqvrntvjmY15lEgwCcJQauIc4q/view) and the [defense slides](https://drive.google.com/file/d/1SK8LHNccpnAiSW347AObS7zJ05AEb9ur/view?usp=sharing).

---

## Why vision and touch

Most methods estimate the position of an object from images. During manipulation the fingers cover the object, so the camera sees part of it or nothing at all. In the frames evaluated for the thesis, the object was fully visible in 24.3%, partially visible in 43.5% and not visible in 32.2%. Tactile sensors keep measuring the contact when the camera can't see it, and that contact also carries the first signs of slip.

## What the project does

1. Builds a complete FR3 model with its gripper and two tactile sensors for PyBullet.
2. Runs pick-and-place in simulation with random object positions, robot positions and grip forces.
3. Records synchronized color, depth and mask images, tactile images from both fingers, contact forces, object pose and gripper pose.
4. Labels each grasp as success or failure from the height the object reaches.
5. Trains networks on vision, touch and both together.

## Models

- The thesis estimates the object pose over time with ResNet-18 encoders followed by LSTM or GRU layers, so the network can use earlier frames when the object is hidden.
- `train.py` in this repository is the grasp stability baseline from TACTO: one ResNet-18 per input, joined before three fully connected layers that predict a stable or unstable grasp. The recurrent models of the thesis are not in this repository.

## Results

Fusing touch and vision over time cuts the position error by more than half compared with touch alone. These are the results on random objects in simulation, from the defense slides:

| Model | Pose error |
|---|---|
| **Touch and vision, LSTM** | **5.35 ± 1.2 mm** |
| Touch and vision, GRU | 5.75 ± 0.15 mm |
| Touch only, ResNet-18 | 11.75 ± 0.15 mm |

All the numbers on this page come from simulation. The thesis names a test on the real arm as the next step, and the work was then moved to a real Franka Emika FR3 arm during the internship.

## Repository structure

| File or folder | Content |
|---|---|
| `obj_pose_data_collection.py` | Runs the pick-and-place simulation and saves all sensor data |
| `robot.py` | Controls the FR3 arm and its gripper |
| `train.py` | Trains the grasp stability network with 5-fold cross-validation |
| `draw.py` | Plots accuracy by input and by number of samples |
| `config.yaml` | Simulation settings: display, device and number of grasps |
| `setup/` | Robot descriptions and meshes for the FR3, the Sawyer and the WSG50 gripper |

## How to run

```bash
git clone https://github.com/husein-loubani/franka-pose-estimation.git
cd franka-pose-estimation
pip install numpy scipy matplotlib opencv-python pyyaml pybullet deepdish torch torchvision scipyplot
```

Install [TACTO](https://github.com/facebookresearch/tacto) and pybulletX by following the TACTO instructions.

Before the first run:

- Set the paths to `config.yaml` and `fr3.urdf` in `obj_pose_data_collection.py`, which point to the machine used for the thesis.
- Add an object to `setup/objects/`. The script loads the YCB banana, which is not included here.

Collect data:

```bash
python obj_pose_data_collection.py
```

Each grasp is saved as a sequence of HDF5 files in `data/pose_estimation/`.

Train and plot:

```bash
python train.py -N 10
python draw.py
```

`train.py` needs a CUDA GPU. It reads `data/grasp/` in the TACTO format, with 100 samples per file, and writes its logs to `logs/grasp/`.

## Credits

- `train.py` and `draw.py` come from the grasp stability experiment of [TACTO](https://github.com/facebookresearch/tacto) (Facebook Research, MIT license). `robot.py` and `obj_pose_data_collection.py` extend its code to the FR3 arm, object masks, object poses and full grasp sequences.
- The architecture of the recurrent models follows C. Taglione (2023), as cited in the slides.
- The FR3 description comes from the Franka Emika ROS packages.
- The work was done at the University of Burgundy with access to the RoboFab platform. I thank Prof. Carlos Mateo and my colleagues for their support.

## License

[MIT License](LICENSE). Files from other projects keep their own licenses.
