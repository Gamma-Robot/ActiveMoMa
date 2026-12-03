# Deployment on an Astribot S1

The student runs on the robot with the same eight skills, documentation and prompt as in simulation; the skills act
through the robot's head camera, base and left arm.

| Path | What |
| --- | --- |
| `activemoma/integrations/astribot/` | the eight skills on the S1 (`skills.py`) and what they build on: the scene map, navigation, reach, arm planning, measured reports |
| `activemoma/envs/simulators/astribot_real.py` | the environment: a server that the robot-side client connects to |
| `activemoma/envs/tasks/astribot/` | the tasks of the real-robot runs |
| `activemoma/envs/` | the trial loop with what a real robot adds: a halted robot ends the trial, the arm returns to its start posture |
| `astribot/robot_side/` | on the robot's computer: the client between the vendor's SDK and the environment, the arm's kinematics, the check that nobody else uses the robot |
| `astribot/orin_perception/` | the perception servers on the robot's computer |
| `astribot/r1pro_skill_docs.txt` | the skills' documentation that the model reads, as in simulation |
| `env_configs/real/` | the tasks' configs |
| `scripts/` | serving the student and running a trial |

The rest of the package is the repository's `activemoma/`; `scripts/astribot_run_moma.sh` puts both on the Python path.
The vendor's SDK and URDF models are not included. With the URDF models in `astribot/robot_model/`, compute the arm's
reach map once with `python -m activemoma.integrations.astribot.reach`.

A trial: the student served on the workstation, the perception servers and the robot-side client on the robot's
computer, the links between them, then the run (the header of `scripts/astribot_run_moma.sh` lists the commands):

```bash
scripts/astribot_serve_5090.sh > serve.log 2>&1 &                          # the student
scripts/astribot_run_moma.sh env_configs/real/astribot_moma_two_cubes.yaml  # one trial
```
