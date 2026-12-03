# Agent skills: lessons the policy reads

The library the student reads at the start of every S1 run (after the task line in its first message;
activemoma/envs/tasks/astribot/astribot_moma.py). Modelled on uni-robot-agent's skill library:

- The tools only carry out what the policy asks, report what they saw and did, and refuse unsafe motion. What the
  policy should do with a report is a lesson here, not a rule in the tools.
- `general/`: methods for any table-top rearrangement with these eight tools; no robot, scene or task in them.
- `astribot_s1/`: what this robot and its tools can and cannot do (camera, reach, how place picks its release point).
- No task solutions, coordinates or object identities. Each file says what it rests on (Evidence); only its
  Guidance part is shown to the policy, so keep that short and plain: the policy is an 8B model.

Maintenance: lessons are added or changed between runs, from that run's logs, and committed (git) after the operator has read
them; nothing changes during a run. A run's first model call in trial/model_calls/call_00.json holds the text it read.
ASTRIBOT_AGENT_SKILLS=off runs without them (for comparisons).
