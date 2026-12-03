# Source in bash on the Orin: vendor ROS 2 environment (variable-only subset) plus our venv.
# Do not source robot_env.sh / orin_robot_env.sh here: they rewrite fastdds_udp.xml and run sudo sysctl.
source /opt/astribot_ros/middle_ware/local_setup.bash
source /opt/astribot_ros/software/local_setup.bash
source /opt/astribot_ros/third_pkg/local_setup.bash
source /opt/astribot_ros/robot_system_ctrl/ros_env.sh
source /home/astribot/activemoma/venvs/activemoma-robot/bin/activate
