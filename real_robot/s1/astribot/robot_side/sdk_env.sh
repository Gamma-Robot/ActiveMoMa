# Source after env.sh to use the shared Astribot SDK copy in ~/Documents read-only.
# Its own env.sh rewrites config/fastdds_whitelist_192.xml inside that shared directory, so the same
# variables are set here instead and the already generated profile is referenced.
SDK=/home/astribot/Documents/astribot_sdk_aarch64
source "$SDK/third_party/software/setup.bash"
source "$SDK/astribot_msgs/share/astribot_msgs/local_setup.bash"
export PYTHONPATH="$SDK/third_party/astribot_ros_middleware_py:$SDK:$PYTHONPATH"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$SDK/astribot_sdk/core/common/robotics_library_py:$SDK/astribot_sdk/core/common/whole_body_control/third_party:$SDK/third_party/drake/lib:$SDK/third_party/third_pkg"
export ASTRIBOT_SDK_ROOT="$SDK" ROBOT_TYPE=S1 ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$SDK/config/fastdds_whitelist_192.xml"
