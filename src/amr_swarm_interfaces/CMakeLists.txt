cmake_minimum_required(VERSION 3.10)
project(amr_swarm_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GridInfo.msg"
  "msg/Epoch.msg"
  "msg/Plan.msg"
  "msg/PlanArray.msg"
  "msg/RobotState.msg"
  "msg/Order.msg"
  "msg/OrderArray.msg"
  "msg/OrderEvent.msg"
  "msg/TptsToken.msg"
  "msg/CbbaBids.msg"
  "srv/SpawnOrder.srv"
  "srv/Pickup.srv"
  "srv/Release.srv"
  "srv/ClaimOrder.srv"
  "srv/RobotCommand.srv"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
