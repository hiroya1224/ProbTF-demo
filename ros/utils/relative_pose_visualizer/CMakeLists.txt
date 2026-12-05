cmake_minimum_required(VERSION 3.0.2)
project(relative_pose_visualizer)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS nodes/relative_pose_visualizer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES README.md DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
