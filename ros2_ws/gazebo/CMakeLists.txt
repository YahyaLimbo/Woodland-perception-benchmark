cmake_minimum_required(VERSION 3.8)
project(mini_bot_pkg)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch rviz config worlds training
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/data_collector.py
  scripts/dataset_converter.py
  scripts/inference_node.py
  scripts/auto_navigator.py
  scripts/dataset_cleaner.py
  scripts/semantic_node.py
  scripts/coarse_semantic_node.py
  scripts/coarse_inference_node.py
  scripts/real2sim_metrics_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
