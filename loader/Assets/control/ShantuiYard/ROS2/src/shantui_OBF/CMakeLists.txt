cmake_minimum_required(VERSION 3.16)
project(shantui_obf)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS
  scripts/collect_dataset.py
  scripts/train_world_model.py
  scripts/train_policy.py
  scripts/obf_node.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(unit test)
endif()

ament_package()
