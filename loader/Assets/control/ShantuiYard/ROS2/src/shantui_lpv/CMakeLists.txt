cmake_minimum_required(VERSION 3.16)
project(shantui_lpv)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Package the same solver used by the paper demo without a Unity runtime dependency.
set(LPV_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../LPV_MPC/Python" CACHE PATH
    "LPV_MPC Python source directory")
set(pkg "${CMAKE_CURRENT_BINARY_DIR}/generated/${PROJECT_NAME}")
configure_file("${PROJECT_NAME}/__init__.py" "${pkg}/__init__.py" COPYONLY)
configure_file("${LPV_SOURCE}/model.py" "${pkg}/model.py" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LPV_SOURCE}/tracking.py")
file(READ "${LPV_SOURCE}/tracking.py" tracker)
string(REPLACE "from model import " "from .model import " tracker "${tracker}")
file(WRITE "${pkg}/tracking.py" "${tracker}")
ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR "${pkg}")
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(lpv_test test/test_tracker.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/generated)
endif()
ament_package()
