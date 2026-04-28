cmake_minimum_required(VERSION 3.10)
project(vins_initializer_module CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(OpenCV REQUIRED)

add_library(vins_initializer STATIC
  src/vins_initializer.cpp
  src/initial/initial_sfm.cpp
  src/initial/solve_5pts.cpp
  src/feature_manager.cpp
  src/parameters.cpp
)

target_include_directories(vins_initializer PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
  ${CERES_INCLUDE_DIRS}
)

target_link_libraries(vins_initializer PUBLIC
  ${OpenCV_LIBS}
  ${CERES_LIBRARIES}
)

add_executable(visual_init_example examples/visual_init_example.cpp)
target_link_libraries(visual_init_example PRIVATE vins_initializer)
set_target_properties(visual_init_example PROPERTIES CXX_STANDARD 17)

add_executable(image_seq_to_pointcloud examples/image_seq_to_pointcloud.cpp)
target_link_libraries(image_seq_to_pointcloud PRIVATE vins_initializer)
set_target_properties(image_seq_to_pointcloud PROPERTIES CXX_STANDARD 17)
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
  target_link_libraries(image_seq_to_pointcloud PRIVATE stdc++fs)
endif()

# ./build/image_seq_to_pointcloud examples/demo_config.yaml <图像目录> out.ply
