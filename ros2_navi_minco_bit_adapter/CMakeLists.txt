cmake_minimum_required(VERSION 3.16)
project(sentry_eoh_heuristics LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake QUIET)
find_package(rclcpp QUIET)
find_package(geometry_msgs QUIET)
find_package(nav_msgs QUIET)
find_package(std_msgs QUIET)

add_library(${PROJECT_NAME}_headers INTERFACE)
target_include_directories(${PROJECT_NAME}_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

if(ament_cmake_FOUND AND rclcpp_FOUND)
  add_executable(standalone_nav_supervisor_node
    src/standalone_nav_supervisor_node.cpp
  )
  target_link_libraries(standalone_nav_supervisor_node
    ${PROJECT_NAME}_headers
  )
  ament_target_dependencies(standalone_nav_supervisor_node
    rclcpp
    geometry_msgs
    nav_msgs
    std_msgs
  )

  install(TARGETS standalone_nav_supervisor_node
    DESTINATION lib/${PROJECT_NAME}
  )
  install(DIRECTORY include/
    DESTINATION include
  )
  install(DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config
  )
  ament_export_include_directories(include)
  ament_package()
endif()
