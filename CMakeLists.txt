cmake_minimum_required(VERSION 3.20)
project(ringlink CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -DRINGLINK_SANITIZE=address,undefined  or  =thread
set(RINGLINK_SANITIZE "" CACHE STRING "Sanitizers to build with")
if(RINGLINK_SANITIZE)
  add_compile_options(-fsanitize=${RINGLINK_SANITIZE} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${RINGLINK_SANITIZE})
endif()

find_package(Threads REQUIRED)

add_library(ringlink src/transport.cpp src/comm.cpp)
target_include_directories(ringlink PUBLIC include)
target_compile_options(ringlink PRIVATE -Wall -Wextra -Werror)
target_link_libraries(ringlink PUBLIC Threads::Threads)

add_executable(ringlink_pingpong bench/pingpong.cpp)
target_link_libraries(ringlink_pingpong ringlink)

add_executable(ringlink_collective bench/collective.cpp)
target_link_libraries(ringlink_collective ringlink)

add_executable(ringlink_fault_probe bench/fault_probe.cpp)
target_link_libraries(ringlink_fault_probe ringlink)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  add_executable(ringlink_tests tests/test_transport.cpp tests/test_comm.cpp)
  target_link_libraries(ringlink_tests ringlink GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(ringlink_tests DISCOVERY_MODE PRE_TEST)
endif()
