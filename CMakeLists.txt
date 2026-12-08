cmake_minimum_required(VERSION 3.16)
project(chiplet_tlm_perf_power LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_library(chiplet_core
    src/benchmark_loader.cc
    src/parallel_stage_simulator.cc
    src/power_model.cc
    src/dag_scheduler.cc
    src/interconnect_simulator.cc
)

target_include_directories(chiplet_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/include
)

target_link_libraries(chiplet_core
    PUBLIC
        Threads::Threads
)

add_executable(chiplet_sim
    src/chiplet_sim_main.cpp
)

target_link_libraries(chiplet_sim
    PRIVATE
        chiplet_core
)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_ready_time_scheduler tests/test_ready_time_scheduler.cc)
    target_link_libraries(test_ready_time_scheduler PRIVATE chiplet_core)
    add_test(NAME ready_time_scheduler COMMAND test_ready_time_scheduler)

    add_executable(test_dag_contracts tests/test_dag_contracts.cc)
    target_link_libraries(test_dag_contracts PRIVATE chiplet_core)
    add_test(NAME dag_contracts COMMAND test_dag_contracts)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    foreach(test_name stage_cache backend_failures network_timeline system_report)
        add_test(NAME ${test_name}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${test_name}.py)
    endforeach()
endif()
