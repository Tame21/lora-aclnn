# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.19)
project(lora_aclnn LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ASC reads the target and vendor during configuration.
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Ascend processor series")
if(NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend910b")
    message(FATAL_ERROR "The LoRA kernels support only ASCEND_COMPUTE_UNIT=ascend910b")
endif()
set(vendor_name lora_aclnn)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
find_package(ASC REQUIRED CONFIG HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
)
message(STATUS "CANN toolkit: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "Host C++ compiler: ${CMAKE_CXX_COMPILER}")
if(NOT COMMAND npu_op_code_gen)
    message(FATAL_ERROR "ASC at ${ASC_DIR} does not provide npu_op_code_gen. Source the CANN 9.2 toolkit set_env.sh.")
endif()

set(LORA_PACKAGE_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Output directory for the LoRA .run package")
npu_op_package(${vendor_name} TYPE RUN CONFIG
    ENABLE_SOURCE_PACKAGE True
    ENABLE_BINARY_PACKAGE True
    INSTALL_PATH "${LORA_PACKAGE_DIR}/"
)

set(ops_dir "${CMAKE_CURRENT_SOURCE_DIR}/ops")
macro(lora_op name type)
    list(APPEND op_names "${name}")
    list(APPEND op_types "${type}")
endmacro()
lora_op(bgmv_shrink BgmvShrink)
lora_op(bgmv_expand BgmvExpand)
lora_op(sgmv_shrink SgmvShrink)
lora_op(sgmv_expand SgmvExpand)
lora_op(lora_shrink_fused LoraShrinkFused)
lora_op(lora_expand_fused LoraExpandFused)
lora_op(add_lora_swiglu_quant AddLoraSwigluQuant)
lora_op(combined_lora_idx_finalize CombinedLoraIdxFinalize)

foreach(op IN LISTS op_names)
    set(host "${ops_dir}/${op}/op_host")
    list(APPEND op_definitions "${host}/${op}_def.cpp")
    list(APPEND host_sources
        "${host}/${op}_infershape.cpp"
        "${host}/${op}_tiling.cpp"
    )
endforeach()
list(APPEND host_sources ${op_definitions})

# OpBuild loads this temporary library with RTLD_NOW. Keep runtime registrations
# and their dependencies in the GRAPH and TILING targets below.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${op_definitions})
set(codegen_jobs 4)
if("$ENV{CMAKE_BUILD_PARALLEL_LEVEL}" MATCHES "^[1-9][0-9]*$")
    set(codegen_jobs "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
endif()
npu_op_code_gen(SRC ${op_definitions}
    PACKAGE ${vendor_name}
    OUT_DIR "${ASCEND_AUTOGEN_PATH}"
    COMPILE_OPTIONS -std=c++17
    JOBS ${codegen_jobs}
)
file(GLOB aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc"
                        "${ASCEND_AUTOGEN_PATH}/group_proto/*.cc"
                        "${ASCEND_AUTOGEN_PATH}/group_op_proto/*.cc")
file(GLOB fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
if(NOT aclnn_sources OR NOT proto_sources)
    message(FATAL_ERROR "Missing generated ACLNN or graph sources in ${ASCEND_AUTOGEN_PATH}")
endif()
set_source_files_properties(${aclnn_sources} ${proto_sources} ${fallback_sources} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${aclnn_sources})
npu_op_library(cust_op_proto GRAPH ${host_sources} ${proto_sources})
npu_op_library(cust_optiling TILING ${host_sources} ${fallback_sources})
foreach(lib IN ITEMS cust_opapi cust_op_proto cust_optiling)
    target_compile_options(${lib} PRIVATE -fvisibility=hidden)
endforeach()
npu_op_package_add(${vendor_name} LIBRARY cust_opapi cust_op_proto cust_optiling)

# Stage self-contained op_kernel directories for both binary and source
# packages. The GMV kernels share arithmetic without cross-op includes in OPP.
set(kernel_src "${CMAKE_CURRENT_BINARY_DIR}/kernel_src")
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --cce-auto-sync=on -Wno-deprecated-declarations)
foreach(op type IN ZIP_LISTS op_names op_types)
    set(dir "${op}/op_kernel")
    foreach(src IN ITEMS "${op}.cpp" "${op}_tiling.h")
        configure_file("${ops_dir}/${dir}/${src}" "${kernel_src}/${dir}/${src}" COPYONLY)
    endforeach()
    if(op MATCHES "^[bs]gmv_(shrink|expand)$")
        foreach(header IN ITEMS gmv_routing.h "gmv_${CMAKE_MATCH_1}.h")
            configure_file("${ops_dir}/gmv/${header}" "${kernel_src}/${dir}/${header}" COPYONLY)
        endforeach()
    endif()
    npu_op_kernel_sources(ascendc_kernels OP_TYPE ${type}
        KERNEL_DIR "${dir}" KERNEL_FILE "${op}.cpp")
endforeach()
npu_op_kernel_library(ascendc_kernels SRC_BASE "${kernel_src}/" TILING_LIBRARY cust_optiling)
npu_op_package_add(${vendor_name} LIBRARY ascendc_kernels)
