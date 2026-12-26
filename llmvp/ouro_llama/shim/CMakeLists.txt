# ouro_llama shim: built against one llama.cpp tree that is already configured and built.
#
#   cmake -S llmvp/ouro_llama/shim -B <out> -DLLAMA_SRC=<tree> -DLLAMA_BUILD_DIR=<tree build dir> \
#         -DOURO_TREE_DESC=<git describe> -DOURO_TREE_COMMIT=<sha>
#   cmake --build <out>
#
# llmvp/ouro_llama/build_bundle.py (llmvp.py --build-bundle) drives this. What the tree can do is found here, from its headers, and handed to
# the adapter as OURO_HAVE_* definitions (functions, enum values, headers); struct fields are detected in the source
# itself (C++20 requires-expressions).

cmake_minimum_required(VERSION 3.20)
project(ouro_llama CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if (NOT LLAMA_SRC OR NOT LLAMA_BUILD_DIR)
    message(FATAL_ERROR "set LLAMA_SRC (the llama.cpp tree) and LLAMA_BUILD_DIR (its build directory)")
endif()
set(OURO_TREE_DESC "unknown" CACHE STRING "the tree's git describe")
set(OURO_TREE_COMMIT "unknown" CACHE STRING "the tree's commit")

set(LLAMA_H "${LLAMA_SRC}/include/llama.h")
set(LLAMA_EXT_H "${LLAMA_SRC}/src/llama-ext.h")
if (NOT EXISTS "${LLAMA_H}")
    message(FATAL_ERROR "no include/llama.h under ${LLAMA_SRC}")
endif()
file(READ "${LLAMA_H}" HDR)
set(HAVE_EXT 0)
if (EXISTS "${LLAMA_EXT_H}")
    set(HAVE_EXT 1)
    file(READ "${LLAMA_EXT_H}" EXT_HDR)
    string(APPEND HDR "\n${EXT_HDR}")
endif()

set(OURO_DEFS "OURO_HAVE_LLAMA_EXT=${HAVE_EXT}")

# a declaration "<type> name (" anywhere in llama.h / llama-ext.h
function(ouro_have_fn NAME)
    string(REGEX MATCH "[ *]${NAME}[ \t]*\\(" hit "${HDR}")
    if (hit)
        list(APPEND OURO_DEFS "OURO_HAVE_FN_${NAME}=1")
    else()
        list(APPEND OURO_DEFS "OURO_HAVE_FN_${NAME}=0")
    endif()
    set(OURO_DEFS "${OURO_DEFS}" PARENT_SCOPE)
endfunction()

function(ouro_have_token VAR TOKEN)
    string(FIND "${HDR}" "${TOKEN}" pos)
    if (pos GREATER -1)
        list(APPEND OURO_DEFS "${VAR}=1")
    else()
        list(APPEND OURO_DEFS "${VAR}=0")
    endif()
    set(OURO_DEFS "${OURO_DEFS}" PARENT_SCOPE)
endfunction()

ouro_have_token(OURO_HAVE_MEMORY_API    "llama_memory_seq_rm")
ouro_have_token(OURO_HAVE_SAMPLER_API   "llama_sampler_chain_init")
ouro_have_token(OURO_HAVE_STATE_SEQ_EXT "llama_state_seq_get_size_ext")
ouro_have_token(OURO_HAVE_SPLIT_TENSOR  "LLAMA_SPLIT_MODE_TENSOR")
# decodes through llama_batch_ext + llama_process where the tree has both (upstream deprecated llama_batch for them)
string(REGEX MATCH "[ *]llama_process[ \t]*\\(" have_process "${HDR}")
string(FIND "${HDR}" "llama_batch_ext_init" have_ext_init)
if (have_process AND have_ext_init GREATER -1)
    list(APPEND OURO_DEFS "OURO_HAVE_PROCESS=1")
else()
    list(APPEND OURO_DEFS "OURO_HAVE_PROCESS=0")
endif()

foreach(fn
        llama_model_n_embd_inp llama_model_n_embd_out llama_model_n_layer_nextn llama_model_n_swa
        llama_model_n_cls_out llama_model_n_expert llama_model_is_hybrid llama_model_is_diffusion
        llama_model_dflash_selector_top_k
        llama_vocab_get_add_sep llama_vocab_mask llama_model_target_layer_ids llama_set_embeddings_nextn
        llama_get_embeddings_nextn_ith llama_get_embeddings_layer_inp llama_n_ctx_seq llama_n_rs_seq
        llama_sampler_init_temp_ext llama_sampler_init_xtc llama_sampler_init_top_n_sigma
        llama_sampler_init_grammar_lazy_patterns llama_sampler_init_dry llama_sampler_init_infill
        llama_sampler_init_adaptive_p llama_memory_update llama_memory_seq_cp_tail_ok
        llama_moe_split_report llama_moe_split_follow_start
        llama_moe_stream_set_lean llama_moe_stream_counters llama_moe_stream_option)
    ouro_have_fn(${fn})
endforeach()

# libmtmd (tools/mtmd, or examples/mtmd in older trees and in ik_llama.cpp)
set(MTMD_DIR "")
foreach(d tools/mtmd examples/mtmd)
    if (NOT MTMD_DIR AND EXISTS "${LLAMA_SRC}/${d}/mtmd.h" AND EXISTS "${LLAMA_SRC}/${d}/mtmd-helper.h")
        set(MTMD_DIR "${LLAMA_SRC}/${d}")
    endif()
endforeach()
find_library(LIB_MTMD NAMES mtmd PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/tools/mtmd" NO_DEFAULT_PATH)
if (MTMD_DIR AND LIB_MTMD)
    list(APPEND OURO_DEFS "OURO_HAVE_MTMD=1")
    file(READ "${MTMD_DIR}/mtmd-helper.h" MTMD_HELPER_H)
    string(FIND "${MTMD_HELPER_H}" "mtmd_helper_bitmap_wrapper" pos)
    if (pos GREATER -1)
        list(APPEND OURO_DEFS "OURO_HAVE_MTMD_BITMAP_WRAPPER=1")
    else()
        list(APPEND OURO_DEFS "OURO_HAVE_MTMD_BITMAP_WRAPPER=0")
    endif()
    string(FIND "${MTMD_HELPER_H}" "mtmd_helper_post_decode_callback" pos)
    if (pos GREATER -1)
        list(APPEND OURO_DEFS "OURO_HAVE_MTMD_DECODE_CB=1")
    else()
        list(APPEND OURO_DEFS "OURO_HAVE_MTMD_DECODE_CB=0")
    endif()
else()
    list(APPEND OURO_DEFS "OURO_HAVE_MTMD=0")
    set(LIB_MTMD "")
endif()

list(APPEND OURO_DEFS "OURO_TREE_DESC=\"${OURO_TREE_DESC}\"" "OURO_TREE_COMMIT=\"${OURO_TREE_COMMIT}\"")
message(STATUS "ouro_llama against ${LLAMA_SRC} (${OURO_TREE_DESC}): ${OURO_DEFS}")

# the tree's shared libraries (a llama.cpp build puts them in bin/)
find_library(LIB_LLAMA NAMES llama PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/src" NO_DEFAULT_PATH REQUIRED)
find_library(LIB_GGML NAMES ggml PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH REQUIRED)
find_library(LIB_GGML_BASE NAMES ggml-base PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH REQUIRED)

add_library(ouro_llama SHARED ouro_llama.cpp)
target_include_directories(ouro_llama PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include" "${LLAMA_SRC}/src" ${MTMD_DIR})
target_compile_definitions(ouro_llama PRIVATE ${OURO_DEFS})
target_compile_options(ouro_llama PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ouro_llama PRIVATE "${LIB_LLAMA}" "${LIB_GGML}" "${LIB_GGML_BASE}" ${LIB_MTMD} ${CMAKE_DL_LIBS})
# a bundle keeps the shim beside the tree's libraries
if (APPLE)
    set_target_properties(ouro_llama PROPERTIES BUILD_RPATH "@loader_path" INSTALL_RPATH "@loader_path"
        BUILD_WITH_INSTALL_RPATH ON MACOSX_RPATH ON)
else()
    set_target_properties(ouro_llama PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN" BUILD_WITH_INSTALL_RPATH ON)
endif()
