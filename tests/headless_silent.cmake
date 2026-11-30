# Gate for card #51: a headless boot must be silent under the validation layer.
#
# "Silent" is defined by measurement (AGENTS.md): stderr has no line containing
# "VK[" (any level, warnings included) or "VUID". Running the real binary is the
# only way to catch a startup VUID — a duplicated pNext feature struct, a bad
# barrier stage mask and friends never show up in the CPU-only world tests.
#
# Invoked by ctest with -DARA_BINARY=$<TARGET_FILE:ara>.

if(NOT DEFINED ARA_BINARY)
    message(FATAL_ERROR "ARA_BINARY is not set")
endif()

execute_process(
    COMMAND "${ARA_BINARY}" --headless --frames 1
    RESULT_VARIABLE run_result
    OUTPUT_VARIABLE run_stdout
    ERROR_VARIABLE run_stderr
    TIMEOUT 120
)

if(NOT run_result EQUAL 0)
    message(FATAL_ERROR "ara --headless --frames 1 exited ${run_result}:\n${run_stderr}")
endif()

if(run_stderr MATCHES "VK\\[" OR run_stderr MATCHES "VUID")
    message(FATAL_ERROR "ara --headless --frames 1 logged a Vulkan validation message:\n${run_stderr}")
endif()
