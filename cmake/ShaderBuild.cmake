# ── Slang → SPIR-V compilation at build time ──────────────────────────

find_program(SLANGC_EXECUTABLE slangc
    PATHS /opt/shader-slang-bin/bin
    NO_DEFAULT_PATH
)

if(NOT SLANGC_EXECUTABLE)
    message(FATAL_ERROR "slangc not found at /opt/shader-slang-bin/bin/slangc")
endif()

function(add_slang_shader TARGET_NAME SHADER_SOURCE ENTRY_POINT)
    set(SPV_OUTPUT "${CMAKE_BINARY_DIR}/shaders/${TARGET_NAME}.spv")

    get_filename_component(SHADER_DIR "${SHADER_SOURCE}" DIRECTORY)
    get_filename_component(SHADER_DIR "${SHADER_DIR}" ABSOLUTE)

    add_custom_command(
        OUTPUT ${SPV_OUTPUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shaders"
        COMMAND ${SLANGC_EXECUTABLE}
            "${CMAKE_SOURCE_DIR}/${SHADER_SOURCE}"
            -entry ${ENTRY_POINT}
            -target spirv
            -o ${SPV_OUTPUT}
        MAIN_DEPENDENCY "${CMAKE_SOURCE_DIR}/${SHADER_SOURCE}"
        COMMENT "Compiling Slang shader: ${SHADER_SOURCE} -> ${TARGET_NAME}.spv"
        VERBATIM
    )

    # Set output variable in parent scope
    set(${TARGET_NAME}_SPV ${SPV_OUTPUT} PARENT_SCOPE)
endfunction()
