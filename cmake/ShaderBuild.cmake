# ── Slang → SPIR-V compilation at build time ──────────────────────────

# The Slang install prefix (SLANG_ROOT) wins; PATH is the fallback, so a machine
# without /opt can point -DSLANG_ROOT= anywhere and still compile shaders.
find_program(SLANGC_EXECUTABLE slangc
    HINTS "${SLANG_ROOT}/bin"
)

if(NOT SLANGC_EXECUTABLE)
    message(FATAL_ERROR
        "slangc not found.\n"
        "Looked in ${SLANG_ROOT}/bin (SLANG_ROOT) and in PATH.\n"
        "Install shader-slang-bin or set SLANG_ROOT to the install prefix."
    )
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
