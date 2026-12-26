if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_GENERATOR MATCHES "^Ninja( Multi-Config)?$")
    return()
endif()

function(audiocpp_check_showincludes)
    foreach(lang IN ITEMS C CXX)
        get_filename_component(compiler_name "${CMAKE_${lang}_COMPILER}" NAME)
        string(TOLOWER "${compiler_name}" compiler_name)
        if(NOT CMAKE_${lang}_COMPILER_ID STREQUAL "MSVC" OR NOT compiler_name STREQUAL "cl.exe")
            return()
        endif()
    endforeach()

    set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/audiocpp-showincludes")
    file(MAKE_DIRECTORY "${probe}")
    set(header "${probe}/audiocpp_probe.h")
    file(WRITE "${header}" "\n")
    file(WRITE "${probe}/includes.cpp" "#include <audiocpp_probe.h>\n")
    string(TOLOWER "${header}" search_header)

    # CMake may decode the compiler output using a different code page than Ninja.
    set(mode /TC)
    foreach(lang IN ITEMS C CXX)
        execute_process(
            COMMAND "${CMAKE_${lang}_COMPILER}" /nologo /showIncludes /Zs ${mode} "/I${probe}" includes.cpp
            WORKING_DIRECTORY "${probe}"
            OUTPUT_FILE "${probe}/includes.log"
            ERROR_FILE "${probe}/includes.log"
            RESULT_VARIABLE result)
        file(READ "${probe}/includes.log" output)
        # cl can append a backslash to a forward-slash /I path. Keep byte offsets intact.
        string(REPLACE "\\" "/" search_output "${output}")
        string(REPLACE "\r" "\n" search_output "${search_output}")
        string(TOLOWER "${search_output}" search_output)
        string(FIND "${search_output}\n" "${search_header}\n" offset)
        if(NOT result STREQUAL "0" OR offset LESS 1)
            message(FATAL_ERROR "MSVC ${lang} /showIncludes probe failed (${result}): ${output}")
        endif()
        string(SUBSTRING "${output}" 0 ${offset} before_header)
        string(REGEX MATCH "[^\r\n]+$" prefix "${before_header}")
        if(NOT prefix MATCHES "[^ \t]")
            message(FATAL_ERROR "Missing MSVC ${lang} /showIncludes prefix: ${output}")
        endif()
        if(lang STREQUAL "C")
            set(c_prefix "${prefix}")
            set(mode /TP)
        elseif(NOT prefix STREQUAL c_prefix)
            message(FATAL_ERROR "Ninja requires matching MSVC C and CXX /showIncludes prefixes")
        endif()
    endforeach()

    # Ninja reports the manifest encoding, not necessarily cl's console encoding.
    execute_process(COMMAND "${CMAKE_MAKE_PROGRAM}" -t wincodepage
        OUTPUT_VARIABLE ninja_encoding OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_VARIABLE ninja_error RESULT_VARIABLE ninja_result)
    if(ninja_result STREQUAL "0")
        message(STATUS "Ninja: ${ninja_encoding}")
    elseif(NOT ninja_error MATCHES "unknown tool")
        message(FATAL_ERROR "Cannot determine Ninja encoding: ${ninja_error}")
    endif()

    # CMake expects UTF-8 even when it generates an ANSI Ninja manifest.
    # Check the complete byte sequence before passing it to the generator.
    file(WRITE "${probe}/prefix.bin" "${prefix}")
    file(STRINGS "${probe}/prefix.bin" utf8_prefix ENCODING UTF-8)
    if(NOT utf8_prefix STREQUAL prefix)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E cat "${probe}/prefix.bin"
            OUTPUT_VARIABLE prefix ENCODING OEM COMMAND_ERROR_IS_FATAL ANY)
        if(NOT prefix MATCHES "[^ \t]")
            message(FATAL_ERROR "Cannot decode MSVC /showIncludes prefix")
        endif()
    endif()
    if(NOT CMAKE_CL_SHOWINCLUDES_PREFIX STREQUAL prefix)
        set(CMAKE_CL_SHOWINCLUDES_PREFIX "${prefix}" PARENT_SCOPE)
    endif()
endfunction()

audiocpp_check_showincludes()
