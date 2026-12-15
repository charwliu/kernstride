# 固定三份Metal产物共同构成链接输出身份；不执行Metal或访问模型。
# 本文件在配置时嵌入安装脚本，搬移后的包不读取原源码目录。
function(engine_metal_output_require_regular path)
    if(NOT EXISTS "${path}" OR IS_SYMLINK "${path}" OR IS_DIRECTORY "${path}")
        message(FATAL_ERROR "Metal output must be a regular file: ${path}")
    endif()
    # EXISTS不能区分FIFO/设备等节点；先用系统自带工具检查，避免SHA读取等待写端。
    execute_process(COMMAND /usr/bin/stat -f "%HT" "${path}"
        RESULT_VARIABLE status OUTPUT_VARIABLE kind ERROR_VARIABLE error
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT status EQUAL 0 OR NOT kind STREQUAL "Regular File")
        message(FATAL_ERROR "Metal output must be a regular file: ${path}: ${error}")
    endif()
endfunction()

# 输出内容只有固定相对文件名和完整SHA，既不执行清单内容，也不接受其提供的路径。
function(engine_metal_output_fingerprint directory output)
    if(NOT IS_ABSOLUTE "${directory}" OR NOT IS_DIRECTORY "${directory}" OR IS_SYMLINK "${directory}")
        message(FATAL_ERROR "Metal output directory must be an absolute real directory: ${directory}")
    endif()
    set(fingerprint "")
    foreach(name IN ITEMS matvec.metallib metal-matvec-profile.txt metal-matvec-headers.sha256)
        engine_metal_output_require_regular("${directory}/${name}")
        file(SHA256 "${directory}/${name}" hash)
        string(APPEND fingerprint "${hash}  ${name}\n")
    endforeach()
    set("${output}" "${fingerprint}" PARENT_SCOPE)
endfunction()

# 安装前及安装副本完成后均核对，任何漂移都不能发布成功的包摘要。
function(engine_check_metal_outputs directory)
    set(receipt "${directory}/metal-matvec-output.sha256")
    engine_metal_output_require_regular("${receipt}")
    file(SIZE "${receipt}" bytes)
    if(bytes GREATER 1024)
        message(FATAL_ERROR "Metal build output receipt is oversized: ${receipt}")
    endif()
    engine_metal_output_fingerprint("${directory}" expected)
    # file(READ)会规范化CRLF；按文件原始字节散列才能核对唯一的回执格式。
    file(SHA256 "${receipt}" actual_hash)
    string(SHA256 expected_hash "${expected}")
    string(COMPARE EQUAL "${actual_hash}" "${expected_hash}" same)
    if(NOT same)
        message(FATAL_ERROR "Metal build output changed since link: ${directory}")
    endif()
endfunction()
