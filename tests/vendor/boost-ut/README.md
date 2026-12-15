# Boost.UT 测试依赖

- 上游：[boost-ext/ut](https://github.com/boost-ext/ut)
- 版本：v2.3.1
- 固定提交：`f923e6fe4b7542d75e0c4ee54ad0af6a5382a87c`
- 头文件：[原始文件](https://raw.githubusercontent.com/boost-ext/ut/f923e6fe4b7542d75e0c4ee54ad0af6a5382a87c/include/boost/ut.hpp)
- 头文件SHA-256：`5be9e228ba9055917e5c98a042858ae624ca9285e985b8297bd3ac2e2e49967d`
- 许可证：[Boost Software License 1.0](LICENSE.md)，保留上游原文。

头文件不作本地修改，不参与项目clang-format或Doxygen扫描。它是独立库，不依赖完整Boost。使用头文件模式，不启用C++ modules。

`tests/CMakeLists.txt` 在测试配置时核对完整头文件SHA，仅提供INTERFACE目标。测试通过PRIVATE依赖 `Boost::ut` 接入；生产库、工具和安装目标不引用或安装它。构建不下载文件、不使用FetchContent，不执行上游CMake。

升级时同步更新原始头文件、许可证、固定提交、SHA和CMake校验值，并重新运行测试、失败退出检查及生产目标依赖隔离检查。保留既有冻结报告的原始身份，不把框架迁移当成整模型重新验收。
