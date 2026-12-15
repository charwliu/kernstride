# 构建配置组织

顶层 `CMakeLists.txt` 负责工具链选择、C++23、模块开关和加载顺序。先完成基础配置，再加载生产目标、工具和测试；安装规则在目标创建后加载。

| 文件 | 职责 |
| --- | --- |
| `cmake/llvm23-*.cmake`、`check-runtime.cmake` | LLVM工具链、私有运行库探测和sanitizer配置 |
| `cmake/compiler-options.cmake` | C++告警与浮点收缩策略 |
| `cmake/metal-matvec.cmake` | Metal工具、SDK、数学选项、来源指纹及框架配置 |
| `cmake/metal-cpp-compat.cmake` | SDK兼容头准备和宿主选项 |
| `cmake/metal-output-*.cmake` | 离线着色器产物封签与安装校验辅助函数 |
| `cmake/install-bundle.cmake` | 运行库、许可证、输入指纹及安装校验脚本配置 |
| `src/CMakeLists.txt` | CPU核心与公开头文件清单，加载可选生产子目录 |
| `src/metal/CMakeLists.txt` | `ks_metal`及生产MSL的AIR、metallib和封签依赖 |
| `src/metal/compat/CMakeLists.txt` | SDK兼容INTERFACE目标及其编译选项 |
| `packaging/CMakeLists.txt` | 可搬移命令行包的RPATH与安装规则 |
| `tools/CMakeLists.txt` | CLI库、生产命令及安装时启用的`ks_runtime_info` |
| `tests/CMakeLists.txt` | CPU测试、数值探针、部署测试和私有Boost.UT依赖 |
| `tests/metal/CMakeLists.txt` | Metal组件、性能、故障探针及测试专用着色器 |

`cmake/*.cmake`只保留基础配置、工具链、SDK依赖准备和校验辅助函数，不直接定义库、可执行程序、测试或安装规则。SDK兼容配置不创建目标，由`src/CMakeLists.txt`按Metal功能开关加载`src/metal/compat`中的INTERFACE目标。独立验证入口显式加载同一份目标定义；导入旧冻结配置时仅在目标尚不存在时加载。安装目标清单、RPATH和安装规则由`packaging/`管理，打包配置也在该目录加载。新增生产源码和目标放入对应源码目录，工具放入`tools/`，测试与验证探针放入`tests/`。各目录入口由主项目加载，不单独调用`project()`。

`BUILD_TESTING=OFF`时不加载`tests/`，不会创建测试、性能探针、故障着色器或诊断版Metal库，也不引入Boost.UT。数值探针一并归入该开关。生产CLI和安装诊断命令仍由对应功能开关控制。

`src/CMakeLists.txt`显式登记公开头文件，作为`ks_core`的`FILE_SET HEADERS`，并设置Core／Metal IDE分组。增删公开头时同步维护清单；登记头文件不强制开启Metal。

可执行文件、静态库、链接映射和生产／测试着色器仍输出到`${PROJECT_BINARY_DIR}`。跨目录源码使用绝对路径；`ks_metal`的源码列表可以直接供测试诊断库复用。测试保留原命令、属性和工作目录。内部对象文件与Ninja规则会移入各自子目录，不作为稳定接口。

Metal基础配置先于生产和测试目标完成，直接使用SDK的目标统一取得兼容头路径与nil语义编译选项。生产与测试着色器跨目录时显式依赖`ks_metal_shaders`，保持公共AIR产物的生成顺序。

主项目目标按需使用`${ENGINE_CXX_COMPILE_OPTIONS}`，包含`-Wall -Wextra -Wpedantic -Werror -ffp-contract=off`；仅需要告警策略的目标使用`${ENGINE_CXX_WARNING_OPTIONS}`。`-fblocks`、sanitizer与SDK选项单独声明；MSL数学选项独立配置。新单元测试使用`Boost::ut`的PRIVATE依赖，见[测试规范](../docs/design.md#c23-测试规范)。

调整组织时核对源码、编译／链接选项、依赖、`EXCLUDE_FROM_ALL`、缓存变量、夹具条件及CTest命令／属性。构建图对比与组件验证不替代真实模型数值验收。
