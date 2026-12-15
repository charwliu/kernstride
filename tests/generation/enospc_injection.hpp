/** @file
 * @brief 仅供手动ENOSPC探针使用的dyld注入状态；不进入生产推理或安装包。
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <sys/mount.h>
namespace engine::test::enospc {
inline constexpr uint64_t maximum_volume_bytes = 128 * 1024 * 1024; ///< APFS最大受控卷容量，HFS仍限32MiB。
/** @brief 无分配填充结果，供成功fopen之后的测试进程内注入使用。 */
struct FillResult {
    uint64_t bytes = 0;                     ///< 实际成功写入数。
    int error = 0;                          ///< 最后一次SDK write错误。
    bool one_byte_ENOSPC = false;           ///< 一字节追加确实失败。
    bool safety_bound = false;              ///< 未耗尽空间先达到写入上限。
    uint64_t secondary_bytes = 0;           ///< APFS第二填充文件实际写入数，已包含于bytes。
    bool secondary_one_byte_ENOSPC = false; ///< APFS第二文件也实际一字节失败。
};
/** @brief 在已验证描述符执行有界真实写入。 @param fd 填充文件。 @param bound 成功字节上限。 @return 真实结果。 */
FillResult fill_raw(int fd, uint64_t bound) noexcept;
/** @brief APFS额外填充第二文件，两文件成功字节合计受同一卷容量约束。
 * @param first 第一已核验描述符。 @param second APFS第二描述符，HFS为-1。
 * @param bound 两文件成功字节总上限。 @return 保留第二文件的真实SDK终态。 */
FillResult fill_volume(int first, int second, uint64_t bound) noexcept;
/** @brief 核对两描述符的受控卷标识及明确选择的文件系统。 @param first 第一描述符。 @param second 第二描述符。 @param
 * expected 原标识。
 * @return 是否一致。 */
bool same_volume(int first, int second, fsid_t expected) noexcept;
using SdkOpen = FILE* (*)(const char*, const char*); ///< 实际下一层SDK/ASan fopen入口类型。
/** @brief 返回本注入映像所保留的原fopen入口。 @return 下一层SDK/ASan函数。 */
SdkOpen sdk_open() noexcept;
/** @brief 仅在本线程、精确临时名首次成功打开后填充已验证的小卷。 */
struct OpenHook {
    bool count_only = false;      ///< 自检仅计数，不执行填充。
    bool armed = false;           ///< 除指定发布阶段外始终关闭。
    const char* path = nullptr;   ///< 借用本次调用期间稳定的完整临时名。
    int filler = -1;              ///< 已打开且来自受控卷的填充文件。
    int secondary_filler = -1;    ///< APFS第二个已核验、预先打开的填充文件。
    uint64_t bound = 0;           ///< 小卷总字节上限。
    fsid_t expected{};            ///< guard验证的卷标识。
    uint64_t calls = 0;           ///< 指定路径真实成功打开次数。
    bool exclusive_mode = false;  ///< SDK收到的模式确实包含x。
    FILE* target = nullptr;       ///< SDK真实目标句柄，只在其生命周期内观察。
    uint64_t write_calls = 0;     ///< 真实SDK fwrite次数。
    uint64_t write_requested = 0; ///< 请求元素数合计，本测试每次元素宽为1。
    uint64_t write_returned = 0;  ///< SDK实际返回元素数合计。
    int write_failure_errno = 0;  ///< 首个短写返回时的真实errno。
    uint64_t close_calls = 0;     ///< 真实SDK fclose次数。
    int close_result = 0;         ///< 真实关闭返回值。
    int close_errno = 0;          ///< 关闭返回时的真实errno。
    int hook_error = 0;           ///< 注入准备错误；不转成虚假stdio错误。
    FillResult fill;              ///< 真实SDK写满结果。
};
extern thread_local OpenHook hook;         ///< 测试线程状态，不影响其他进程。
extern thread_local fsid_t allowed_volume; ///< 原始guard核对后的卷标识。
extern thread_local bool apfs_selected;    ///< 只有显式--apfs才允许APFS，默认HFS。
} // namespace engine::test::enospc
