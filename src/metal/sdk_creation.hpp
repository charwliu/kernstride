/** @file
 * @brief 已通过能力预检的SDK对象创建检查，创建失败属于执行错误，成功不生成诊断。
 */
#pragma once
#include "kernstride/error.hpp"

namespace engine::gpu::detail {
/** @brief 检查SDK是否实际返回对象，仅失败时构造完整诊断。
 * @tparam Object SDK对象类型，也允许CPU契约测试使用普通对象。
 * @tparam Describe 无参数错误说明构造器。
 * @param object SDK创建结果。 @param describe 在失败保护范围内构造完整说明。
 * @throws Failure 返回空对象时为io；不将SDK失败当作明确的能力缺失。
 * @note 参数、入口与线程组限制的unsupported仍由调用方单独判断。
 * 不提交命令、不更改上下文健康、不吞其他异常；分配失败由外层attempt转换。
 */
template <class Object, class Describe>
void require_sdk_creation(Object* object, Describe&& describe) {
    if (!object) {
        fail(ErrorCode::io, std::forward<Describe>(describe)());
    }
}
} // namespace engine::gpu::detail
