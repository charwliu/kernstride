/**
 * @file
 * @brief 同步Metal提交的无分配异常隔离，覆盖错误对象构造期间的再次失败。
 */
#pragma once

namespace engine::gpu::detail {
/**
 * @brief 提交标记置位后，仅明确成功才保留上下文健康；析构不分配、不抛异常。
 * @note 借用标记和上下文失败位，二者须活到守卫析构，且调用方必须串行使用上下文。
 * 不等待GPU、不回滚设备写入、不改变异常类型；提交标记仍由实际执行入口负责设置。
 */
class SubmissionIsolation {
    bool* failed_;           ///< 上下文失败位；空执行器允许为空。
    const bool& submitted_;  ///< 执行入口在即将提交命令前设置的标记。
    bool succeeded_ = false; ///< 只有全部执行、检查及成功结果构造完成才确认。

public:
    /**
     * @brief 在可能提交前建立无分配守卫。
     * @param failed 上下文失败位或空指针。
     * @param submitted 实际提交标记。
     */
    SubmissionIsolation(bool* failed, const bool& submitted) noexcept : failed_(failed), submitted_(submitted) {
    }
    /**
     * @brief 禁止复制，避免重复完成职责。
     * @param other 原守卫。 */
    SubmissionIsolation(const SubmissionIsolation& other) = delete;
    /**
     * @brief 禁止赋值，保持原借用对象。
     * @param other 原守卫。
     * @return 不可用。
     */
    SubmissionIsolation& operator=(const SubmissionIsolation& other) = delete;
    /**
     * @brief 确认完整成功；不会清除原有失败标记。
     */
    void succeeded() noexcept {
        succeeded_ = true;
    }
    /** @brief 覆盖返回错误、未知异常和错误信息复制时的再次分配失败。 */
    ~SubmissionIsolation() noexcept {
        if (failed_ && submitted_ && !succeeded_) {
            *failed_ = true;
        }
    }
};
} // namespace engine::gpu::detail
