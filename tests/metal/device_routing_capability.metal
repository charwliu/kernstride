/** @file
 * @brief 保留通用路由算术，隐藏无关入口以验证能力独立性；不安装此测试库。
 */
/** @brief 隐藏Qwen专用入口，不改变其函数体或通用路由。 */
#define engine_qwen_routing_arm_llvm23_msl400_v1 engine_test_unavailable_qwen_routing
/** @brief 隐藏packed整数IEEE能力，通用设备路由不应依赖它。 */
#define engine_quantized_packed_ieee_msl400_v2 engine_test_unavailable_packed_ieee
/** @brief 同时隐藏旧packed入口，避免旧能力掩盖隐式依赖。 */
#define engine_quantized_packed_msl400_v1 engine_test_unavailable_legacy_packed
/** @brief 隐藏按设备索引投影的入口，仍保留编号验证。 */
#define engine_quantized_expert_ieee_msl400_v1 engine_test_unavailable_expert_projection
#if ENGINE_TEST_HIDE_INDEX_VALIDATION
/** @brief 第二测试库同时隐藏编号验证，要求在提交前拒绝设备路由。 */
#define engine_expert_indices_validate_msl400_v1 engine_test_unavailable_index_validation
#else
/** @brief 有编号验证的库不含独立scale，验证路由不会加载未使用的缩放管线。 */
#define engine_routing_scale_f32_msl400_v1 engine_test_unavailable_routing_scale
#endif
#include "../../src/metal/matvec.metal"
