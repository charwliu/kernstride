/** @file
 * @brief 用真实Objective-C对象验证类局部hook范围及还原，不创建Metal设备或提交命令。
 */
#include <atomic>
#include <boost/ut.hpp>
#include <cstdlib>
#include <format>
#include <objc/message.h>
#include <objc/runtime.h>
#include "graph_sdk_counts.hpp"

namespace {
using namespace boost::ut;
namespace counts = engine::test::graph_sdk;
constexpr const char* selector_name = "engineHookScopeProbe"; ///< 无参数、无返回值的独占测试选择器。
std::atomic_uint64_t sequence{0};                             ///< 避免同进程重复测试时动态类重名。
/** @brief 当前测试的实际接收对象、原入口和执行账本。 */
struct Observation {
    id outer = nullptr;       ///< 外层真实对象。
    id inner = nullptr;       ///< 由原方法同步调用的内层真实对象。
    IMP original = nullptr;   ///< install_local实际返回的原实现。
    unsigned hooks = 0;       ///< 测试hook入口数。
    unsigned outer_calls = 0; ///< 原方法处理外层对象的次数。
    unsigned inner_calls = 0; ///< 原方法处理内层对象的次数。
    unsigned local_calls = 0; ///< 原本已有local方法的入口数。
    /** @brief 清零执行次数，保留原对象及原IMP身份。 */
    void clear_counts() noexcept {
        hooks = outer_calls = inner_calls = local_calls = 0;
    }
};
thread_local Observation* active = nullptr; ///< 仅当前CPU测试线程的观察范围。
/** @brief 经真实ObjC消息派发调用测试选择器。 @param object 实际对象。 @param selector 实际选择器。 */
void invoke(id object, SEL selector) {
    reinterpret_cast<void (*)(id, SEL)>(objc_msgSend)(object, selector);
}
/** @brief 父类共享原方法，外层接收者同步向内层发送同一个真实消息。
 * @param object 实际接收者。 @param selector 原选择器。 */
void shared_original(id object, SEL selector) {
    if (active && object == active->outer) {
        ++active->outer_calls;
        invoke(active->inner, selector);
    } else if (active && object == active->inner) {
        ++active->inner_calls;
    }
}
/** @brief 已有local方法的独立原IMP，随后执行相同的外层到内层转发。
 * @param object 实际接收者。 @param selector 原选择器。 */
void local_original(id object, SEL selector) {
    if (active) {
        ++active->local_calls;
    }
    shared_original(object, selector);
}
/** @brief 只统计一次外层hook，再调用安装器返回的真实原IMP。
 * @param object 实际接收者。 @param selector 原选择器。 */
void hook(id object, SEL selector) {
    ++active->hooks;
    reinterpret_cast<void (*)(id, SEL)>(active->original)(object, selector);
}
/** @brief 查找本类直接拥有的方法，不把继承方法当成本地方法。
 * @param type 实际类。 @param selector 目标选择器。 @return 本地Method或空。 */
::Method local_method(Class type, SEL selector) {
    unsigned count = 0;
    auto* methods = class_copyMethodList(type, &count);
    ::Method result = nullptr;
    for (unsigned i = 0; i < count; ++i) {
        if (method_getName(methods[i]) == selector) {
            result = methods[i];
        }
    }
    std::free(methods);
    return result;
}
/** @brief 注册一个独占动态子类；注册前失败会释放未完成的类。
 * @param parent 已注册父类。 @param role 名称角色。 @param implementation 可选本地方法。
 * @return 已注册且由调用者销毁的类。 */
Class make_class(Class parent, const char* role, IMP implementation) {
    const auto name = std::format("EngineHookScope_{}_{}", role, sequence.fetch_add(1));
    auto type = objc_allocateClassPair(parent, name.c_str(), 0);
    engine::require(type != nullptr, engine::ErrorCode::resource_limit, "Dynamic ObjC class allocation");
    try {
        if (implementation) {
            engine::require(class_addMethod(type, sel_registerName(selector_name), implementation, "v@:"),
                            engine::ErrorCode::invalid_argument,
                            "Dynamic ObjC local method installation");
        }
        objc_registerClassPair(type);
        return type;
    }
    catch (...) {
        objc_disposeClassPair(type);
        throw;
    }
}
/** @brief 拥有父类、两个同级子类及真实对象；任何构造失败均逆序清理。 */
struct Fixture {
    Class base = nullptr;      ///< 直接拥有共享原方法的NSObject子类。
    Class outer = nullptr;     ///< 被安装hook的外层子类。
    Class inner = nullptr;     ///< 保持原继承路径的同级内层子类。
    id outer_object = nullptr; ///< 外层实例，不发送alloc/init等设备无关之外的消息。
    id inner_object = nullptr; ///< 内层实例。
    /** @brief 创建继承或已有local方法的两级夹具。 @param has_local 外层是否原本拥有local方法。 */
    explicit Fixture(bool has_local) {
        try {
            auto root = objc_getClass("NSObject");
            engine::require(root != nullptr, engine::ErrorCode::unsupported, "NSObject class unavailable");
            base = make_class(root, "Base", reinterpret_cast<IMP>(&shared_original));
            outer = make_class(base, "Outer", has_local ? reinterpret_cast<IMP>(&local_original) : nullptr);
            inner = make_class(base, "Inner", nullptr);
            outer_object = class_createInstance(outer, 0);
            inner_object = class_createInstance(inner, 0);
            engine::require(
                outer_object && inner_object, engine::ErrorCode::resource_limit, "Dynamic ObjC instance allocation");
        }
        catch (...) {
            clear();
            throw;
        }
    }
    /** @brief 禁止复制拥有的类和实例。 @param other 原夹具。 */
    Fixture(const Fixture& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原夹具。 @return 不可用。 */
    Fixture& operator=(const Fixture& other) = delete;
    /** @brief 先销毁实例，再销毁子类和父类。 */
    void clear() noexcept {
        if (inner_object) {
            object_dispose(inner_object);
            inner_object = nullptr;
        }
        if (outer_object) {
            object_dispose(outer_object);
            outer_object = nullptr;
        }
        if (inner) {
            objc_disposeClassPair(inner);
            inner = nullptr;
        }
        if (outer) {
            objc_disposeClassPair(outer);
            outer = nullptr;
        }
        if (base) {
            objc_disposeClassPair(base);
            base = nullptr;
        }
    }
    /** @brief 在断言异常展开时仍清理所有测试实例和动态类。 */
    ~Fixture() {
        clear();
    }
};
/** @brief 有界观察器，必须比夹具先销毁。 */
struct Observe {
    /** @brief 安装当前线程观察器。 @param observation 原对象和计数。 */
    explicit Observe(Observation& observation) {
        engine::require(!active, engine::ErrorCode::invalid_argument, "Nested hook scope observation");
        active = &observation;
    }
    /** @brief 禁止复制TLS所有权。 @param other 原观察器。 */
    Observe(const Observe& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原观察器。 @return 不可用。 */
    Observe& operator=(const Observe& other) = delete;
    /** @brief 异常展开同样清除TLS，不能留下栈对象指针。 */
    ~Observe() {
        active = nullptr;
    }
};
/** @brief 调用被测安装器，并在所有正常或异常退出路径恢复其返回的本地Method。 */
struct Installed {
    ::Method method = nullptr; ///< 被测安装器返回的实际本地方法。
    IMP original = nullptr;    ///< 该方法安装前的实际实现。
    /** @brief 仅对外层对象安装真实hook。 @param observation 当前观察器，保留原IMP供转发。 */
    explicit Installed(Observation& observation) {
        method = counts::install_local(observation.outer, selector_name, reinterpret_cast<IMP>(&hook), original);
        observation.original = original;
    }
    /** @brief 禁止复制还原责任。 @param other 原hook。 */
    Installed(const Installed& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原hook。 @return 不可用。 */
    Installed& operator=(const Installed& other) = delete;
    /** @brief 在对象和类仍有效时恢复准确原IMP，不抛异常。 */
    ~Installed() {
        if (method) {
            method_setImplementation(method, original);
        }
    }
};
/** @brief 注册真实ObjC继承转发及已有本地方法的CPU回归。 */
suite<"CPU ObjC class local SDK hook scope"> tests = [] {
    "inherited outer hook leaves base and sibling unchanged"_test = [] {
        Fixture fixture(false);
        Observation observation{fixture.outer_object, fixture.inner_object};
        Observe observe(observation);
        const auto selector = sel_registerName(selector_name);
        const auto base_method = local_method(fixture.base, selector);
        const auto original = reinterpret_cast<IMP>(&shared_original);
        expect(base_method && method_getImplementation(base_method) == original &&
               !local_method(fixture.outer, selector) && !local_method(fixture.inner, selector))
            << fatal;
        expect(class_getInstanceMethod(fixture.outer, selector) == base_method &&
               class_getInstanceMethod(fixture.inner, selector) == base_method)
            << fatal;
        {
            Installed installed(observation);
            expect(installed.original == original && installed.method == local_method(fixture.outer, selector) &&
                   installed.method != base_method &&
                   method_getImplementation(installed.method) == reinterpret_cast<IMP>(&hook))
                << fatal;
            expect(method_getImplementation(base_method) == original &&
                   class_getMethodImplementation(fixture.inner, selector) == original &&
                   !local_method(fixture.inner, selector))
                << fatal;
            invoke(fixture.outer_object, selector);
            expect(observation.hooks == 1u && observation.outer_calls == 1u && observation.inner_calls == 1u &&
                   observation.local_calls == 0u)
                << fatal;
            expect(method_getImplementation(base_method) == original &&
                   class_getMethodImplementation(fixture.inner, selector) == original)
                << fatal;
        }
        observation.clear_counts();
        expect(class_getMethodImplementation(fixture.outer, selector) == original &&
               method_getImplementation(base_method) == original &&
               class_getMethodImplementation(fixture.inner, selector) == original)
            << fatal;
        invoke(fixture.outer_object, selector);
        expect(observation.hooks == 0u && observation.outer_calls == 1u && observation.inner_calls == 1u &&
               observation.local_calls == 0u)
            << fatal;
    };
    "existing local outer method restores its distinct original IMP"_test = [] {
        Fixture fixture(true);
        Observation observation{fixture.outer_object, fixture.inner_object};
        Observe observe(observation);
        const auto selector = sel_registerName(selector_name);
        const auto method = local_method(fixture.outer, selector);
        const auto local = reinterpret_cast<IMP>(&local_original);
        const auto shared = reinterpret_cast<IMP>(&shared_original);
        expect(method && method_getImplementation(method) == local &&
               class_getMethodImplementation(fixture.base, selector) == shared &&
               class_getMethodImplementation(fixture.inner, selector) == shared)
            << fatal;
        {
            Installed installed(observation);
            expect(installed.method == method && installed.original == local &&
                   method_getImplementation(method) == reinterpret_cast<IMP>(&hook))
                << fatal;
            invoke(fixture.outer_object, selector);
            expect(observation.hooks == 1u && observation.local_calls == 1u && observation.outer_calls == 1u &&
                   observation.inner_calls == 1u)
                << fatal;
            expect(class_getMethodImplementation(fixture.base, selector) == shared &&
                   class_getMethodImplementation(fixture.inner, selector) == shared)
                << fatal;
        }
        observation.clear_counts();
        expect(local_method(fixture.outer, selector) == method && method_getImplementation(method) == local) << fatal;
        invoke(fixture.outer_object, selector);
        expect(observation.hooks == 0u && observation.local_calls == 1u && observation.outer_calls == 1u &&
               observation.inner_calls == 1u)
            << fatal;
        expect(class_getMethodImplementation(fixture.base, selector) == shared &&
               class_getMethodImplementation(fixture.inner, selector) == shared)
            << fatal;
    };
};
} // namespace
/** @brief 只运行Objective-C运行时CPU回归，不创建Metal设备。 @return Boost.UT真实终态。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
