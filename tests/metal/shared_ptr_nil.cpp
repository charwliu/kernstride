/** @file
 * @brief Boost.UT以纯C++假引用计数验证build-owned metal-cpp SharedPtr覆层，不调用任何SDK。
 */
#include <Foundation/NSSharedPtr.hpp>
#include <array>
#include <boost/ut.hpp>
#include <functional>
#include <memory>
#include <print>
#include <type_traits>
#include <utility>

namespace {
using namespace boost::ut;

/** @brief 假对象从一个已拥有引用开始；记录所有调用及错误的释放后retain。 */
struct Ledger {
    unsigned references = 1;                      ///< 初始原始所有者的引用。
    unsigned retains = 0;                         ///< retain实际入口数。
    unsigned releases = 0;                        ///< release实际入口数。
    bool invalid = false;                         ///< 越界、重复释放或对象归零后再次retain。
    std::array<char, 32> order{};                 ///< R为retain，D为release。
    size_t events = 0;                            ///< 已登记事件数。
    void (*on_release)(void*) noexcept = nullptr; ///< 可选的纯C++观察回调。
    void* context = nullptr;                      ///< 回调借用的测试上下文。

    /** @brief 固定容量登记，不抛异常、不分配。 @param event 原始操作。 */
    void record(char event) noexcept {
        if (events < order.size()) {
            order[events++] = event;
        } else {
            invalid = true;
        }
    }
};

/** @brief 不继承NSObject，不自删内存；栈对象寿命覆盖所有被测句柄。 */
struct Fake {
    Ledger& ledger; ///< 外部拥有、可在句柄析构后核对的账本。
    /** @brief 借用账本，不创建SDK对象。 @param value 原始引用账本。 */
    explicit Fake(Ledger& value) noexcept : ledger(value) {
    }
    /** @brief 模拟一次retain，返回原始对象。 @return 本对象。 */
    Fake* retain() noexcept {
        ledger.record('R');
        ledger.invalid |= ledger.references == 0;
        ++ledger.retains;
        ++ledger.references;
        return this;
    }
    /** @brief 模拟一次release，保留账本供末尾验证。 */
    void release() noexcept {
        ledger.record('D');
        ++ledger.releases;
        if (ledger.references == 0) {
            ledger.invalid = true;
        } else {
            --ledger.references;
        }
        if (ledger.on_release) {
            ledger.on_release(ledger.context);
        }
    }
};

/** @brief 对应SDK单继承代理的可转换假类型，retain保持派生返回类型。 */
struct Derived : Fake {
    using Fake::Fake;
    /** @brief 复用同一账本且返回派生指针。 @return 本对象。 */
    Derived* retain() noexcept {
        Fake::retain();
        return this;
    }
};

static_assert(sizeof(NS::SharedPtr<Fake>) == sizeof(Fake*));
static_assert(alignof(NS::SharedPtr<Fake>) == alignof(Fake*));
static_assert(std::is_standard_layout_v<NS::SharedPtr<Fake>>);
static_assert(std::is_constructible_v<NS::SharedPtr<Fake>, const NS::SharedPtr<Derived>&>);
static_assert(std::is_constructible_v<NS::SharedPtr<Fake>, NS::SharedPtr<Derived>&&>);
static_assert(!std::is_constructible_v<NS::SharedPtr<Derived>, const NS::SharedPtr<Fake>&>);
static_assert(!std::is_assignable_v<NS::SharedPtr<Derived>&, const NS::SharedPtr<Fake>&>);

/** @brief 同时核对净引用和实际入口数，不能仅凭末尾净零判通过。
 * @param ledger 被测账本。 @param references 预期净引用。
 * @param retains 预期retain次数。 @param releases 预期release次数。
 */
void counts(const Ledger& ledger, unsigned references, unsigned retains, unsigned releases) {
    expect(ledger.references == references) << fatal;
    expect(ledger.retains == retains) << fatal;
    expect(ledger.releases == releases) << fatal;
    expect(!ledger.invalid) << fatal;
}

/** @brief reset回调只检查C++句柄，不调用SDK，也不在坏实现中无限重入。 */
struct ResetObservation {
    NS::SharedPtr<Fake>* owner = nullptr; ///< 正在reset的句柄。
    unsigned callbacks = 0;               ///< 原release入口观察次数。
    bool saw_null = false;                ///< release时句柄已先置空。
    /** @brief 在release内观察并安全重入空reset。 @param context 本测试观察对象。 */
    static void observe(void* context) noexcept {
        auto& value = *static_cast<ResetObservation*>(context);
        ++value.callbacks;
        value.saw_null = value.owner->get() == nullptr;
        if (value.saw_null && value.callbacks == 1) {
            value.owner->reset();
        }
    }
};

/** @brief 全部测试仅对假对象调用retain/release；空调用由完整UBSan/null检查发现。 */
suite<"metal-cpp nil-safe SharedPtr CPU"> tests = [] {
    "default-null-copy-move-reset-and-null-factories"_test = [] {
        NS::SharedPtr<Fake> empty;
        NS::SharedPtr<Fake> explicit_null(nullptr);
        NS::SharedPtr<Fake> copied(empty);
        NS::SharedPtr<Fake> moved(std::move(copied));
        auto retained = NS::RetainPtr<Fake>(nullptr);
        auto transferred = NS::TransferPtr<Fake>(nullptr);
        expect(!empty && !explicit_null && !copied && !moved && !retained && !transferred) << fatal;
        empty = explicit_null;
        moved = std::move(empty);
        for (auto* pointer : {&empty, &explicit_null, &copied, &moved, &retained, &transferred}) {
            pointer->reset();
            pointer->reset();
            expect(pointer->get() == nullptr) << fatal;
        }
        expect(empty == moved && !(empty != moved)) << fatal;
    };
    "transfer-adopts-one-reference-and-destructor-releases-once"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            const auto pointer = NS::TransferPtr(&object);
            expect(pointer.get() == &object && pointer.operator->() == &object && bool(pointer)) << fatal;
            expect(std::hash<NS::SharedPtr<Fake>>{}(pointer) == std::hash<Fake*>{}(&object)) << fatal;
            counts(ledger, 1, 0, 0);
        }
        counts(ledger, 0, 0, 1);
    };
    "retain-factory-leaves-original-raw-owner-alive"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto pointer = NS::RetainPtr(&object);
            counts(ledger, 2, 1, 0);
            pointer.reset();
            counts(ledger, 1, 1, 1);
        }
        counts(ledger, 1, 1, 1);
        object.release();
        counts(ledger, 0, 1, 2);
    };
    "copy-constructor-and-empty-target-assignment-each-retain-once"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto first = NS::TransferPtr(&object);
            NS::SharedPtr<Fake> second(first);
            NS::SharedPtr<Fake> third;
            auto& result = (third = first);
            expect(&result == &third && second.get() == first.get() && third.get() == first.get()) << fatal;
            counts(ledger, 3, 2, 0);
        }
        counts(ledger, 0, 2, 3);
    };
    "copy-replacement-releases-old-and-retains-new"_test = [] {
        Ledger first_ledger;
        Ledger old_ledger;
        Fake first(first_ledger);
        Fake old(old_ledger);
        {
            auto source = NS::TransferPtr(&first);
            auto target = NS::TransferPtr(&old);
            target = source;
            expect(target.get() == &first && source.get() == &first) << fatal;
            counts(first_ledger, 2, 1, 0);
            counts(old_ledger, 0, 0, 1);
            source.reset();
            counts(first_ledger, 1, 1, 1);
        }
        counts(first_ledger, 0, 1, 2);
        counts(old_ledger, 0, 0, 1);
    };
    "assigning-empty-releases-populated-owner-only-once"_test = [] {
        for (bool move : {false, true}) {
            Ledger ledger;
            Fake object(ledger);
            {
                auto target = NS::TransferPtr(&object);
                NS::SharedPtr<Fake> empty;
                if (move) {
                    target = std::move(empty);
                } else {
                    target = empty;
                }
                expect(!target && !empty) << fatal;
                counts(ledger, 0, 0, 1);
            }
            counts(ledger, 0, 0, 1);
        }
    };
    "move-constructor-and-replacement-transfer-without-retaining"_test = [] {
        Ledger ledger;
        Ledger old_ledger;
        Fake object(ledger);
        Fake old(old_ledger);
        {
            auto source = NS::TransferPtr(&object);
            NS::SharedPtr<Fake> intermediate(std::move(source));
            auto target = NS::TransferPtr(&old);
            auto& result = (target = std::move(intermediate));
            expect(&result == &target && !source && !intermediate && target.get() == &object) << fatal;
            counts(ledger, 1, 0, 0);
            counts(old_ledger, 0, 0, 1);
        }
        counts(ledger, 0, 0, 1);
        counts(old_ledger, 0, 0, 1);
    };
    "self-copy-retains-before-release-and-self-move-is-no-op"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto owner = NS::TransferPtr(&object);
            auto* alias = std::addressof(owner);
            auto& copied = (owner = *alias);
            expect(&copied == &owner && owner.get() == &object) << fatal;
            counts(ledger, 1, 1, 1);
            expect(ledger.events == 2_u && ledger.order[0] == 'R' && ledger.order[1] == 'D') << fatal;
            auto& moved = (owner = std::move(*alias));
            expect(&moved == &owner && owner.get() == &object) << fatal;
            counts(ledger, 1, 1, 1);
            NS::SharedPtr<Fake> empty;
            auto* empty_alias = std::addressof(empty);
            empty = *empty_alias;
            empty = std::move(*empty_alias);
            expect(!empty) << fatal;
        }
        counts(ledger, 0, 1, 2);
    };
    "same-pointee-distinct-owners-copy-keeps-two-references"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto source = NS::TransferPtr(&object);
            auto target = NS::RetainPtr(&object);
            counts(ledger, 2, 1, 0);
            target = source;
            expect(target == source && target.get() == &object) << fatal;
            counts(ledger, 2, 2, 1);
        }
        counts(ledger, 0, 2, 3);
    };
    "same-pointee-distinct-owners-move-releases-exactly-one"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto source = NS::TransferPtr(&object);
            auto target = NS::RetainPtr(&object);
            target = std::move(source);
            expect(!source && target.get() == &object) << fatal;
            counts(ledger, 1, 1, 1);
        }
        counts(ledger, 0, 1, 2);
    };
    "reset-clears-before-release-and-reentrant-empty-reset-does-nothing"_test = [] {
        Ledger ledger;
        Fake object(ledger);
        {
            auto owner = NS::TransferPtr(&object);
            ResetObservation observation;
            observation.owner = &owner;
            ledger.context = &observation;
            ledger.on_release = ResetObservation::observe;
            owner.reset();
            expect(!owner && observation.callbacks == 1_u && observation.saw_null) << fatal;
            counts(ledger, 0, 0, 1);
            owner.reset();
            ledger.on_release = nullptr;
            ledger.context = nullptr;
        }
        counts(ledger, 0, 0, 1);
    };
    "convertible-copy-and-move-constructors-and-copy-assignment"_test = [] {
        Ledger ledger;
        Derived object(ledger);
        {
            auto source = NS::TransferPtr(&object);
            NS::SharedPtr<Fake> copy(source);
            NS::SharedPtr<Fake> assigned;
            assigned = source;
            NS::SharedPtr<Fake> moved(std::move(source));
            expect(!source && copy.get() == static_cast<Fake*>(&object) && assigned == copy && moved == copy) << fatal;
            counts(ledger, 3, 2, 0);
        }
        counts(ledger, 0, 2, 3);
    };
    "convertible-move-replaces-old-object-and-consumes-empty-source"_test = [] {
        Ledger ledger;
        Ledger old_ledger;
        Derived object(ledger);
        Fake old(old_ledger);
        {
            auto source = NS::TransferPtr(&object);
            auto target = NS::TransferPtr(&old);
            target = std::move(source);
            expect(!source && target.get() == static_cast<Fake*>(&object)) << fatal;
            counts(ledger, 1, 0, 0);
            counts(old_ledger, 0, 0, 1);
            target = std::move(source);
            expect(!target && !source) << fatal;
            counts(ledger, 0, 0, 1);
        }
        counts(ledger, 0, 0, 1);
    };
    "convertible-same-pointee-move-releases-one-source-reference"_test = [] {
        Ledger ledger;
        Derived object(ledger);
        {
            auto source = NS::TransferPtr(&object);
            NS::SharedPtr<Fake> target(source);
            target = std::move(source);
            expect(!source && target.get() == static_cast<Fake*>(&object)) << fatal;
            counts(ledger, 1, 1, 1);
        }
        counts(ledger, 0, 1, 2);
    };
    "convertible-null-constructors-and-assignments-never-retain-nil"_test = [] {
        NS::SharedPtr<Derived> source;
        NS::SharedPtr<Fake> copied(source);
        NS::SharedPtr<Fake> moved(std::move(source));
        copied = source;
        moved = std::move(source);
        expect(!source && !copied && !moved) << fatal;
        Ledger ledger;
        Fake object(ledger);
        {
            auto target = NS::TransferPtr(&object);
            target = source;
            expect(!target) << fatal;
            counts(ledger, 0, 0, 1);
        }
        counts(ledger, 0, 0, 1);
    };
};
} // namespace

/** @brief 只运行假引用计数的CPU测试。 @return Boost.UT真实失败状态。 */
int main() {
    const auto failed = boost::ut::cfg<>.run();
    std::println("SharedPtr nil-safe CPU tests: {}", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
