
#include "block_manager.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

int passed = 0;
int failed = 0;

void check(bool condition, const std::string & name) {
    if (condition) {
        ++passed;
        std::cout << "[PASS] " << name << '\n';
    } else {
        ++failed;
        std::cout << "[FAIL] " << name << '\n';
    }
}

template <typename Exception, typename Function> void check_throws(Function && function, const std::string & name) {
    try {
        function();
        check(false, name);
    } catch (const Exception &) {
        check(true, name);
    } catch (...) {
        check(false, name + " (wrong exception type)");
    }
}

// 检查 Block 数量不变量
void check_invariant(const BlockManager & manager, const std::string & name) {
    check(manager.total_blocks() == manager.free_block_count() + manager.allocated_block_count(), name);
}

// 构造函数测试
void test_constructor() {
    BlockManager manager(5, 4);

    check(manager.total_blocks() == 5, "total_blocks");
    check(manager.block_size() == 4, "block_size");
    check(manager.free_block_count() == 5, "initial_free_blocks");
    check(manager.allocated_block_count() == 0, "initial_allocated_blocks");

    for (std::size_t i = 0; i < manager.total_blocks(); ++i) {
        check(!manager.is_allocated(i), "initial_block_is_free");
        check(manager.reference_count(i) == 0, "initial_reference_count_is_zero");
    }

    check_invariant(manager, "constructor_count_invariant");
}

// 非法参数测试
void test_invalid_constructor() {
    check_throws<std::invalid_argument>([] { BlockManager manager(0, 4); }, "zero_total_blocks");

    check_throws<std::invalid_argument>([] { BlockManager manager(5, 0); }, "zero_block_size");
}

// 正常分配测试
void test_allocate() {
    BlockManager manager(3, 4);

    std::size_t id1 = 0;
    std::size_t id2 = 0;
    std::size_t id3 = 0;

    bool result1 = manager.allocate_block(id1);
    bool result2 = manager.allocate_block(id2);
    bool result3 = manager.allocate_block(id3);

    check(result1, "allocate_first");
    check(result2, "allocate_second");
    check(result3, "allocate_third");

    check(id1 != id2, "first_and_second_ids_are_different");
    check(id1 != id3, "first_and_third_ids_are_different");
    check(id2 != id3, "second_and_third_ids_are_different");

    check(manager.is_allocated(id1), "first_block_allocated");
    check(manager.is_allocated(id2), "second_block_allocated");
    check(manager.is_allocated(id3), "third_block_allocated");

    // 新分配的 Block 初始引用计数必须为 1
    check(manager.reference_count(id1) == 1, "first_block_initial_ref_count");
    check(manager.reference_count(id2) == 1, "second_block_initial_ref_count");
    check(manager.reference_count(id3) == 1, "third_block_initial_ref_count");

    check(manager.free_block_count() == 0, "free_count_after_allocate");
    check(manager.allocated_block_count() == 3, "allocated_count_after_allocate");

    check_invariant(manager, "allocate_count_invariant");
}

// 空闲池耗尽测试
void test_pool_exhausted() {
    BlockManager manager(2, 4);

    std::size_t id1 = 0;
    std::size_t id2 = 0;
    std::size_t id3 = 999;

    bool result1 = manager.allocate_block(id1);
    bool result2 = manager.allocate_block(id2);

    check(result1, "first_allocation_before_exhaustion");
    check(result2, "second_allocation_before_exhaustion");

    check(manager.allocated_block_count() == 2, "all_blocks_allocated");

    check(!manager.allocate_block(id3), "allocation_fails_when_pool_exhausted");
    check(id3 == 999, "failed_allocation_preserves_output_id");

    check(manager.free_block_count() == 0, "free_count_when_exhausted");
    check(manager.allocated_block_count() == 2, "allocated_count_when_exhausted");

    check_invariant(manager, "exhausted_count_invariant");
}

// 正常释放测试
void test_release() {
    BlockManager manager(2, 4);

    std::size_t id = 0;

    bool allocated = manager.allocate_block(id);

    check(allocated, "allocate_before_release");
    check(manager.reference_count(id) == 1, "ref_count_before_release");

    check(manager.release_block(id), "release_allocated_block");

    check(!manager.is_allocated(id), "released_block_is_free");
    check(manager.reference_count(id) == 0, "ref_count_after_release");
    check(manager.free_block_count() == 2, "free_count_after_release");
    check(manager.allocated_block_count() == 0, "allocated_count_after_release");

    check_invariant(manager, "release_count_invariant");
}

// 引用计数增加测试
void test_retain_block() {
    BlockManager manager(2, 4);

    std::size_t id = 0;

    check(manager.allocate_block(id), "retain_allocate_block");
    check(manager.reference_count(id) == 1, "retain_initial_ref_count");

    check(manager.retain_block(id), "retain_first_reference");
    check(manager.reference_count(id) == 2, "ref_count_after_first_retain");

    check(manager.retain_block(id), "retain_second_reference");
    check(manager.reference_count(id) == 3, "ref_count_after_second_retain");

    check(manager.allocated_block_count() == 1, "retain_does_not_allocate_new_block");
    check(manager.free_block_count() == 1, "retain_does_not_change_free_count");

    check_invariant(manager, "retain_count_invariant");
}

// 多引用释放测试
void test_release_shared_references() {
    BlockManager manager(2, 4);

    std::size_t id = 0;

    check(manager.allocate_block(id), "shared_allocate_block");

    // 模拟额外的两个持有者
    check(manager.retain_block(id), "shared_retain_first");
    check(manager.retain_block(id), "shared_retain_second");

    check(manager.reference_count(id) == 3, "shared_ref_count_is_three");

    // 释放第一个引用
    check(manager.release_block(id), "shared_release_first");
    check(manager.reference_count(id) == 2, "shared_ref_count_after_first_release");
    check(manager.is_allocated(id), "shared_block_still_allocated_after_first_release");

    // 释放第二个引用
    check(manager.release_block(id), "shared_release_second");
    check(manager.reference_count(id) == 1, "shared_ref_count_after_second_release");
    check(manager.is_allocated(id), "shared_block_still_allocated_after_second_release");

    // 最后一个引用释放后，物理 Block 才能回到空闲池
    check(manager.release_block(id), "shared_release_last");
    check(manager.reference_count(id) == 0, "shared_ref_count_after_last_release");
    check(!manager.is_allocated(id), "shared_block_reclaimed_after_last_release");

    check(manager.free_block_count() == 2, "shared_all_blocks_returned");
    check(manager.allocated_block_count() == 0, "shared_no_allocated_blocks");

    check_invariant(manager, "shared_release_count_invariant");
}

// 空闲 Block 不能增加引用
void test_retain_free_block() {
    BlockManager manager(2, 4);

    check(!manager.retain_block(0), "retain_free_block_rejected");

    check(manager.reference_count(0) == 0, "free_block_ref_count_unchanged");
    check(manager.free_block_count() == 2, "free_count_unchanged_after_invalid_retain");

    check_invariant(manager, "invalid_retain_count_invariant");
}

// 非法 ID 不能增加引用
void test_retain_invalid_id() {
    BlockManager manager(2, 4);

    const std::size_t invalid_id = manager.total_blocks();

    check(!manager.retain_block(invalid_id), "retain_invalid_id_rejected");

    check(manager.free_block_count() == 2, "retain_invalid_id_preserves_free_count");
    check(manager.allocated_block_count() == 0, "retain_invalid_id_preserves_allocated_count");
}

// 重复释放测试
void test_double_release() {
    BlockManager manager(2, 4);

    std::size_t id = 0;

    check(manager.allocate_block(id), "allocate_before_double_release");
    check(manager.release_block(id), "first_release_succeeds");

    check(!manager.release_block(id), "double_release_is_rejected");

    check(manager.reference_count(id) == 0, "double_release_ref_count_unchanged");
    check(manager.free_block_count() == 2, "double_release_does_not_duplicate");
    check(manager.allocated_block_count() == 0, "double_release_count_unchanged");

    check_invariant(manager, "double_release_count_invariant");
}

// 非法 ID 测试
void test_invalid_id() {
    BlockManager manager(2, 4);

    const std::size_t invalid_id = manager.total_blocks();

    check(!manager.release_block(invalid_id), "invalid_id_release_rejected");
    check(!manager.is_allocated(invalid_id), "invalid_id_is_not_allocated");
    check(manager.reference_count(invalid_id) == 0, "invalid_id_ref_count_is_zero");

    check(manager.free_block_count() == 2, "invalid_release_preserves_free_count");
    check(manager.allocated_block_count() == 0, "invalid_release_preserves_allocated_count");

    check_invariant(manager, "invalid_id_count_invariant");
}

// 释放后重新分配测试
void test_reallocate_released_block() {
    BlockManager manager(2, 4);

    std::size_t first_id  = 0;
    std::size_t second_id = 0;

    check(manager.allocate_block(first_id), "allocate_before_reallocation");
    check(manager.release_block(first_id), "release_before_reallocation");

    check(manager.allocate_block(second_id), "reallocate_after_release");

    check(manager.is_allocated(second_id), "reallocated_block_is_allocated");
    check(manager.reference_count(second_id) == 1, "reallocated_block_ref_count_is_one");

    check(manager.free_block_count() == 1, "free_count_after_reallocation");
    check(manager.allocated_block_count() == 1, "allocated_count_after_reallocation");

    check_invariant(manager, "reallocation_count_invariant");
}

}  // namespace

int main() {
    test_constructor();
    test_invalid_constructor();
    test_allocate();
    test_pool_exhausted();
    test_release();
    test_retain_block();
    test_release_shared_references();
    test_retain_free_block();
    test_retain_invalid_id();
    test_double_release();
    test_invalid_id();
    test_reallocate_released_block();

    std::cout << "\n============================\n";
    std::cout << "Passed: " << passed << '\n';
    std::cout << "Failed: " << failed << '\n';
    std::cout << "============================\n";

    return failed == 0 ? 0 : 1;
}
