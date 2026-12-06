#include "block_table.hpp"

#include <iostream>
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

void test_allocate() {
    BlockManager manager(5, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "allocate_first_block");
    check(request.allocate_next_block(), "allocate_second_block");

    check(request.block_count() == 2, "block_table_size");
    check(manager.allocated_block_count() == 2, "manager_allocated_count");

    check(manager.reference_count(request.block_ids()[0]) == 1, "first_block_ref_count");
    check(manager.reference_count(request.block_ids()[1]) == 1, "second_block_ref_count");
}

void test_map_physical_slot() {
    BlockManager manager(10, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "map_allocate_first");
    check(request.allocate_next_block(), "map_allocate_second");
    check(request.allocate_next_block(), "map_allocate_third");

    auto location = request.map_physical_slot(5);

    check(location.has_value(), "map_physical_slot_success");

    if (location) {
        check(location->physical_block_id == request.block_ids()[1], "map_physical_slot_block");

        check(location->block_offset == 1, "map_physical_slot_offset");
    }
}

void test_block_boundary() {
    BlockManager manager(10, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "boundary_allocate_first");
    check(request.allocate_next_block(), "boundary_allocate_second");

    auto location0 = request.map_physical_slot(0);
    auto location3 = request.map_physical_slot(3);
    auto location4 = request.map_physical_slot(4);
    auto location7 = request.map_physical_slot(7);
    auto location8 = request.map_physical_slot(8);

    check(location0.has_value(), "slot_0_exists");
    check(location3.has_value(), "slot_3_exists");
    check(location4.has_value(), "slot_4_exists");
    check(location7.has_value(), "slot_7_exists");
    check(!location8.has_value(), "slot_8_not_allocated");

    if (location0 && location3 && location4 && location7) {
        check(location0->physical_block_id == request.block_ids()[0], "slot_0_first_block");
        check(location0->block_offset == 0, "slot_0_offset");

        check(location3->physical_block_id == request.block_ids()[0], "slot_3_first_block");
        check(location3->block_offset == 3, "slot_3_offset");

        check(location4->physical_block_id == request.block_ids()[1], "slot_4_second_block");
        check(location4->block_offset == 0, "slot_4_offset");

        check(location7->physical_block_id == request.block_ids()[1], "slot_7_second_block");
        check(location7->block_offset == 3, "slot_7_offset");
    }
}

void test_unallocated_physical_block() {
    BlockManager manager(5, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "unallocated_test_allocate");

    auto location = request.map_physical_slot(4);

    check(!location.has_value(), "unallocated_physical_block_returns_empty");
}

void test_pool_exhausted() {
    BlockManager manager(2, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "first_block_success");
    check(request.allocate_next_block(), "second_block_success");

    check(!request.allocate_next_block(), "third_block_fails");

    check(request.block_count() == 2, "table_count_after_exhaustion");
    check(manager.allocated_block_count() == 2, "manager_count_after_exhaustion");
    check(manager.free_block_count() == 0, "manager_free_count_after_exhaustion");
}

void test_two_requests() {
    BlockManager manager(10, 4);

    BlockTable request_a(manager);
    BlockTable request_b(manager);

    check(request_a.allocate_next_block(), "request_a_allocate");
    check(request_b.allocate_next_block(), "request_b_allocate");

    check(request_a.block_ids()[0] != request_b.block_ids()[0], "two_requests_use_different_physical_blocks");
}

void test_shared_block_between_requests() {
    BlockManager manager(4, 4);

    BlockTable request_a(manager);
    BlockTable request_b(manager);

    check(request_a.allocate_next_block(), "shared_a_allocate_block");

    const std::size_t shared_id = request_a.block_ids()[0];

    check(manager.reference_count(shared_id) == 1, "shared_initial_ref_count");

    check(request_b.append_shared_block(shared_id), "shared_b_append_existing_block");

    check(request_b.block_count() == 1, "shared_b_block_count");
    check(request_b.block_ids()[0] == shared_id, "shared_b_uses_same_physical_block");

    check(manager.reference_count(shared_id) == 2, "shared_ref_count_after_b_append");
    check(manager.allocated_block_count() == 1, "shared_only_one_physical_block_allocated");

    check(request_a.release_all(), "shared_a_release_all");

    check(request_a.block_count() == 0, "shared_a_table_empty");
    check(manager.reference_count(shared_id) == 1, "shared_ref_count_after_a_release");

    check(manager.is_allocated(shared_id), "shared_block_still_allocated");

    auto location = request_b.map_physical_slot(0);

    check(location.has_value(), "shared_b_can_still_map_slot");

    if (location) {
        check(location->physical_block_id == shared_id, "shared_b_maps_shared_block");
        check(location->block_offset == 0, "shared_b_slot_offset");
    }

    check(request_b.release_all(), "shared_b_release_all");

    check(request_b.block_count() == 0, "shared_b_table_empty");
    check(manager.reference_count(shared_id) == 0, "shared_ref_count_after_b_release");

    check(!manager.is_allocated(shared_id), "shared_block_reclaimed");
    check(manager.allocated_block_count() == 0, "shared_no_allocated_blocks");
    check(manager.free_block_count() == 4, "shared_all_blocks_returned");
}

void test_append_invalid_shared_block() {
    BlockManager manager(3, 4);
    BlockTable   request(manager);

    check(!request.append_shared_block(0), "append_free_block_rejected");

    check(!request.append_shared_block(manager.total_blocks()), "append_invalid_block_id_rejected");

    check(request.block_count() == 0, "invalid_shared_append_table_unchanged");
    check(manager.allocated_block_count() == 0, "invalid_shared_append_allocated_unchanged");
    check(manager.free_block_count() == 3, "invalid_shared_append_free_count_unchanged");
}

void test_release_all() {
    BlockManager manager(5, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "release_allocate_first");
    check(request.allocate_next_block(), "release_allocate_second");

    check(manager.allocated_block_count() == 2, "allocated_before_release");

    check(request.release_all(), "release_all_success");

    check(request.block_count() == 0, "table_empty_after_release");
    check(manager.allocated_block_count() == 0, "manager_empty_after_release");
    check(manager.free_block_count() == 5, "all_blocks_returned");
}

void test_repeated_release() {
    BlockManager manager(5, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "repeated_release_allocate");

    check(request.release_all(), "first_release_success");
    check(request.release_all(), "second_release_success");

    check(request.block_count() == 0, "table_empty_after_repeated_release");
    check(manager.allocated_block_count() == 0, "manager_empty_after_repeated_release");
}

void test_reallocate_after_release() {
    BlockManager manager(2, 4);
    BlockTable   request_a(manager);

    check(request_a.allocate_next_block(), "reallocate_first");
    check(request_a.allocate_next_block(), "reallocate_second");

    check(request_a.release_all(), "reallocate_release");

    BlockTable request_b(manager);

    check(request_b.allocate_next_block(), "reallocate_after_release");
    check(manager.allocated_block_count() == 1, "allocated_count_after_reuse");
}

void test_allocate_after_release() {
    BlockManager manager(3, 4);
    BlockTable   request(manager);

    check(request.allocate_next_block(), "reuse_allocate_first");
    check(request.allocate_next_block(), "reuse_allocate_second");

    check(request.release_all(), "reuse_release_all");

    check(request.allocate_next_block(), "allocate_again_after_release");

    check(request.block_count() == 1, "block_count_after_reallocate");
    check(manager.allocated_block_count() == 1, "manager_count_after_reallocate");

    auto location = request.map_physical_slot(0);

    check(location.has_value(), "mapping_works_after_reallocate");

    if (location) {
        check(location->block_offset == 0, "mapping_offset_after_reallocate");
    }
}

void test_destructor_release() {
    BlockManager manager(3, 4);

    {
        BlockTable request(manager);

        check(request.allocate_next_block(), "destructor_allocate_first");
        check(request.allocate_next_block(), "destructor_allocate_second");

        check(manager.allocated_block_count() == 2, "allocated_before_destructor");
    }

    check(manager.allocated_block_count() == 0, "destructor_releases_blocks");
    check(manager.free_block_count() == 3, "all_blocks_free_after_destructor");
}

void test_destructor_with_shared_block() {
    BlockManager manager(3, 4);

    BlockTable  request_b(manager);
    std::size_t shared_id = 0;

    {
        BlockTable request_a(manager);

        check(request_a.allocate_next_block(), "destructor_shared_a_allocate");

        shared_id = request_a.block_ids()[0];

        check(request_b.append_shared_block(shared_id), "destructor_shared_b_append");

        check(manager.reference_count(shared_id) == 2, "destructor_shared_ref_count_two");
    }

    check(manager.reference_count(shared_id) == 1, "destructor_shared_ref_count_one");
    check(manager.is_allocated(shared_id), "destructor_shared_block_still_allocated");

    auto location = request_b.map_physical_slot(0);

    check(location.has_value(), "destructor_shared_b_mapping_works");

    check(request_b.release_all(), "destructor_shared_b_release");
    check(!manager.is_allocated(shared_id), "destructor_shared_block_finally_released");
}

}  // namespace

int main() {
    test_allocate();
    test_map_physical_slot();
    test_block_boundary();
    test_unallocated_physical_block();
    test_pool_exhausted();
    test_two_requests();
    test_shared_block_between_requests();
    test_append_invalid_shared_block();
    test_release_all();
    test_repeated_release();
    test_reallocate_after_release();
    test_allocate_after_release();
    test_destructor_release();
    test_destructor_with_shared_block();

    std::cout << "\n============================\n";
    std::cout << "Passed: " << passed << '\n';
    std::cout << "Failed: " << failed << '\n';
    std::cout << "============================\n";

    return failed == 0 ? 0 : 1;
}
