#include "block_manager.hpp"
#include "block_table.hpp"
#include "kv_cache.hpp"

#include <iostream>
#include <string>
#include <vector>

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

void test_logical_position_to_physical_slot() {
    KVCache cache(8, 100);

    for (std::size_t i = 0; i < 8; ++i) {
        cache.append({ static_cast<float>(i), static_cast<float>(i + 1) },
                     { static_cast<float>(i + 10), static_cast<float>(i + 11) });
    }

    // 保留逻辑位置 0、3、5、7。
    cache.retain_tokens({ 0, 3, 5, 7 });

    check(cache.get_current_length() == 4, "compressed_cache_length");

    const std::vector<std::size_t> expected_positions = { 0, 3, 5, 7 };

    for (std::size_t slot = 0; slot < expected_positions.size(); ++slot) {
        check(cache.get_token_position(slot) == expected_positions[slot],
              "slot_to_logical_position_" + std::to_string(slot));

        auto mapped_slot = cache.find_physical_slot(expected_positions[slot]);

        check(mapped_slot.has_value() && *mapped_slot == slot,
              "logical_position_to_slot_" + std::to_string(expected_positions[slot]));
    }

    check(!cache.find_physical_slot(1).has_value(), "removed_position_not_found");
}

void test_block_mapping_after_compression() {
    KVCache cache(8);

    for (std::size_t i = 0; i < 8; ++i) {
        cache.append({ static_cast<float>(i), static_cast<float>(i + 1) },
                     { static_cast<float>(i + 10), static_cast<float>(i + 11) });
    }

    cache.retain_tokens({ 0, 3, 5, 7 });

    // Block Size = 2。
    BlockManager manager(4, 2);
    BlockTable   table(manager);

    check(table.allocate_next_block(), "allocate_block_0");
    check(table.allocate_next_block(), "allocate_block_1");

    // Logical Position 5 -> Physical Slot 2。
    const auto physical_slot = cache.find_physical_slot(5);

    check(physical_slot.has_value(), "logical_position_5_exists");

    if (!physical_slot) {
        return;
    }

    check(*physical_slot == 2, "logical_position_5_maps_to_slot_2");

    // Physical Slot 2 -> BlockTable[1] -> Offset 0。
    const auto location = table.map_physical_slot(*physical_slot);

    check(location.has_value(), "slot_2_maps_to_physical_block");

    if (location) {
        check(location->physical_block_id == table.block_ids()[1], "slot_2_maps_to_second_physical_block");

        check(location->block_offset == 0, "slot_2_block_offset_zero");
    }
}

void test_append_after_compression() {
    KVCache cache(8);

    for (std::size_t i = 0; i < 6; ++i) {
        cache.append({ static_cast<float>(i), static_cast<float>(i + 1) },
                     { static_cast<float>(i + 10), static_cast<float>(i + 11) });
    }

    cache.retain_tokens({ 2, 4, 5 });

    check(cache.get_current_length() == 3, "append_test_compressed_length");

    check(cache.get_next_token_position() == 6, "next_position_before_append");

    cache.append({ 20.0f, 21.0f }, { 30.0f, 31.0f });

    check(cache.get_current_length() == 4, "append_test_length_after_append");

    check(cache.get_token_position(3) == 6, "append_test_new_logical_position");

    const auto slot = cache.find_physical_slot(6);

    check(slot.has_value() && *slot == 3, "append_test_new_position_maps_to_slot_3");

    check(cache.sequence_metadata().next_token_position() == 7, "metadata_next_position_after_append");
}

void test_sequence_metadata() {
    KVCache cache(4, 123);

    check(cache.sequence_metadata().sequence_id() == 123, "metadata_sequence_id");

    check(cache.sequence_metadata().next_token_position() == 0, "metadata_initial_position");

    cache.append({ 1.0f }, { 2.0f });

    check(cache.sequence_metadata().next_token_position() == 1, "metadata_position_after_append");
}

}  // namespace

int main() {
    test_logical_position_to_physical_slot();
    test_block_mapping_after_compression();
    test_append_after_compression();
    test_sequence_metadata();

    std::cout << "\n============================\n";
    std::cout << "Passed: " << passed << '\n';
    std::cout << "Failed: " << failed << '\n';
    std::cout << "============================\n";

    return failed == 0 ? 0 : 1;
}
