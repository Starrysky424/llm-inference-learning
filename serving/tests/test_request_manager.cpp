#include "serving/request_manager.hpp"
#include "test_common.hpp"

#include <memory>

namespace {

serving::InferenceRequest make_input(const char * prompt = "hello") {
    serving::InferenceRequest input;
    input.prompt         = prompt;
    input.max_new_tokens = 4;
    return input;
}

}  // namespace

int main() {
    serving::RequestManager manager;

    auto r1 = manager.create(100, make_input("one"));
    auto r2 = manager.create(100, make_input("two"));
    auto r3 = manager.create(200, make_input("three"));

    SERVING_CHECK(r1 && r2 && r3);
    SERVING_CHECK(r1->id() != r2->id());
    SERVING_CHECK(r1->registration_id() == 100);
    SERVING_CHECK(r3->registration_id() == 200);
    SERVING_CHECK(manager.size() == 3);

    SERVING_CHECK(manager.find(r1->id()) == r1);
    SERVING_CHECK(manager.find(9999) == nullptr);

    const auto by_conn = manager.find_by_connection(100);
    SERVING_CHECK(by_conn.size() == 2);

    // 取消某连接关联的全部请求，不影响其他连接。
    SERVING_CHECK(manager.cancel_by_connection(100) == 2);
    SERVING_CHECK(r1->state() == serving::RequestState::Cancelled);
    SERVING_CHECK(r2->state() == serving::RequestState::Cancelled);
    SERVING_CHECK(r3->state() == serving::RequestState::Waiting);
    SERVING_CHECK(manager.cancel_by_connection(100) == 0);

    // 非终态请求不能被移除。
    SERVING_CHECK(!manager.erase_terminal(r3->id()));
    SERVING_CHECK(manager.size() == 3);

    // 终态请求移除时释放资源并清理索引。
    SERVING_CHECK(manager.erase_terminal(r1->id()));
    SERVING_CHECK(r1->resources_released());
    SERVING_CHECK(manager.find(r1->id()) == nullptr);
    SERVING_CHECK(manager.size() == 2);
    SERVING_CHECK(manager.find_by_connection(100).size() == 1);

    SERVING_CHECK(manager.erase_terminal(r2->id()));
    SERVING_CHECK(manager.find_by_connection(100).empty());
    SERVING_CHECK(manager.size() == 1);

    // 重复移除幂等。
    SERVING_CHECK(!manager.erase_terminal(r2->id()));

    // 剩余请求正常完成并移除。
    SERVING_CHECK(r3->try_start());
    SERVING_CHECK(r3->try_finish({}));
    SERVING_CHECK(manager.erase_terminal(r3->id()));
    SERVING_CHECK(manager.size() == 0);
    SERVING_CHECK(manager.find_by_connection(200).empty());

    // shutdown：未终态请求进入终态并释放资源，索引清空。
    {
        serving::RequestManager shutdown_manager;

        auto a = shutdown_manager.create(300, make_input("a"));
        auto b = shutdown_manager.create(300, make_input("b"));

        SERVING_CHECK(a->try_start());

        shutdown_manager.shutdown();

        SERVING_CHECK(a->state() == serving::RequestState::Cancelled);
        SERVING_CHECK(b->state() == serving::RequestState::Cancelled);
        SERVING_CHECK(a->resources_released());
        SERVING_CHECK(b->resources_released());
        SERVING_CHECK(shutdown_manager.size() == 0);
        SERVING_CHECK(shutdown_manager.find_by_connection(300).empty());
    }

    std::cout << "RequestManager test passed\n";
    return 0;
}
