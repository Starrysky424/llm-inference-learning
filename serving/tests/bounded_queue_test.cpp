
#include "serving/bounded_queue.hpp"
#include "test_common.hpp"

#include <iostream>

int main() {
    serving::BoundedQueue<int> queue(2);

    SERVING_CHECK(queue.capacity() == 2);
    SERVING_CHECK(queue.size() == 0);

    // 队列正常入队。
    SERVING_CHECK(queue.try_push(10));
    SERVING_CHECK(queue.try_push(20));

    // 达到容量上限后拒绝新元素。
    SERVING_CHECK(!queue.try_push(30));
    SERVING_CHECK(queue.size() == 2);

    // 出队释放空间。
    auto first = queue.try_pop();

    SERVING_CHECK(first.has_value());
    SERVING_CHECK(*first == 10);

    SERVING_CHECK(queue.try_push(30));

    auto second = queue.try_pop();
    auto third  = queue.try_pop();

    SERVING_CHECK(second.has_value());
    SERVING_CHECK(third.has_value());

    SERVING_CHECK(*second == 20);
    SERVING_CHECK(*third == 30);

    // 关闭后拒绝入队。
    queue.close();

    SERVING_CHECK(queue.closed());
    SERVING_CHECK(!queue.try_push(40));

    // 关闭且为空时，出队返回 nullopt。
    SERVING_CHECK(!queue.try_pop().has_value());

    std::cout << "BoundedQueue test passed\n";

    return 0;
}
