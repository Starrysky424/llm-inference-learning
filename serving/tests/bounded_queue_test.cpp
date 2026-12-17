
#include "serving/bounded_queue.hpp"

#include <cassert>
#include <iostream>

int main() {
    serving::BoundedQueue<int> queue(2);

    assert(queue.capacity() == 2);
    assert(queue.size() == 0);

    // 队列正常入队。
    assert(queue.try_push(10));
    assert(queue.try_push(20));

    // 达到容量上限后拒绝新元素。
    assert(!queue.try_push(30));
    assert(queue.size() == 2);

    // 出队释放空间。
    auto first = queue.try_pop();

    assert(first.has_value());
    assert(*first == 10);

    assert(queue.try_push(30));

    auto second = queue.try_pop();
    auto third  = queue.try_pop();

    assert(second.has_value());
    assert(third.has_value());

    assert(*second == 20);
    assert(*third == 30);

    // 关闭后拒绝入队。
    queue.close();

    assert(queue.closed());
    assert(!queue.try_push(40));

    // 关闭且为空时，出队返回 nullopt。
    assert(!queue.try_pop().has_value());

    std::cout << "BoundedQueue test passed\n";

    return 0;
}
