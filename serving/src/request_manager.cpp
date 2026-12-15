
#include "serving/request_manager.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace serving {

std::shared_ptr<Request> RequestManager::create(RegistrationId registration_id, InferenceRequest input) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (next_request_id_ == 0) {
        throw std::overflow_error("Request ID space exhausted");
    }

    const RequestId request_id = next_request_id_++;

    auto request = std::make_shared<Request>(request_id, registration_id, std::move(input));

    requests_.emplace(request_id, request);

    connection_requests_[registration_id].insert(request_id);

    return request;
}

std::shared_ptr<Request> RequestManager::find(RequestId request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);

    const auto it = requests_.find(request_id);

    if (it == requests_.end()) {
        return nullptr;
    }

    return it->second;
}

std::vector<std::shared_ptr<Request>> RequestManager::find_by_connection(RegistrationId registration_id) const {
    std::vector<std::shared_ptr<Request>> result;

    std::lock_guard<std::mutex> lock(mutex_);

    const auto it = connection_requests_.find(registration_id);

    if (it == connection_requests_.end()) {
        return result;
    }

    result.reserve(it->second.size());

    for (const RequestId request_id : it->second) {
        const auto request_it = requests_.find(request_id);

        if (request_it != requests_.end()) {
            result.push_back(request_it->second);
        }
    }

    return result;
}

std::size_t RequestManager::cancel_by_connection(RegistrationId registration_id) {
    // 先获取 shared_ptr 快照。
    // 不持有 Manager 锁执行 Request 状态转换。
    auto requests = find_by_connection(registration_id);

    std::size_t cancelled_count = 0;

    for (const auto & request : requests) {
        if (request->try_cancel()) {
            ++cancelled_count;
        }
    }

    return cancelled_count;
}

bool RequestManager::erase_terminal(RequestId request_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    const auto it = requests_.find(request_id);

    if (it == requests_.end()) {
        return false;
    }

    const auto & request = it->second;

    // 非终态请求不能提前移除。
    if (!request->is_terminal()) {
        return false;
    }

    // 释放请求持有的资源。
    // release_resources() 本身也是幂等的。
    request->release_resources();

    const RegistrationId registration_id = request->registration_id();

    requests_.erase(it);

    const auto connection_it = connection_requests_.find(registration_id);

    if (connection_it != connection_requests_.end()) {
        connection_it->second.erase(request_id);

        if (connection_it->second.empty()) {
            connection_requests_.erase(connection_it);
        }
    }

    return true;
}

std::size_t RequestManager::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_.size();
}

}  // namespace serving
