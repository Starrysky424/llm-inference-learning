
#include "serving/request_manager.hpp"

#include <stdexcept>
#include <utility>

namespace serving {

std::shared_ptr<Request> RequestManager::create(RegistrationId registration_id, InferenceRequest input) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (next_request_id_ == 0) {
        throw std::overflow_error("RequestManager: RequestId space exhausted");
    }

    const RequestId request_id = next_request_id_;

    // 先构造 Request。
    // 构造失败时，两个索引都不会改变。
    auto request = std::make_shared<Request>(request_id, registration_id, std::move(input));

    // 先建立 RegistrationId -> RequestId。
    auto [connection_it, connection_created] = connection_requests_.try_emplace(registration_id);

    bool connection_id_inserted = false;

    try {
        auto [id_it, id_inserted] = connection_it->second.insert(request_id);

        if (!id_inserted) {
            throw std::logic_error("RequestManager: duplicate RequestId in connection index");
        }

        connection_id_inserted = true;

        // 再建立 RequestId -> Request。
        auto [request_it, request_inserted] = requests_.emplace(request_id, request);

        if (!request_inserted) {
            throw std::logic_error("RequestManager: duplicate RequestId");
        }
    } catch (...) {
        // 回滚 RegistrationId -> RequestId。
        if (connection_id_inserted) {
            connection_it->second.erase(request_id);
        }

        // 删除本次创建的空集合。
        if (connection_created && connection_it->second.empty()) {
            connection_requests_.erase(connection_it);
        }

        throw;
    }

    // 两个索引都成功后才分配下一个 ID。
    ++next_request_id_;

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

std::vector<std::shared_ptr<Request>> RequestManager::find_by_connection_locked(RegistrationId registration_id) const {
    std::vector<std::shared_ptr<Request>> result;

    const auto connection_it = connection_requests_.find(registration_id);

    if (connection_it == connection_requests_.end()) {
        return result;
    }

    result.reserve(connection_it->second.size());

    for (const RequestId request_id : connection_it->second) {
        const auto request_it = requests_.find(request_id);

        if (request_it != requests_.end()) {
            result.push_back(request_it->second);
        }
    }

    return result;
}

std::vector<std::shared_ptr<Request>> RequestManager::find_by_connection(RegistrationId registration_id) const {
    std::lock_guard<std::mutex> lock(mutex_);

    return find_by_connection_locked(registration_id);
}

std::size_t RequestManager::cancel_by_connection(RegistrationId registration_id) {
    // 先获取请求快照。
    auto requests = find_by_connection(registration_id);

    // 不持有 Manager 锁执行 Request 状态转换。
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

    const auto request_it = requests_.find(request_id);

    if (request_it == requests_.end()) {
        return false;
    }

    const auto & request = request_it->second;

    // 非终态请求不能被移除。
    if (!request->is_terminal()) {
        return false;
    }

    // 确保资源已经释放。
    // release_resources() 允许重复调用。
    if (!request->resources_released()) {
        if (!request->release_resources() && !request->resources_released()) {
            return false;
        }
    }

    const RegistrationId registration_id = request->registration_id();

    // 删除 RequestId -> Request。
    requests_.erase(request_it);

    // 删除 RegistrationId -> RequestId。
    const auto connection_it = connection_requests_.find(registration_id);

    if (connection_it != connection_requests_.end()) {
        connection_it->second.erase(request_id);

        if (connection_it->second.empty()) {
            connection_requests_.erase(connection_it);
        }
    }

    return true;
}

void RequestManager::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto & [request_id, request] : requests_) {
        if (!request->is_terminal()) {
            request->try_cancel();
        }

        request->release_resources();
    }

    requests_.clear();
    connection_requests_.clear();
}

std::size_t RequestManager::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_.size();
}

}  // namespace serving
