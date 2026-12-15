
#pragma once

#include "serving/request.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace serving {

// 负责管理所有活动 Request。
// 一个 RegistrationId 可以关联多个 Request。
class RequestManager {
  public:
    RequestManager() = default;

    RequestManager(const RequestManager &)             = delete;
    RequestManager & operator=(const RequestManager &) = delete;

    // 创建请求并建立 RegistrationId 映射。
    std::shared_ptr<Request> create(RegistrationId registration_id, InferenceRequest input);

    [[nodiscard]] std::shared_ptr<Request> find(RequestId request_id) const;

    // 查找某个连接对应的全部请求。
    [[nodiscard]] std::vector<std::shared_ptr<Request>> find_by_connection(RegistrationId registration_id) const;

    // 连接断开时，取消该连接关联的所有请求。
    std::size_t cancel_by_connection(RegistrationId registration_id);

    // 只有终态请求才能移除。
    // 移除时执行幂等资源释放。
    bool erase_terminal(RequestId request_id);

    [[nodiscard]] std::size_t size() const;

  private:
    mutable std::mutex mutex_;

    RequestId next_request_id_{ 1 };

    std::unordered_map<RequestId, std::shared_ptr<Request>> requests_;

    std::unordered_map<RegistrationId, std::unordered_set<RequestId>> connection_requests_;
};

}  // namespace serving
