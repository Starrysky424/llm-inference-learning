
#pragma once

#include "serving/request.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace serving {

class RequestManager {
  public:
    RequestManager() = default;

    RequestManager(const RequestManager &)             = delete;
    RequestManager & operator=(const RequestManager &) = delete;

    // 创建请求并建立双向索引。
    //
    // create() 与连接关闭通知必须由所属 EventLoop 串行调用。
    // RegistrationId 表示一次连接注册身份，而不是 fd。
    std::shared_ptr<Request> create(RegistrationId registration_id, InferenceRequest input);

    [[nodiscard]] std::shared_ptr<Request> find(RequestId request_id) const;

    [[nodiscard]] std::vector<std::shared_ptr<Request>> find_by_connection(RegistrationId registration_id) const;

    // 取消指定连接关联的全部非终态请求。
    std::size_t cancel_by_connection(RegistrationId registration_id);

    // 移除终态请求并释放其资源。
    bool erase_terminal(RequestId request_id);

    // 停服收尾：确保所有请求进入终态、释放资源并清空索引。
    void shutdown();

    [[nodiscard]] std::size_t size() const;

  private:
    // 调用者必须持有 mutex_。
    [[nodiscard]] std::vector<std::shared_ptr<Request>> find_by_connection_locked(RegistrationId registration_id) const;

  private:
    mutable std::mutex mutex_;

    RequestId next_request_id_{ 1 };

    // RequestId -> Request
    std::unordered_map<RequestId, std::shared_ptr<Request>> requests_;

    // RegistrationId -> RequestId 集合
    std::unordered_map<RegistrationId, std::unordered_set<RequestId>> connection_requests_;
};

}  // namespace serving
