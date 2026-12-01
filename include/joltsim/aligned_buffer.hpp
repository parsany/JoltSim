#pragma once

#include <cstddef>
#include <cstring>
#include <new>
#include <utility>

namespace joltsim {

/// 64-byte aligned contiguous buffer (non-throwing allocation, ready for CUDA pinned host memory).
template <typename T, std::size_t Alignment = 64>
class AlignedBuffer {
public:
    static constexpr std::size_t kAlignment =
        Alignment > alignof(T) ? Alignment : alignof(T);

    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    ~AlignedBuffer() { reset(); }

    void reset() noexcept {
        if (data_ != nullptr) {
            ::operator delete[](data_, std::align_val_t(kAlignment));
            data_ = nullptr;
            size_ = 0;
        }
    }

    [[nodiscard]] bool allocate(std::size_t count) noexcept {
        reset();
        if (count == 0) {
            return true;
        }
        if (count > (static_cast<std::size_t>(-1) / sizeof(T))) {
            return false;
        }
        void* raw = ::operator new[](count * sizeof(T), std::align_val_t(kAlignment), std::nothrow);
        if (raw == nullptr) {
            return false;
        }
        data_ = static_cast<T*>(raw);
        size_ = count;
        std::memset(data_, 0, count * sizeof(T));
        return true;
    }

    void zero() noexcept {
        if (data_ != nullptr && size_ > 0) {
            std::memset(data_, 0, size_ * sizeof(T));
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](std::size_t idx) noexcept { return data_[idx]; }
    const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace joltsim
