#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T> class Device {
    T* ptr = nullptr;

public:
    explicit Device(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    T* data() { return ptr; }
    const T* data() const { return ptr; }
};
