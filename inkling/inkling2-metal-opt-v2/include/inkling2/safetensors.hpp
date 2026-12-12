#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling2 {

enum class TensorDType : uint8_t {
    Unknown = 0,
    F32,
    BF16,
    F16,
    U8,
    F8_E4M3,
    I32,
    I64,
};

struct TensorInfo {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<uint64_t> shape;
    uint64_t file_offset = 0;  // Absolute byte offset from start of safetensors file
    uint64_t byte_size = 0;
};

// Zero-copy mmap reader for model-00001-of-00001.safetensors.
// Never duplicates weight storage on disk or in RAM.
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    bool is_open() const noexcept { return mapped_ != nullptr; }
    const uint8_t* data() const noexcept { return mapped_; }
    uint64_t file_size() const noexcept { return file_size_; }
    uint64_t mapped_size() const noexcept { return mapped_size_; }
    uint64_t data_base_offset() const noexcept { return data_base_offset_; }

    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& require(const std::string& name) const;
    const uint8_t* tensor_bytes(const TensorInfo& info) const noexcept { return mapped_ + info.file_offset; }
    size_t num_tensors() const noexcept { return tensors_.size(); }

private:
    int fd_ = -1;
    uint8_t* mapped_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t mapped_size_ = 0;
    uint64_t data_base_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace inkling2
