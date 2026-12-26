// BioCompute native checkpoint container.
//
// Layout (all integers little-endian):
//   8 bytes   magic "BIOCKPT\x01"
//   u32       format version (BIOCOMPUTE_CHECKPOINT_FORMAT)
//   u32       reserved (0)
//   u64       header length H
//   H bytes   UTF-8 JSON header: {"format", "format_version", "biocompute",
//             "metadata": {...}, "tensors": [{"name","dtype","shape","offset",
//             "nbytes","crc32"}]}
//   padding   to a 64-byte boundary; tensor payloads follow, each 64-aligned,
//             row-major, in the listed dtype. Offsets are absolute.
// Files are written to "<path>.partial" and renamed, so an interrupted save
// never replaces a good checkpoint.
#pragma once

#include "biocompute/json.hpp"
#include "biocompute/tensor.hpp"

namespace bc {

using NamedTensors = std::vector<std::pair<std::string, Tensor>>;

void save_checkpoint(const std::string& path, const NamedTensors& tensors, const Json& metadata = Json::object());

struct TensorInfo {
    std::string name;
    DType dtype;
    Shape shape;
    uint64_t offset = 0, nbytes = 0;
    uint32_t crc32 = 0;
};

class CheckpointReader {
public:
    explicit CheckpointReader(const std::string& path);
    const Json& metadata() const { return metadata_; }
    const Json& header() const { return header_; }
    const std::vector<TensorInfo>& tensors() const { return infos_; }
    bool has(const std::string& name) const;
    // Reads, verifies the CRC and places the tensor on `device`.
    Tensor load(const std::string& name, const Device& device = cpu()) const;
    std::map<std::string, Tensor> load_all(const std::string& prefix = "", const Device& device = cpu()) const;

private:
    std::string path_;
    Json header_, metadata_;
    std::vector<TensorInfo> infos_;
};

uint32_t crc32(const void* data, size_t bytes, uint32_t seed = 0);

}  // namespace bc
