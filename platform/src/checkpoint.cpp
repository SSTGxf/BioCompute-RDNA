#include "biocompute/checkpoint.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace bc {

namespace {
constexpr char kMagic[8] = {'B', 'I', 'O', 'C', 'K', 'P', 'T', '\x01'};

const std::array<uint32_t, 256>& crc_table() {
    static std::array<uint32_t, 256> t = [] {
        std::array<uint32_t, 256> a{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
            a[i] = c;
        }
        return a;
    }();
    return t;
}

void put_u32(std::ofstream& f, uint32_t v) {
    uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    f.write(reinterpret_cast<char*>(b), 4);
}
void put_u64(std::ofstream& f, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        char c = char(uint8_t(v >> (8 * i)));
        f.write(&c, 1);
    }
}
uint64_t get_le(const uint8_t* p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
uint64_t align64(uint64_t v) { return (v + 63) / 64 * 64; }

std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", v);
    return buf;
}
}  // namespace

uint32_t crc32(const void* data, size_t bytes, uint32_t seed) {
    uint32_t c = ~seed;
    auto p = static_cast<const uint8_t*>(data);
    const auto& t = crc_table();
    for (size_t i = 0; i < bytes; ++i) c = t[(c ^ p[i]) & 0xffu] ^ (c >> 8);
    return ~c;
}

void save_checkpoint(const std::string& path, const NamedTensors& tensors, const Json& metadata) {
    // Download every tensor first so a device error cannot leave a half file.
    std::vector<std::vector<uint8_t>> payloads;
    Json list = Json::array();
    std::map<std::string, bool> names;
    for (const auto& [name, t] : tensors) {
        BC_CHECK(t.defined(), InvalidArgument, "checkpoint tensor '" + name + "' is undefined");
        BC_CHECK(!names.count(name), InvalidArgument, "duplicate checkpoint tensor name '" + name + "'");
        names[name] = true;
        payloads.push_back(t.detach().to_bytes());
    }
    // Header offsets depend on header size; iterate until stable.
    uint64_t header_guess = 0;
    std::string header;
    for (int pass = 0; pass < 4; ++pass) {
        uint64_t data_start = align64(24 + header_guess);
        uint64_t off = data_start;
        Json j = Json::object();
        j["format"] = "biocompute-checkpoint";
        j["format_version"] = int64_t(BIOCOMPUTE_CHECKPOINT_FORMAT);
        j["biocompute"] = kVersion;
        j["metadata"] = metadata.is_null() ? Json::object() : metadata;
        Json tl = Json::array();
        for (size_t i = 0; i < tensors.size(); ++i) {
            const Tensor& t = tensors[i].second;
            Json e = Json::object();
            e["name"] = tensors[i].first;
            e["dtype"] = dtype_name(t.dtype());
            Json shape = Json::array();
            for (auto d : t.shape()) shape.push_back(d);
            e["shape"] = shape;
            e["offset"] = off;
            e["nbytes"] = uint64_t(payloads[i].size());
            e["crc32"] = hex32(crc32(payloads[i].data(), payloads[i].size()));
            tl.push_back(e);
            off = align64(off + payloads[i].size());
        }
        j["tensors"] = tl;
        header = j.dump();
        if (header.size() == header_guess) break;
        header_guess = header.size();
    }
    std::string partial = path + ".partial";
    {
        std::ofstream f(partial, std::ios::binary | std::ios::trunc);
        BC_CHECK(bool(f), Io, "cannot write checkpoint " + partial);
        f.write(kMagic, 8);
        put_u32(f, BIOCOMPUTE_CHECKPOINT_FORMAT);
        put_u32(f, 0);
        put_u64(f, header.size());
        f.write(header.data(), std::streamsize(header.size()));
        uint64_t pos = 24 + header.size();
        auto pad_to = [&](uint64_t target) {
            static const char zeros[64] = {};
            while (pos < target) {
                uint64_t n = std::min<uint64_t>(64, target - pos);
                f.write(zeros, std::streamsize(n));
                pos += n;
            }
        };
        for (auto& p : payloads) {
            pad_to(align64(pos));
            f.write(reinterpret_cast<const char*>(p.data()), std::streamsize(p.size()));
            pos += p.size();
        }
        f.flush();
        BC_CHECK(bool(f), Io, "failed writing checkpoint " + partial + " (disk full?)");
    }
    std::error_code ec;
    std::filesystem::rename(partial, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(partial, path, ec);
    }
    BC_CHECK(!ec, Io, "cannot move checkpoint into place: " + ec.message());
}

CheckpointReader::CheckpointReader(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    BC_CHECK(bool(f), Io, "cannot open checkpoint " + path);
    uint8_t head[24];
    f.read(reinterpret_cast<char*>(head), 24);
    BC_CHECK(f.gcount() == 24 && std::memcmp(head, kMagic, 8) == 0, Io, path + " is not a BioCompute checkpoint");
    uint32_t version = uint32_t(get_le(head + 8, 4));
    BC_CHECK(version >= 1 && version <= BIOCOMPUTE_CHECKPOINT_FORMAT, VersionMismatch,
             "checkpoint format " + std::to_string(version) + " is newer than this BioCompute (" +
                 std::to_string(BIOCOMPUTE_CHECKPOINT_FORMAT) + ")");
    uint64_t len = get_le(head + 16, 8);
    BC_CHECK(len < (uint64_t(1) << 30), Io, "checkpoint header too large");
    std::string text(size_t(len), '\0');
    f.read(text.data(), std::streamsize(len));
    BC_CHECK(uint64_t(f.gcount()) == len, Io, "truncated checkpoint header");
    header_ = Json::parse(text);
    metadata_ = header_["metadata"];
    const Json& list = header_["tensors"];
    for (size_t i = 0; i < list.size(); ++i) {
        const Json& e = list[i];
        TensorInfo info;
        info.name = e.get("name", std::string());
        info.dtype = dtype_from_name(e.get("dtype", std::string()));
        for (size_t k = 0; k < e["shape"].size(); ++k) info.shape.push_back(e["shape"][k].as_int());
        info.offset = uint64_t(e.get_int("offset", 0));
        info.nbytes = uint64_t(e.get_int("nbytes", 0));
        info.crc32 = uint32_t(std::stoul(e.get("crc32", std::string("0")), nullptr, 16));
        BC_CHECK(info.nbytes == uint64_t(numel(info.shape)) * dtype_size(info.dtype), Io,
                 "checkpoint entry '" + info.name + "' has inconsistent size");
        infos_.push_back(info);
    }
}

bool CheckpointReader::has(const std::string& name) const {
    for (const auto& i : infos_)
        if (i.name == name) return true;
    return false;
}

Tensor CheckpointReader::load(const std::string& name, const Device& device) const {
    for (const auto& info : infos_) {
        if (info.name != name) continue;
        std::ifstream f(path_, std::ios::binary);
        f.seekg(std::streamoff(info.offset));
        std::vector<uint8_t> buf(static_cast<size_t>(info.nbytes));
        f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
        BC_CHECK(uint64_t(f.gcount()) == info.nbytes, Io, "truncated checkpoint payload for '" + name + "'");
        BC_CHECK(crc32(buf.data(), buf.size()) == info.crc32, Io, "checksum mismatch for '" + name + "' in " + path_);
        return from_data(buf.data(), info.shape, info.dtype, TensorOptions(device).with_dtype(info.dtype));
    }
    fail(ErrorCode::InvalidArgument, "checkpoint has no tensor '" + name + "'");
}

std::map<std::string, Tensor> CheckpointReader::load_all(const std::string& prefix, const Device& device) const {
    std::map<std::string, Tensor> out;
    for (const auto& info : infos_)
        if (info.name.compare(0, prefix.size(), prefix) == 0) out[info.name.substr(prefix.size())] = load(info.name, device);
    return out;
}

}  // namespace bc
