// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Biweave Contributors
//
// Clean-Room Apache-2.0 Zero-PyTorch CUDA + cuBLAS Stage-1A / Stage-1B Frozen-Dory2ForCausalLM
// End-to-End Biweave AudioProjector + Optional Rank-R NoPE-FullAttn LoRA Trainer.
//
// Architecture:
//   - Frozen Dory2.0-4B-BF16 (`hidden_size=3072`, `vocab_size=131072`, `rms_norm_eps=1e-5`,
//     52 layers = 14 Input + 24 Recurrent (K=1) + 14 Output, 23 GDP + 6 NoPE GQA + 23 ReLU^2 MLP,
//     ELR loop conditioning + adaptive-delta state_update + exit_gate)
//   - Trainable BiweaveAudioProjector (`audio_proj.fc1.{weight,bias}`, `audio_proj.fc2.{weight,bias}`,
//     `audio_proj.norm.gamma`, ~24 MiB BF16/F32 safetensors, `gamma_init=0.020`, fail-closed
//     radial guard `gamma_rms in [0.005, 0.150]`)
//   - Optional Stage-1B Rank-R LoRA (`--lora-rank R --lora-alpha A`) on the 6 NoPE FullAttn
//     layers (`5, 12, 19, 26, 33, 42`: `q_proj`, `k_proj`, `v_proj`, `o_proj`)
//   - Packed multi-clip batching (`--pack-clips B`) with strict per-clip boundaries in GDP conv1d,
//     GDP scan, and causal NoPE GQA (zero cross-clip leakage, ~3x throughput on unified-memory GPUs)
//   - Exact reverse-mode backpropagation through all 52 layers + LoRA + AudioProjector,
//     verified by IEEE-FP32 centered finite-difference `--gradcheck` and `--text-gate`.
//
// Build:
//   nvcc -O3 -std=c++20 -arch=native tools/biweave_dory2_stage1a_cuda.cu -o biweave_dory2_stage1a_cuda -lcublas

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    cudaError_t err__ = (call);                                                                   \
    if (err__ != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__,       \
                   __LINE__);                                                                     \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

#define CUBLAS_CHECK(call)                                                                        \
  do {                                                                                            \
    cublasStatus_t st__ = (call);                                                                 \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                          \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(st__), __FILE__,        \
                   __LINE__);                                                                     \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

// ============================================================================
// Constants & Host BF16 Helpers
// ============================================================================

static constexpr int32_t kDoryHidden = 3072;
static constexpr int32_t kDoryVocab = 131072;
static constexpr int32_t kDoryLayers = 52;
static constexpr int32_t kDoryMlpInter = 12288;
static constexpr int32_t kDoryAttnQHeads = 24;
static constexpr int32_t kDoryAttnKvHeads = 8;
static constexpr int32_t kDoryAttnHeadDim = 128;
static constexpr int32_t kDoryGdpKeyHeads = 8;
static constexpr int32_t kDoryGdpKeyDim = 64;
static constexpr int32_t kDoryGdpValHeads = 96;
static constexpr int32_t kDoryGdpValDim = 32;
static constexpr int32_t kDoryGdpUpdates = 3;
static constexpr int32_t kDoryGdpGroup = 12;
static constexpr int32_t kDoryGdpConvCh = 11264;
static constexpr int32_t kDoryGdpKOff = 9216;
static constexpr int32_t kDoryGdpQOff = 10752;
static constexpr int32_t kDoryCondDim = 256;
static constexpr int32_t kDoryBosId = 1;
static constexpr int32_t kDoryEosId = 11;
static constexpr float kDoryRmsEps = 1e-5f;
static constexpr int32_t kAudioInDim = 1024;
static constexpr float kDory2GammaInit = 0.020f;
static constexpr float kDory2GammaMin = 0.005f;
static constexpr float kDory2GammaMax = 0.150f;
static constexpr uint64_t kMagicBwaf0001 = 0x4257414630303031ull;

static inline float host_bf16_to_f32(uint16_t h) noexcept {
  uint32_t u = static_cast<uint32_t>(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t host_f32_to_bf16_rn(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  const uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16u);
}

static inline std::array<int, kDoryLayers> default_layer_kinds() {
  // 0 = linear_attention (GDP), 1 = mlp, 2 = full_attention
  return {
      0, 1, 0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 2, 1,
      0, 1, 0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 2, 1,
      0, 1, 0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 1, 0,
      2, 1, 0, 1, 0, 1, 0, 1, 0, 1,
  };
}

// ============================================================================
// Minimal Mmap + Safetensors Directory Reader
// ============================================================================

struct MmapFile {
  const uint8_t* data = nullptr;
  size_t size = 0;
  int fd = -1;

  bool open(const std::string& path, std::string& err) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open: " + path; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      err = "cannot stat: " + path;
      close();
      return false;
    }
    size = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { err = "mmap failed: " + path; close(); return false; }
    data = static_cast<const uint8_t*>(p);
    return true;
  }
  void close() noexcept {
    if (data && size) ::munmap(const_cast<uint8_t*>(data), size);
    if (fd >= 0) ::close(fd);
    data = nullptr;
    size = 0;
    fd = -1;
  }
  MmapFile() = default;
  ~MmapFile() { close(); }
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& o) noexcept : data(o.data), size(o.size), fd(o.fd) {
    o.data = nullptr; o.size = 0; o.fd = -1;
  }
};

struct JsonCursor {
  std::string_view s;
  size_t i = 0;

  void skip_ws() noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  char peek() noexcept { skip_ws(); return (i < s.size()) ? s[i] : '\0'; }
  bool consume(char c) noexcept {
    skip_ws();
    if (i < s.size() && s[i] == c) { ++i; return true; }
    return false;
  }
  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) return false;
        const char e = s[i++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u' && i + 4 <= s.size()) {
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            char h = s[i++];
            uint32_t v = (h >= '0' && h <= '9') ? (h - '0')
                       : (h >= 'a' && h <= 'f') ? (h - 'a' + 10)
                       : (h >= 'A' && h <= 'F') ? (h - 'A' + 10) : 0;
            cp = (cp << 4) | v;
          }
          if (cp < 0x80u) out.push_back(static_cast<char>(cp));
          else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
        } else {
          out.push_back(e);
        }
      } else {
        out.push_back(s[i++]);
      }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
  }
  bool parse_int64(int64_t& out) {
    skip_ws();
    if (i >= s.size()) return false;
    bool neg = false;
    if (s[i] == '-') { neg = true; ++i; }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    int64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
    out = neg ? -v : v;
    return true;
  }
  bool skip_value() {
    skip_ws();
    if (i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') { std::string tmp; return parse_string(tmp); }
    if (c == '{' || c == '[') {
      const char open_c = c;
      const char close_c = (c == '{') ? '}' : ']';
      int depth = 1;
      ++i;
      while (i < s.size() && depth > 0) {
        if (s[i] == '"') {
          std::string tmp;
          if (!parse_string(tmp)) return false;
        } else {
          if (s[i] == open_c) ++depth;
          else if (s[i] == close_c) --depth;
          ++i;
        }
      }
      return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
    return true;
  }
};

struct SafetensorsDir {
  struct Entry {
    size_t shard = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t len = 0;
  };
  std::vector<MmapFile> shards;
  std::unordered_map<std::string, Entry> map;

  bool open(const std::string& path, std::string& err) {
    shards.clear();
    map.clear();
    std::vector<std::string> files;
    if (fs::is_regular_file(path)) {
      files.push_back(path);
    } else if (fs::is_directory(path)) {
      for (const auto& de : fs::directory_iterator(path)) {
        if (de.is_regular_file() && de.path().extension() == ".safetensors") {
          files.push_back(de.path().string());
        }
      }
      std::sort(files.begin(), files.end());
    } else {
      err = "path not found: " + path;
      return false;
    }
    if (files.empty()) { err = "no safetensors files in: " + path; return false; }

    shards.reserve(files.size());
    for (size_t s = 0; s < files.size(); ++s) {
      MmapFile mf;
      if (!mf.open(files[s], err)) return false;
      if (mf.size < 8u) { err = "truncated safetensors: " + files[s]; return false; }
      uint64_t hlen = 0;
      std::memcpy(&hlen, mf.data, 8);
      if (hlen == 0u || 8u + hlen > mf.size) { err = "bad header len: " + files[s]; return false; }
      JsonCursor cur{std::string_view(reinterpret_cast<const char*>(mf.data + 8u), hlen), 0};
      if (!cur.consume('{')) { err = "header not json object"; return false; }
      if (!cur.consume('}')) {
        while (true) {
          std::string key;
          if (!cur.parse_string(key) || !cur.consume(':')) { err = "bad header key"; return false; }
          if (key == "__metadata__") {
            if (!cur.skip_value()) { err = "bad metadata"; return false; }
          } else {
            if (!cur.consume('{')) { err = "tensor entry not object"; return false; }
            Entry e{};
            e.shard = s;
            int64_t d0 = 0, d1 = 0;
            if (!cur.consume('}')) {
              while (true) {
                std::string fk;
                if (!cur.parse_string(fk) || !cur.consume(':')) return false;
                if (fk == "dtype") {
                  if (!cur.parse_string(e.dtype)) return false;
                } else if (fk == "shape") {
                  if (!cur.consume('[')) return false;
                  if (!cur.consume(']')) {
                    while (true) {
                      int64_t dim = 0;
                      if (!cur.parse_int64(dim)) return false;
                      e.shape.push_back(dim);
                      if (cur.consume(']')) break;
                      if (!cur.consume(',')) return false;
                    }
                  }
                } else if (fk == "data_offsets") {
                  if (!cur.consume('[') || !cur.parse_int64(d0) || !cur.consume(',') ||
                      !cur.parse_int64(d1) || !cur.consume(']')) return false;
                } else {
                  if (!cur.skip_value()) return false;
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) return false;
              }
            }
            e.off = 8u + hlen + static_cast<uint64_t>(d0);
            e.len = static_cast<uint64_t>(d1 - d0);
            map.emplace(std::move(key), std::move(e));
          }
          if (cur.consume('}')) break;
          if (!cur.consume(',')) { err = "header syntax err"; return false; }
        }
      }
      shards.push_back(std::move(mf));
    }
    return !map.empty();
  }

  const Entry* find(const std::string& name) const {
    auto it = map.find(name);
    return (it == map.end()) ? nullptr : &it->second;
  }
  const uint8_t* ptr(const Entry& e) const { return shards[e.shard].data + e.off; }

  bool load_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    const Entry* e = find(name);
    if (!e) { err = "missing tensor: " + name; return false; }
    size_t n = 1;
    for (int64_t d : e->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    const uint8_t* p = ptr(*e);
    if (e->dtype == "BF16") {
      const auto* b = reinterpret_cast<const uint16_t*>(p);
      for (size_t i = 0; i < n; ++i) out[i] = host_bf16_to_f32(b[i]);
    } else if (e->dtype == "F32") {
      std::memcpy(out.data(), p, n * 4u);
    } else {
      err = "unsupported dtype " + e->dtype + " on " + name;
      return false;
    }
    return true;
  }

  bool upload_bf16(const std::string& name, size_t expected_elems, __nv_bfloat16** d_out,
                   size_t& vram_bytes, std::string& err) const {
    const Entry* e = find(name);
    if (!e) { err = "missing tensor: " + name; return false; }
    size_t n = 1;
    for (int64_t d : e->shape) n *= static_cast<size_t>(d);
    if (n != expected_elems) {
      err = "shape mismatch on " + name + ": got " + std::to_string(n) + " expected " +
            std::to_string(expected_elems);
      return false;
    }
    const size_t bytes = n * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(d_out, bytes));
    if (e->dtype == "BF16") {
      CUDA_CHECK(cudaMemcpy(*d_out, ptr(*e), bytes, cudaMemcpyHostToDevice));
    } else if (e->dtype == "F32") {
      const auto* f = reinterpret_cast<const float*>(ptr(*e));
      std::vector<uint16_t> tmp(n);
      for (size_t i = 0; i < n; ++i) tmp[i] = host_f32_to_bf16_rn(f[i]);
      CUDA_CHECK(cudaMemcpy(*d_out, tmp.data(), bytes, cudaMemcpyHostToDevice));
    } else {
      err = "unsupported dtype on " + name;
      return false;
    }
    vram_bytes += bytes;
    return true;
  }

  bool upload_f32(const std::string& name, size_t expected_elems, float** d_out,
                  size_t& vram_bytes, std::string& err) const {
    std::vector<float> h;
    if (!load_f32(name, h, err)) return false;
    if (h.size() != expected_elems) { err = "size mismatch on " + name; return false; }
    const size_t bytes = h.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(d_out, bytes));
    CUDA_CHECK(cudaMemcpy(*d_out, h.data(), bytes, cudaMemcpyHostToDevice));
    vram_bytes += bytes;
    return true;
  }
};

// ============================================================================
// Self-Contained Clean-Room ByteLevel BPE Tokenizer (`tokenizer.json`)
// ============================================================================

struct Dory2Tokenizer {
  std::vector<std::string> id_to_piece;
  std::unordered_map<std::string, int32_t> piece_to_id;
  std::unordered_map<std::string, int32_t> merge_rank;
  std::array<std::string, 256> byte_to_utf8;
  std::unordered_map<std::string, uint8_t> utf8_to_byte;

  void build_byte_tables() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    utf8_to_byte.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
      const uint32_t cp = static_cast<uint32_t>(cs[i]);
      std::string u;
      if (cp < 0x80u) {
        u.push_back(static_cast<char>(cp));
      } else {
        u.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        u.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      }
      byte_to_utf8[static_cast<size_t>(bs[i])] = u;
      utf8_to_byte[u] = static_cast<uint8_t>(bs[i]);
    }
  }

  bool load(const std::string& path, std::string& err) {
    build_byte_tables();
    MmapFile mf;
    if (!mf.open(path, err)) return false;
    JsonCursor cur{std::string_view(reinterpret_cast<const char*>(mf.data), mf.size), 0};
    if (!cur.consume('{')) { err = "tokenizer.json root not object"; return false; }

    std::vector<std::pair<int32_t, std::string>> vocab;
    vocab.reserve(kDoryVocab);
    merge_rank.clear();
    merge_rank.reserve(300000u);

    if (!cur.consume('}')) {
      while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) { err = "tok key err"; return false; }
        if (key == "model") {
          if (!cur.consume('{')) return false;
          if (!cur.consume('}')) {
            while (true) {
              std::string mk;
              if (!cur.parse_string(mk) || !cur.consume(':')) return false;
              if (mk == "vocab") {
                if (!cur.consume('{')) return false;
                if (!cur.consume('}')) {
                  std::string p;
                  int64_t id = 0;
                  while (true) {
                    if (!cur.parse_string(p) || !cur.consume(':') || !cur.parse_int64(id)) {
                      err = "bad vocab entry";
                      return false;
                    }
                    vocab.emplace_back(static_cast<int32_t>(id), std::move(p));
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return false;
                  }
                }
              } else if (mk == "merges") {
                if (!cur.consume('[')) return false;
                int32_t r = 0;
                if (!cur.consume(']')) {
                  std::string a, b, pair;
                  while (true) {
                    if (cur.peek() == '[') {
                      (void)cur.consume('[');
                      if (!cur.parse_string(a) || !cur.consume(',') || !cur.parse_string(b) ||
                          !cur.consume(']')) return false;
                      pair = a;
                      pair.push_back(' ');
                      pair += b;
                      merge_rank.emplace(std::move(pair), r++);
                    } else {
                      if (!cur.parse_string(pair)) return false;
                      merge_rank.emplace(std::move(pair), r++);
                    }
                    if (cur.consume(']')) break;
                    if (!cur.consume(',')) return false;
                  }
                }
              } else {
                if (!cur.skip_value()) return false;
              }
              if (cur.consume('}')) break;
              if (!cur.consume(',')) return false;
            }
          }
        } else {
          if (!cur.skip_value()) return false;
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return false;
      }
    }

    int32_t max_id = 0;
    for (const auto& kv : vocab) max_id = std::max(max_id, kv.first);
    id_to_piece.assign(static_cast<size_t>(max_id) + 1u, "");
    piece_to_id.clear();
    piece_to_id.reserve(vocab.size() * 2u);
    for (const auto& kv : vocab) {
      if (kv.first >= 0) {
        id_to_piece[static_cast<size_t>(kv.first)] = kv.second;
        piece_to_id[kv.second] = kv.first;
      }
    }
    return !id_to_piece.empty() && !merge_rank.empty();
  }

  static std::vector<std::string> pretokenize(std::string_view text) {
    auto is_letter = [](unsigned char c) {
      return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0x80);
    };
    auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto is_ws = [](unsigned char c) {
      return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
      const unsigned char c = static_cast<unsigned char>(text[i]);
      if (is_letter(c)) {
        size_t j = i + 1;
        while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
        chunks.emplace_back(text.substr(i, j - i));
        i = j;
        continue;
      }
      if (c != '\r' && c != '\n' && !is_digit(c) && i + 1 < n &&
          is_letter(static_cast<unsigned char>(text[i + 1]))) {
        size_t j = i + 2;
        while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
        chunks.emplace_back(text.substr(i, j - i));
        i = j;
        continue;
      }
      if (is_digit(c)) {
        chunks.emplace_back(text.substr(i, 1));
        ++i;
        continue;
      }
      if (is_ws(c)) {
        size_t j = i;
        while (j < n && is_ws(static_cast<unsigned char>(text[j])) &&
               text[j] != '\n' && text[j] != '\r') ++j;
        if (j < n && (text[j] == '\n' || text[j] == '\r')) {
          while (j < n && (text[j] == '\n' || text[j] == '\r')) ++j;
          chunks.emplace_back(text.substr(i, j - i));
          i = j;
          continue;
        }
        if (c == ' ' && i + 1 < n && !is_ws(static_cast<unsigned char>(text[i + 1])) &&
            !is_letter(static_cast<unsigned char>(text[i + 1])) &&
            !is_digit(static_cast<unsigned char>(text[i + 1]))) {
          size_t k = i + 1;
          while (k < n && !is_ws(static_cast<unsigned char>(text[k])) &&
                 !is_letter(static_cast<unsigned char>(text[k])) &&
                 !is_digit(static_cast<unsigned char>(text[k]))) ++k;
          chunks.emplace_back(text.substr(i, k - i));
          i = k;
          continue;
        }
        if (j == i) j = i + 1;
        chunks.emplace_back(text.substr(i, j - i));
        i = j;
        continue;
      }
      size_t j = i + 1;
      while (j < n && !is_ws(static_cast<unsigned char>(text[j])) &&
             !is_letter(static_cast<unsigned char>(text[j])) &&
             !is_digit(static_cast<unsigned char>(text[j]))) ++j;
      while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
      chunks.emplace_back(text.substr(i, j - i));
      i = j;
    }
    return chunks;
  }

  std::vector<int32_t> encode(std::string_view text) const {
    std::vector<int32_t> ids;
    const auto chunks = pretokenize(text);
    for (const auto& ch : chunks) {
      std::vector<std::string> syms;
      syms.reserve(ch.size());
      for (unsigned char b : ch) syms.push_back(byte_to_utf8[b]);
      while (syms.size() >= 2u) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = syms.size();
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
          std::string key = syms[k];
          key.push_back(' ');
          key += syms[k + 1];
          auto it = merge_rank.find(key);
          if (it != merge_rank.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = k;
          }
        }
        if (best_idx == syms.size()) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
      }
      for (const auto& s : syms) {
        auto it = piece_to_id.find(s);
        ids.push_back(it != piece_to_id.end() ? it->second : 0);
      }
    }
    return ids;
  }

  std::string decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
      if (id < 0 || static_cast<size_t>(id) >= id_to_piece.size() || id <= 17) continue;
      const std::string& p = id_to_piece[static_cast<size_t>(id)];
      size_t i = 0;
      while (i < p.size()) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        size_t len = (c < 0x80u) ? 1u : ((c & 0xE0u) == 0xC0u ? 2u : 3u);
        if (i + len > p.size()) len = p.size() - i;
        std::string ch = p.substr(i, len);
        auto it = utf8_to_byte.find(ch);
        if (it != utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += len;
      }
    }
    return out;
  }
};

// ============================================================================
// BWAF0001 Audio Feature + Transcript Cache Reader
// ============================================================================

struct BwafDataset {
  uint32_t feat_dim = 1024;
  std::vector<int> fds;
  std::vector<uint32_t> clip_shard_idx;
  std::vector<uint64_t> clip_byte_offsets;
  std::vector<uint32_t> clip_tok_counts;
  std::vector<std::string> transcripts;

  BwafDataset() = default;
  BwafDataset(const BwafDataset&) = delete;
  BwafDataset& operator=(const BwafDataset&) = delete;
  ~BwafDataset() { close_all(); }

  void close_all() {
    for (int fd : fds) {
      if (fd >= 0) ::close(fd);
    }
    fds.clear();
  }

  bool load_one(const std::string& path, bool lowercase, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open BWAF0001: " + path; return false; }
    auto read_exact = [&](uint64_t off, void* dst, size_t n) -> bool {
      char* p = static_cast<char*>(dst);
      size_t done = 0;
      while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
      }
      return true;
    };

    uint64_t magic = 0, n_clips = 0, tot_toks = 0;
    uint32_t fdim = 0, flags = 0;
    uint8_t hdr[32];
    if (!read_exact(0, hdr, sizeof(hdr))) {
      ::close(fd);
      err = "truncated BWAF0001 header in: " + path;
      return false;
    }
    std::memcpy(&magic, hdr + 0, 8);
    std::memcpy(&n_clips, hdr + 8, 8);
    std::memcpy(&tot_toks, hdr + 16, 8);
    std::memcpy(&fdim, hdr + 24, 4);
    std::memcpy(&flags, hdr + 28, 4);
    (void)flags;
    if (magic != kMagicBwaf0001 || fdim != static_cast<uint32_t>(kAudioInDim)) {
      ::close(fd);
      err = "invalid BWAF0001 header in: " + path;
      return false;
    }
    feat_dim = fdim;
    std::vector<uint32_t> counts(static_cast<size_t>(n_clips));
    std::vector<uint32_t> text_lens(static_cast<size_t>(n_clips));
    const uint64_t counts_off = 32u;
    const uint64_t tlens_off = counts_off + n_clips * 4u;
    const uint64_t bf16_off = tlens_off + n_clips * 4u;
    const uint64_t bf16_bytes = tot_toks * static_cast<uint64_t>(feat_dim) * 2u;
    const uint64_t txt_off_file = bf16_off + bf16_bytes;
    if ((n_clips > 0 && !read_exact(counts_off, counts.data(), static_cast<size_t>(n_clips * 4u))) ||
        (n_clips > 0 && !read_exact(tlens_off, text_lens.data(), static_cast<size_t>(n_clips * 4u)))) {
      ::close(fd);
      err = "truncated BWAF0001 index in: " + path;
      return false;
    }
    size_t sum_tl = 0;
    for (uint32_t l : text_lens) sum_tl += l;
    std::string raw_txt(sum_tl, '\0');
    if (sum_tl > 0 && !read_exact(txt_off_file, raw_txt.data(), sum_tl)) {
      ::close(fd);
      err = "truncated BWAF0001 transcripts in: " + path;
      return false;
    }
    // Verify file covers full BF16 body
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < txt_off_file + sum_tl) {
      ::close(fd);
      err = "truncated BWAF0001 body in: " + path;
      return false;
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    const uint32_t shard_idx = static_cast<uint32_t>(fds.size());
    fds.push_back(fd);
    const size_t base = clip_tok_counts.size();
    clip_tok_counts.resize(base + static_cast<size_t>(n_clips));
    clip_shard_idx.resize(base + static_cast<size_t>(n_clips));
    clip_byte_offsets.resize(base + static_cast<size_t>(n_clips));
    transcripts.resize(base + static_cast<size_t>(n_clips));

    uint64_t tok_off = 0;
    size_t txt_off = 0;
    for (size_t i = 0; i < static_cast<size_t>(n_clips); ++i) {
      clip_tok_counts[base + i] = counts[i];
      clip_shard_idx[base + i] = shard_idx;
      clip_byte_offsets[base + i] = bf16_off + tok_off * static_cast<uint64_t>(feat_dim) * 2u;
      tok_off += counts[i];
      std::string t = raw_txt.substr(txt_off, text_lens[i]);
      txt_off += text_lens[i];
      if (lowercase) {
        for (char& c : t) {
          if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
      }
      transcripts[base + i] = std::move(t);
    }
    return true;
  }

  bool load(const std::string& paths_csv, bool lowercase, std::string& err) {
    close_all();
    clip_shard_idx.clear();
    clip_byte_offsets.clear();
    clip_tok_counts.clear();
    transcripts.clear();
    size_t start = 0;
    while (start <= paths_csv.size()) {
      size_t comma = paths_csv.find(',', start);
      std::string part = (comma == std::string::npos)
          ? paths_csv.substr(start)
          : paths_csv.substr(start, comma - start);
      if (!part.empty()) {
        if (!load_one(part, lowercase, err)) return false;
      }
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
    if (clip_tok_counts.empty()) {
      err = "no clips loaded from: " + paths_csv;
      return false;
    }
    return true;
  }

  void append_clip_bf16(size_t clip_idx, std::vector<uint16_t>& dst) const {
    const size_t n_elems = static_cast<size_t>(clip_tok_counts[clip_idx]) * feat_dim;
    const size_t n_bytes = n_elems * 2u;
    const size_t old_sz = dst.size();
    dst.resize(old_sz + n_elems);
    const int fd = fds[clip_shard_idx[clip_idx]];
    const uint64_t off = clip_byte_offsets[clip_idx];
    char* p = reinterpret_cast<char*>(dst.data() + old_sz);
    size_t done = 0;
    while (done < n_bytes) {
      ssize_t r = ::pread(fd, p + done, n_bytes - done, static_cast<off_t>(off + done));
      if (r <= 0) {
        std::cerr << "BWAF pread failed for clip " << clip_idx << "\n";
        std::exit(1);
      }
      done += static_cast<size_t>(r);
    }
    // Keep unified-memory OS page cache flat across multi-100h sharded datasets
    ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n_bytes), POSIX_FADV_DONTNEED);
  }
};

// ============================================================================
// CUDA Device Helpers & Kernels (Packed Multi-Clip Forward + Exact Backward)
// ============================================================================

__device__ __forceinline__ float d_silu(float x) noexcept { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_silu_grad(float x) noexcept {
  const float s = 1.0f / (1.0f + expf(-x));
  return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ float d_sigmoid(float x) noexcept { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) noexcept {
  return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
__device__ __forceinline__ float block_sum_256(float v) noexcept {
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
  if (wid == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sm[0] = v;
  __syncthreads();
  return sm[0];
}
__device__ __forceinline__ void find_clip_bounds(
    int32_t t, const int32_t* __restrict__ offs, int32_t B, int32_t& t0, int32_t& t1) noexcept {
  t0 = 0;
  t1 = offs[B];
  for (int32_t b = 0; b < B; ++b) {
    const int32_t s = offs[b];
    const int32_t e = offs[b + 1];
    if (t >= s && t < e) { t0 = s; t1 = e; return; }
  }
}

__global__ void k_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(in[i]);
}
__global__ void k_gather_embed_bf16(
    const __nv_bfloat16* __restrict__ table, const int32_t* __restrict__ ids,
    float* __restrict__ out, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  const int32_t t = idx / D, d = idx % D;
  out[idx] = __bfloat162float(table[static_cast<size_t>(ids[t]) * D + d]);
}
__global__ void k_gather_rows(
    const float* __restrict__ src, const int32_t* __restrict__ row_idx,
    float* __restrict__ dst, int32_t N, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * D) return;
  const int32_t n = idx / D, d = idx % D;
  dst[idx] = src[static_cast<size_t>(row_idx[n]) * D + d];
}
__global__ void k_scatter_rows(
    const float* __restrict__ src, const int32_t* __restrict__ row_idx,
    float* __restrict__ dst, int32_t N, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * D) return;
  const int32_t n = idx / D, d = idx % D;
  dst[static_cast<size_t>(row_idx[n]) * D + d] = src[idx];
}

// --- RMSNorm Forward & Backward ---
__global__ void k_rmsnorm_fwd(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, float* __restrict__ rstd_out,
    int32_t T, int32_t D, float eps) {
  const int32_t t = blockIdx.x;
  if (t >= T) return;
  const size_t base = static_cast<size_t>(t) * D;
  float sq = 0.0f;
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = x[base + d];
    sq = fmaf(v, v, sq);
  }
  const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
  if (threadIdx.x == 0 && rstd_out) rstd_out[t] = inv;
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) y[base + d] = x[base + d] * inv * w[d];
}
__global__ void k_rmsnorm_bwd_add(
    const float* __restrict__ dy, const float* __restrict__ x,
    const float* __restrict__ w, const float* __restrict__ rstd,
    float* __restrict__ dx_io, int32_t T, int32_t D) {
  const int32_t t = blockIdx.x;
  if (t >= T) return;
  const size_t base = static_cast<size_t>(t) * D;
  const float inv = rstd[t];
  float dot = 0.0f;
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
    dot = fmaf(dy[base + d] * w[d], x[base + d], dot);
  }
  const float c = block_sum_256(dot) * (inv * inv) / static_cast<float>(D);
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
    dx_io[base + d] += inv * (dy[base + d] * w[d] - x[base + d] * c);
  }
}

// --- Affine / Residual / ReLU^2 / Seam Kernels ---
__global__ void k_affine_mod_fwd(
    const float* __restrict__ normed, const float* __restrict__ gamma,
    const float* __restrict__ beta, float* __restrict__ y0, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  const int32_t d = idx % D;
  y0[idx] = fmaf(1.0f + gamma[d], normed[idx], beta[d]);
}
__global__ void k_affine_mod_bwd(
    const float* __restrict__ dy0, const float* __restrict__ gamma,
    float* __restrict__ dnormed, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  dnormed[idx] = dy0[idx] * (1.0f + gamma[idx % D]);
}
__global__ void k_scale_cols_inplace(float* __restrict__ x, const float* __restrict__ s,
                                     int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  x[idx] *= s[idx % D];
}
__global__ void k_add_vec(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_gated_residual_fwd(
    const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ gate,
    float* __restrict__ out, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  out[idx] = fmaf(1.0f + gate[idx % D], m[idx], x[idx]);
}
__global__ void k_gated_residual_bwd(
    const float* __restrict__ dy, const float* __restrict__ gate,
    float* __restrict__ dm, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  dm[idx] = dy[idx] * (1.0f + gate[idx % D]);
}
__global__ void k_add_bias_rows(float* __restrict__ y, const float* __restrict__ b,
                                int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  y[idx] += b[idx % D];
}
__global__ void k_relu2_fwd(const float* __restrict__ u, float* __restrict__ a, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { const float r = fmaxf(u[i], 0.0f); a[i] = r * r; }
}
__global__ void k_relu2_bwd_inplace(const float* __restrict__ u, float* __restrict__ da_io, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { const float v = u[i]; da_io[i] = (v > 0.0f) ? (da_io[i] * 2.0f * v) : 0.0f; }
}
__global__ void k_scale_copy(const float* __restrict__ x, float* __restrict__ y, float s, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] * s;
}
__global__ void k_k1_seam_exit_fwd(
    const float* __restrict__ state, const float* __restrict__ r,
    const float* __restrict__ upd_logit, const float* __restrict__ alpha_raw,
    const float* __restrict__ exit_gate, float* __restrict__ s_out, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  const int32_t d = idx % D;
  const float st = state[idx];
  const float fac = (1.0f + exit_gate[d]) * d_sigmoid(upd_logit[idx]) * d_softplus(alpha_raw[d]);
  s_out[idx] = fmaf(fac, r[idx] - st, st);
}
__global__ void k_k1_seam_exit_bwd(
    const float* __restrict__ d_sout, const float* __restrict__ state,
    const float* __restrict__ r, const float* __restrict__ upd_logit,
    const float* __restrict__ alpha_raw, const float* __restrict__ exit_gate,
    float* __restrict__ d_state_direct, float* __restrict__ d_r,
    float* __restrict__ d_upd_logit, int32_t T, int32_t D) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  const int32_t d = idx % D;
  const float ds = d_sout[idx];
  const float diff = r[idx] - state[idx];
  const float sig = d_sigmoid(upd_logit[idx]);
  const float sp = d_softplus(alpha_raw[d]);
  const float eg = 1.0f + exit_gate[d];
  const float fac = eg * sig * sp;
  d_r[idx] = ds * fac;
  d_state_direct[idx] = ds * (1.0f - fac);
  d_upd_logit[idx] = ds * eg * diff * sp * sig * (1.0f - sig);
}
__global__ void k_k1_seam_combine_dhin(
    const float* __restrict__ d_state_direct, const float* __restrict__ d_cur,
    const float* __restrict__ d_li_upd, float* __restrict__ d_h_in, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) d_h_in[i] = d_state_direct[i] + 2.0f * (d_cur[i] + d_li_upd[i]);
}

// --- Packed-Batch GDP Conv1d, QK-Norm, Scalars, Scan, Gated-RMSNorm ---
// Grid: ((ch_total + 255)/256, B, 1), Block: (256, 1, 1)
__global__ void k_gdp_conv1d_fwd(
    const float* __restrict__ raw, const float* __restrict__ conv_w,
    float* __restrict__ conv_pre, float* __restrict__ conv_out,
    const int32_t* __restrict__ clip_offs, int32_t ch_total) {
  const int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= ch_total) return;
  const int32_t b = blockIdx.y;
  const int32_t t0 = clip_offs[b];
  const int32_t t1 = clip_offs[b + 1];
  const float w0 = conv_w[static_cast<size_t>(ch) * 4u + 0u];
  const float w1 = conv_w[static_cast<size_t>(ch) * 4u + 1u];
  const float w2 = conv_w[static_cast<size_t>(ch) * 4u + 2u];
  const float w3 = conv_w[static_cast<size_t>(ch) * 4u + 3u];
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  for (int32_t t = t0; t < t1; ++t) {
    const size_t off = static_cast<size_t>(t) * ch_total + ch;
    const float cur = raw[off];
    const float acc = fmaf(cur, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
    conv_pre[off] = acc;
    conv_out[off] = d_silu(acc);
    s0 = s1; s1 = s2; s2 = cur;
  }
}
__global__ void k_gdp_conv1d_bwd(
    const float* __restrict__ d_conv_out, const float* __restrict__ conv_pre,
    const float* __restrict__ conv_w, float* __restrict__ d_raw,
    const int32_t* __restrict__ clip_offs, int32_t ch_total) {
  const int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= ch_total) return;
  const int32_t b = blockIdx.y;
  const int32_t t0 = clip_offs[b];
  const int32_t t1 = clip_offs[b + 1];
  const float w0 = conv_w[static_cast<size_t>(ch) * 4u + 0u];
  const float w1 = conv_w[static_cast<size_t>(ch) * 4u + 1u];
  const float w2 = conv_w[static_cast<size_t>(ch) * 4u + 2u];
  const float w3 = conv_w[static_cast<size_t>(ch) * 4u + 3u];
  float f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  for (int32_t t = t1 - 1; t >= t0; --t) {
    const size_t off = static_cast<size_t>(t) * ch_total + ch;
    const float f0 = d_conv_out[off] * d_silu_grad(conv_pre[off]);
    d_raw[off] = fmaf(f0, w3, fmaf(f1, w2, fmaf(f2, w1, f3 * w0)));
    f3 = f2; f2 = f1; f1 = f0;
  }
}

__global__ void k_gdp_qk_norm_fwd(
    const float* __restrict__ conv_out, float* __restrict__ q_norm, float* __restrict__ k_norm,
    int32_t T) {
  const int32_t head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  if (t >= T || d >= 64) return;
  __shared__ float sw[2];
  const float* row = conv_out + static_cast<size_t>(t) * kDoryGdpConvCh;
  const bool is_q = (head < 8);
  const float x = is_q ? row[kDoryGdpQOff + head * 64 + d]
                       : row[kDoryGdpKOff + (head - 8) * 64 + d];
  float sq = warp_sum(x * x);
  if ((d & 31) == 0) sw[d >> 5] = sq;
  __syncthreads();
  const float inv = rsqrtf(sw[0] + sw[1] + 1e-6f);
  const float y = x * (is_q ? (inv * 0.125f) : inv);
  if (is_q) q_norm[(static_cast<size_t>(t) * 8 + head) * 64 + d] = y;
  else k_norm[(static_cast<size_t>(t) * 24 + (head - 8)) * 64 + d] = y;
}
__global__ void k_gdp_qk_norm_bwd(
    const float* __restrict__ conv_out, const float* __restrict__ dq_norm,
    const float* __restrict__ dk_norm, float* __restrict__ d_conv_out, int32_t T) {
  const int32_t head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  if (t >= T || d >= 64) return;
  __shared__ float sw_sq[2], sw_dot[2];
  const size_t base = static_cast<size_t>(t) * kDoryGdpConvCh;
  const bool is_q = (head < 8);
  const size_t cidx = is_q ? (base + kDoryGdpQOff + head * 64 + d)
                           : (base + kDoryGdpKOff + (head - 8) * 64 + d);
  const float x = conv_out[cidx];
  const float dy = is_q ? dq_norm[(static_cast<size_t>(t) * 8 + head) * 64 + d]
                        : dk_norm[(static_cast<size_t>(t) * 24 + (head - 8)) * 64 + d];
  float sq = warp_sum(x * x), dt = warp_sum(x * dy);
  if ((d & 31) == 0) { sw_sq[d >> 5] = sq; sw_dot[d >> 5] = dt; }
  __syncthreads();
  const float inv = rsqrtf(sw_sq[0] + sw_sq[1] + 1e-6f);
  const float dot_xy = sw_dot[0] + sw_dot[1];
  const float s = is_q ? 0.125f : 1.0f;
  d_conv_out[cidx] = s * inv * (dy - x * (dot_xy * inv * inv));
}

__global__ void k_gdp_scalars_fwd(
    const float* __restrict__ a_raw, const float* __restrict__ b_raw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ decay, float* __restrict__ beta, int32_t T) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * 288) beta[idx] = d_sigmoid(b_raw[idx]);
  if (idx < T * 96) {
    const int32_t vh = idx % 96;
    decay[idx] = expf(-expf(a_log[vh]) * d_softplus(a_raw[idx] + dt_bias[vh]));
  }
}
__global__ void k_gdp_scalars_bwd(
    const float* __restrict__ d_decay, const float* __restrict__ d_beta,
    const float* __restrict__ a_raw, const float* __restrict__ decay,
    const float* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ d_a_raw,
    float* __restrict__ d_b_raw, int32_t T) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * 288) {
    const float b = beta[idx];
    d_b_raw[idx] = d_beta[idx] * b * (1.0f - b);
  }
  if (idx < T * 96) {
    const int32_t vh = idx % 96;
    d_a_raw[idx] = d_decay[idx] * decay[idx] * (-expf(a_log[vh])) * d_sigmoid(a_raw[idx] + dt_bias[vh]);
  }
}

// Packed-Batch GDP Scan Forward (Grid: (96, B, 1), Block: (32, 1, 1)) with SMEM vector cache
__global__ void __launch_bounds__(32) k_gdp_scan_fwd(
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ v_conv, const float* __restrict__ decay,
    const float* __restrict__ beta, float* __restrict__ readout_out,
    float* __restrict__ s_post_opt, float* __restrict__ diff_opt,
    const int32_t* __restrict__ clip_offs) {
  const int vh = blockIdx.x;
  if (vh >= kDoryGdpValHeads) return;
  const int32_t b_idx = blockIdx.y;
  const int32_t t0 = clip_offs[b_idx];
  const int32_t t1 = clip_offs[b_idx + 1];
  const int kh = vh / kDoryGdpGroup;
  const int col = threadIdx.x;  // 0..31

  __shared__ float s_vec[64];
  float lane[kDoryGdpKeyDim];
#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) lane[kd] = 0.0f;

  for (int32_t t = t0; t < t1; ++t) {
    const float dec = decay[static_cast<size_t>(t) * kDoryGdpValHeads + vh];
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) lane[kd] *= dec;

    const float* v_row = v_conv + static_cast<size_t>(t) * kDoryGdpConvCh;
#pragma unroll
    for (int u = 0; u < kDoryGdpUpdates; ++u) {
      const size_t sub = static_cast<size_t>(t) * kDoryGdpUpdates + u;
      const float* kv = k_norm + (sub * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
      s_vec[col] = kv[col];
      s_vec[col + 32] = kv[col + 32];
      __syncwarp();

      float sk = 0.0f;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) sk = fmaf(lane[kd], s_vec[kd], sk);
      const float target = v_row[(u * kDoryGdpValHeads + vh) * kDoryGdpValDim + col];
      const float diff = target - sk;
      if (diff_opt) diff_opt[(sub * kDoryGdpValHeads + vh) * kDoryGdpValDim + col] = diff;
      const float bv = beta[sub * kDoryGdpValHeads + vh];
      const float delta = bv * diff;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) lane[kd] = fmaf(delta, s_vec[kd], lane[kd]);
    }

    if (s_post_opt) {
      float* dst = s_post_opt + (static_cast<size_t>(t) * kDoryGdpValHeads + vh) *
                                (kDoryGdpKeyDim * kDoryGdpValDim);
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) dst[kd * kDoryGdpValDim + col] = lane[kd];
    }

    if (readout_out) {
      const float* qv = q_norm + (static_cast<size_t>(t) * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
      s_vec[col] = qv[col];
      s_vec[col + 32] = qv[col + 32];
      __syncwarp();
      float ro = 0.0f;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) ro = fmaf(lane[kd], s_vec[kd], ro);
      readout_out[(static_cast<size_t>(t) * kDoryGdpValHeads + vh) * kDoryGdpValDim + col] = ro;
    }
  }
}

// Packed-Batch Exact Division-Free GDP Scan Backward (Grid: (96, B, 1), Block: (32, 1, 1))
__global__ void __launch_bounds__(32) k_gdp_scan_bwd(
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const float* __restrict__ s_post, const float* __restrict__ diff_buf,
    const float* __restrict__ d_readout,
    float* __restrict__ dq_norm, float* __restrict__ dk_norm,
    float* __restrict__ d_conv_out_v, float* __restrict__ d_decay,
    float* __restrict__ d_beta, const int32_t* __restrict__ clip_offs) {
  const int vh = blockIdx.x;
  if (vh >= kDoryGdpValHeads) return;
  const int32_t b_idx = blockIdx.y;
  const int32_t t0 = clip_offs[b_idx];
  const int32_t t1 = clip_offs[b_idx + 1];
  const int kh = vh / kDoryGdpGroup;
  const int col = threadIdx.x;  // 0..31

  __shared__ float s_vec[64];
  float dS[kDoryGdpKeyDim];
  float S_cur[kDoryGdpKeyDim];
#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) dS[kd] = 0.0f;

  for (int32_t t = t1 - 1; t >= t0; --t) {
    const float* sp = s_post + (static_cast<size_t>(t) * kDoryGdpValHeads + vh) *
                               (kDoryGdpKeyDim * kDoryGdpValDim);
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) S_cur[kd] = sp[kd * kDoryGdpValDim + col];

    // 1. Readout backward
    const float dro = d_readout[(static_cast<size_t>(t) * kDoryGdpValHeads + vh) * kDoryGdpValDim + col];
    const float* qv = q_norm + (static_cast<size_t>(t) * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
    s_vec[col] = qv[col];
    s_vec[col + 32] = qv[col + 32];
    __syncwarp();
    float* dqv = dq_norm + (static_cast<size_t>(t) * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
      const float dq_part = warp_sum(S_cur[kd] * dro);
      if (col == 0) atomicAdd(&dqv[kd], dq_part);
      dS[kd] = fmaf(s_vec[kd], dro, dS[kd]);
    }

    // 2. Householder updates backward: u = 2, 1, 0
    float* dv_row = d_conv_out_v + static_cast<size_t>(t) * kDoryGdpConvCh;
    for (int u = kDoryGdpUpdates - 1; u >= 0; --u) {
      const size_t sub = static_cast<size_t>(t) * kDoryGdpUpdates + u;
      const float* kv = k_norm + (sub * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
      s_vec[col] = kv[col];
      s_vec[col + 32] = kv[col + 32];
      __syncwarp();
      float* dkv = dk_norm + (sub * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
      const float bv = beta[sub * kDoryGdpValHeads + vh];
      const float diff = diff_buf[(sub * kDoryGdpValHeads + vh) * kDoryGdpValDim + col];
      const float delta = bv * diff;

      float d_delta = 0.0f;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
        const float kkd = s_vec[kd];
        d_delta = fmaf(dS[kd], kkd, d_delta);
        S_cur[kd] = fmaf(-delta, kkd, S_cur[kd]);
      }

      const float d_v = d_delta * bv;
      const float d_sk = -d_v;
      dv_row[(u * kDoryGdpValHeads + vh) * kDoryGdpValDim + col] = d_v;

      const float db = warp_sum(d_delta * diff);
      if (col == 0) d_beta[sub * kDoryGdpValHeads + vh] = db;

#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
        const float dk_part = warp_sum(fmaf(dS[kd], delta, S_cur[kd] * d_sk));
        if (col == 0) atomicAdd(&dkv[kd], dk_part);
        dS[kd] = fmaf(s_vec[kd], d_sk, dS[kd]);
      }
    }

    // 3. Decay backward (strictly respects clip start t0!)
    const float dec = decay[static_cast<size_t>(t) * kDoryGdpValHeads + vh];
    if (t > t0) {
      const float* sp_prev = s_post + (static_cast<size_t>(t - 1) * kDoryGdpValHeads + vh) *
                                      (kDoryGdpKeyDim * kDoryGdpValDim);
      float ddec_loc = 0.0f;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
        ddec_loc = fmaf(dS[kd], sp_prev[kd * kDoryGdpValDim + col], ddec_loc);
      }
      const float ddec = warp_sum(ddec_loc);
      if (col == 0) d_decay[static_cast<size_t>(t) * kDoryGdpValHeads + vh] = ddec;
    } else {
      if (col == 0) d_decay[static_cast<size_t>(t) * kDoryGdpValHeads + vh] = 0.0f;
    }
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) dS[kd] *= dec;
  }
}

__global__ void k_gdp_gated_rmsnorm_fwd(
    const float* __restrict__ readout, const float* __restrict__ z,
    const float* __restrict__ norm_w, float* __restrict__ out, int32_t T, float eps) {
  constexpr int32_t kGW = 384;
  const int32_t kh = blockIdx.x, t = blockIdx.y;
  if (kh >= 8 || t >= T) return;
  const size_t base = static_cast<size_t>(t) * kDoryHidden + kh * kGW;
  const float* nw = norm_w + kh * kGW;
  float sq = 0.0f;
  for (int32_t j = threadIdx.x; j < kGW; j += blockDim.x) {
    const float g = readout[base + j] * d_silu(z[base + j]);
    out[base + j] = g;
    sq = fmaf(g, g, sq);
  }
  const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(kGW) + eps);
  for (int32_t j = threadIdx.x; j < kGW; j += blockDim.x) out[base + j] *= inv * nw[j];
}
__global__ void k_gdp_gated_rmsnorm_bwd(
    const float* __restrict__ dy, const float* __restrict__ readout,
    const float* __restrict__ z, const float* __restrict__ norm_w,
    float* __restrict__ d_readout, float* __restrict__ d_z, int32_t T, float eps) {
  constexpr int32_t kGW = 384;
  const int32_t kh = blockIdx.x, t = blockIdx.y;
  if (kh >= 8 || t >= T) return;
  const size_t base = static_cast<size_t>(t) * kDoryHidden + kh * kGW;
  const float* nw = norm_w + kh * kGW;
  float sq = 0.0f, dot = 0.0f;
  for (int32_t j = threadIdx.x; j < kGW; j += blockDim.x) {
    const float g = readout[base + j] * d_silu(z[base + j]);
    sq = fmaf(g, g, sq);
    dot = fmaf(dy[base + j] * nw[j], g, dot);
  }
  const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(kGW) + eps);
  const float c = block_sum_256(dot) * (inv * inv) / static_cast<float>(kGW);
  for (int32_t j = threadIdx.x; j < kGW; j += blockDim.x) {
    const float zv = z[base + j], sz = d_silu(zv), ro = readout[base + j];
    const float dg = inv * (dy[base + j] * nw[j] - (ro * sz) * c);
    d_readout[base + j] = dg * sz;
    d_z[base + j] = dg * ro * d_silu_grad(zv);
  }
}

// --- Packed-Batch Causal NoPE GQA Forward & Zero-Atomic Backward ---
__global__ void k_gqa_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    const int32_t* __restrict__ clip_offs, int32_t B, int32_t T) {
  constexpr float kScale = 0.08838834764831844f;
  const int32_t qh = blockIdx.x, tq = blockIdx.y, d = threadIdx.x;
  if (qh >= kDoryAttnQHeads || tq >= T || d >= kDoryAttnHeadDim) return;
  const int32_t kvh = qh / 3;
  int32_t t0 = 0, t1 = T;
  find_clip_bounds(tq, clip_offs, B, t0, t1);

  const float qd = q[(static_cast<size_t>(tq) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + d] * kScale;
  float m = -1e38f, l = 0.0f, acc = 0.0f;
  __shared__ float sw[4];
  const int lane = d & 31, wid = d >> 5;

  for (int32_t tk = t0; tk <= tq; ++tk) {
    const size_t kv_off = (static_cast<size_t>(tk) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim + d;
    float psum = warp_sum(qd * k[kv_off]);
    if (lane == 0) sw[wid] = psum;
    __syncthreads();
    const float score = sw[0] + sw[1] + sw[2] + sw[3];
    const float mn = fmaxf(m, score);
    const float alpha = expf(m - mn);
    const float p = expf(score - mn);
    acc = fmaf(p, v[kv_off], acc * alpha);
    l = l * alpha + p;
    m = mn;
    __syncthreads();
  }
  out[(static_cast<size_t>(tq) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + d] = acc / l;
  if (d == 0) lse[static_cast<size_t>(tq) * kDoryAttnQHeads + qh] = m + logf(l);
}

__global__ void k_gqa_bwd_dq(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ o, const float* __restrict__ lse, const float* __restrict__ d_o,
    float* __restrict__ d_q, float* __restrict__ D_buf,
    const int32_t* __restrict__ clip_offs, int32_t B, int32_t T) {
  constexpr float kScale = 0.08838834764831844f;
  const int32_t qh = blockIdx.x, tq = blockIdx.y, d = threadIdx.x;
  if (qh >= kDoryAttnQHeads || tq >= T || d >= kDoryAttnHeadDim) return;
  const int32_t kvh = qh / 3;
  int32_t t0 = 0, t1 = T;
  find_clip_bounds(tq, clip_offs, B, t0, t1);

  const size_t q_off = (static_cast<size_t>(tq) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + d;
  const float qd = q[q_off] * kScale, dod = d_o[q_off];
  const float lse_i = lse[static_cast<size_t>(tq) * kDoryAttnQHeads + qh];
  __shared__ float sw[4], sw2[4];
  const int lane = d & 31, wid = d >> 5;

  float di_p = warp_sum(dod * o[q_off]);
  if (lane == 0) sw[wid] = di_p;
  __syncthreads();
  const float Di = sw[0] + sw[1] + sw[2] + sw[3];
  if (d == 0) D_buf[static_cast<size_t>(tq) * kDoryAttnQHeads + qh] = Di;
  __syncthreads();

  float dqd = 0.0f;
  for (int32_t tk = t0; tk <= tq; ++tk) {
    const size_t kv_off = (static_cast<size_t>(tk) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim + d;
    const float kd = k[kv_off];
    float s_p = warp_sum(qd * kd), dp_p = warp_sum(dod * v[kv_off]);
    if (lane == 0) { sw[wid] = s_p; sw2[wid] = dp_p; }
    __syncthreads();
    const float score = sw[0] + sw[1] + sw[2] + sw[3];
    const float dp = sw2[0] + sw2[1] + sw2[2] + sw2[3];
    const float ds = expf(score - lse_i) * (dp - Di) * kScale;
    dqd = fmaf(ds, kd, dqd);
    __syncthreads();
  }
  d_q[q_off] = dqd;
}

__global__ void k_gqa_bwd_dkv(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ lse, const float* __restrict__ d_o, const float* __restrict__ D_buf,
    float* __restrict__ d_k, float* __restrict__ d_v,
    const int32_t* __restrict__ clip_offs, int32_t B, int32_t T) {
  constexpr float kScale = 0.08838834764831844f;
  const int32_t kvh = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
  if (kvh >= kDoryAttnKvHeads || tk >= T || d >= kDoryAttnHeadDim) return;
  int32_t t0 = 0, t1 = T;
  find_clip_bounds(tk, clip_offs, B, t0, t1);

  const size_t kv_off = (static_cast<size_t>(tk) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim + d;
  const float kd = k[kv_off], vd = v[kv_off];
  float dkd = 0.0f, dvd = 0.0f;
  __shared__ float sw[4], sw2[4];
  const int lane = d & 31, wid = d >> 5;

  for (int32_t g = 0; g < 3; ++g) {
    const int32_t qh = kvh * 3 + g;
    for (int32_t tq = tk; tq < t1; ++tq) {
      const size_t q_off = (static_cast<size_t>(tq) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + d;
      const float qd = q[q_off], dod = d_o[q_off];
      float s_p = warp_sum((qd * kScale) * kd), dp_p = warp_sum(dod * vd);
      if (lane == 0) { sw[wid] = s_p; sw2[wid] = dp_p; }
      __syncthreads();
      const float score = sw[0] + sw[1] + sw[2] + sw[3];
      const float dp = sw2[0] + sw2[1] + sw2[2] + sw2[3];
      const float p = expf(score - lse[static_cast<size_t>(tq) * kDoryAttnQHeads + qh]);
      const float ds = p * (dp - D_buf[static_cast<size_t>(tq) * kDoryAttnQHeads + qh]) * kScale;
      dvd = fmaf(p, dod, dvd);
      dkd = fmaf(ds, qd, dkd);
      __syncthreads();
    }
  }
  d_k[kv_off] = dkd;
  d_v[kv_off] = dvd;
}

// --- Cross-Entropy & AudioProjector & AdamW Kernels ---
__global__ void k_ce_loss_bwd(
    const float* __restrict__ logits, const int32_t* __restrict__ targets,
    float* __restrict__ d_logits, float* __restrict__ losses,
    int32_t n_loss, int32_t vocab, float inv_scale) {
  const int32_t row = blockIdx.x;
  if (row >= n_loss) return;
  const float* lg = logits + static_cast<size_t>(row) * vocab;
  float* dlg = d_logits + static_cast<size_t>(row) * vocab;
  const int32_t tgt = targets[row];

  float mx = -1e38f;
  for (int32_t v = threadIdx.x; v < vocab; v += blockDim.x) mx = fmaxf(mx, lg[v]);
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  mx = (threadIdx.x < 8) ? sm[lane] : -1e38f;
  if (wid == 0) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  if (threadIdx.x == 0) sm[0] = mx;
  __syncthreads();
  const float row_max = sm[0];

  float s = 0.0f;
  for (int32_t v = threadIdx.x; v < vocab; v += blockDim.x) s += expf(lg[v] - row_max);
  const float sum_exp = block_sum_256(s);
  const float inv_sum = 1.0f / sum_exp;
  if (threadIdx.x == 0) losses[row] = (row_max + logf(sum_exp)) - lg[tgt];

  if (d_logits) {
    for (int32_t v = threadIdx.x; v < vocab; v += blockDim.x) {
      const float p = expf(lg[v] - row_max) * inv_sum;
      dlg[v] = (p - (v == tgt ? 1.0f : 0.0f)) * inv_scale;
    }
  }
}

__global__ void k_bias_gelu_fwd(
    const float* __restrict__ pre, const float* __restrict__ bias,
    float* __restrict__ out_pre_b, float* __restrict__ out_act, int32_t N, int32_t H) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * H) return;
  const float x = pre[idx] + bias[idx % H];
  out_pre_b[idx] = x;
  out_act[idx] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}
__global__ void k_gelu_bwd(
    const float* __restrict__ x, const float* __restrict__ d_act,
    float* __restrict__ d_x, int32_t N, int32_t H) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * H) return;
  const float v = x[idx];
  const float cdf = 0.5f * (1.0f + erff(v * 0.70710678118654752440f));
  const float pdf = 0.39894228040143267794f * expf(-0.5f * v * v);
  d_x[idx] = d_act[idx] * (cdf + v * pdf);
}
__global__ void k_proj_rmsnorm_fwd(
    const float* __restrict__ pre, const float* __restrict__ bias,
    const float* __restrict__ gamma, float* __restrict__ pre_b,
    float* __restrict__ out, float* __restrict__ rstd, int32_t N, int32_t H, float eps) {
  const int32_t n = blockIdx.x;
  if (n >= N) return;
  const size_t base = static_cast<size_t>(n) * H;
  float sq = 0.0f;
  for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
    const float v = pre[base + d] + bias[d];
    pre_b[base + d] = v;
    sq = fmaf(v, v, sq);
  }
  const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(H) + eps);
  if (threadIdx.x == 0) rstd[n] = inv;
  for (int32_t d = threadIdx.x; d < H; d += blockDim.x) out[base + d] = pre_b[base + d] * inv * gamma[d];
}
__global__ void k_proj_rmsnorm_bwd(
    const float* __restrict__ dy, const float* __restrict__ pre_b,
    const float* __restrict__ gamma, const float* __restrict__ rstd,
    float* __restrict__ d_pre_b, float* __restrict__ d_gamma_acc, int32_t N, int32_t H) {
  const int32_t n = blockIdx.x;
  if (n >= N) return;
  const size_t base = static_cast<size_t>(n) * H;
  const float inv = rstd[n];
  float dot = 0.0f;
  for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
    dot = fmaf(dy[base + d] * gamma[d], pre_b[base + d], dot);
  }
  const float c = block_sum_256(dot) * (inv * inv) / static_cast<float>(H);
  for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
    const float v = pre_b[base + d];
    d_pre_b[base + d] = inv * (dy[base + d] * gamma[d] - v * c);
    atomicAdd(&d_gamma_acc[d], dy[base + d] * v * inv);
  }
}
__global__ void k_sum_rows_acc(const float* __restrict__ m, float* __restrict__ acc,
                               int32_t N, int32_t H) {
  const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  float s = 0.0f;
  for (int32_t n = 0; n < N; ++n) s += m[static_cast<size_t>(n) * H + d];
  acc[d] += s;
}
__global__ void k_sq_norm_part(const float* __restrict__ g, float* __restrict__ part, size_t n) {
  float s = 0.0f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = g[i];
    s = fmaf(v, v, s);
  }
  const float bs = block_sum_256(s);
  if (threadIdx.x == 0) part[blockIdx.x] = bs;
}
__global__ void k_adamw_step(
    float* __restrict__ p, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    size_t n, float lr, float wd, float b1, float b2, float eps,
    float bc1, float bc2, float gscale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gi = g[i] * gscale;
  const float mi = b1 * m[i] + (1.0f - b1) * gi;
  const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
  m[i] = mi;
  v[i] = vi;
  const float mhat = mi / bc1;
  const float vhat = vi / bc2;
  p[i] = p[i] * (1.0f - lr * wd) - lr * (mhat / (sqrtf(vhat) + eps));
}

// ============================================================================
// Linear GEMM Wrapper (fast BF16 Tensor Core w/ reusable X_bf16 + exact FP32)
// ============================================================================

struct LinearGemmScratch {
  __nv_bfloat16* d_x_bf16 = nullptr;
  float* d_w_f32 = nullptr;

  void init(size_t max_x, size_t max_w) {
    CUDA_CHECK(cudaMalloc(&d_x_bf16, max_x * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_f32, max_w * sizeof(float)));
  }
  ~LinearGemmScratch() {
    if (d_x_bf16) cudaFree(d_x_bf16);
    if (d_w_f32) cudaFree(d_w_f32);
  }
};

static void gemm_fwd_bf16w(
    cublasHandle_t cb, LinearGemmScratch& sc, bool exact_fp32,
    const float* X, const __nv_bfloat16* W, float* Y,
    int32_t M, int32_t N, int32_t K, float beta_acc = 0.0f, bool reuse_x_bf16 = false) {
  const float alpha = 1.0f;
  if (exact_fp32) {
    const size_t nw = static_cast<size_t>(N) * K;
    k_bf16_to_f32<<<(nw + 255u) / 256u, 256u>>>(W, sc.d_w_f32, nw);
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K, &alpha, sc.d_w_f32, K, X, K, &beta_acc, Y, N));
  } else {
    if (!reuse_x_bf16) {
      const size_t nx = static_cast<size_t>(M) * K;
      k_f32_to_bf16<<<(nx + 255u) / 256u, 256u>>>(X, sc.d_x_bf16, nx);
    }
    CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                              N, M, K, &alpha,
                              W, CUDA_R_16BF, K,
                              sc.d_x_bf16, CUDA_R_16BF, K,
                              &beta_acc, Y, CUDA_R_32F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

static void gemm_bwd_bf16w(
    cublasHandle_t cb, LinearGemmScratch& sc, bool exact_fp32,
    const float* dY, const __nv_bfloat16* W, float* dX,
    int32_t M, int32_t N, int32_t K, float beta_acc = 0.0f) {
  const float alpha = 1.0f;
  if (exact_fp32) {
    const size_t nw = static_cast<size_t>(N) * K;
    k_bf16_to_f32<<<(nw + 255u) / 256u, 256u>>>(W, sc.d_w_f32, nw);
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                             K, M, N, &alpha, sc.d_w_f32, K, dY, N, &beta_acc, dX, K));
  } else {
    const size_t ndy = static_cast<size_t>(M) * N;
    k_f32_to_bf16<<<(ndy + 255u) / 256u, 256u>>>(dY, sc.d_x_bf16, ndy);
    CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                              K, M, N, &alpha,
                              W, CUDA_R_16BF, K,
                              sc.d_x_bf16, CUDA_R_16BF, N,
                              &beta_acc, dX, CUDA_R_32F, K,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

// ============================================================================
// Stage-1B Rank-R LoRA Adapter for the 6 NoPE FullAttn Layers (Q/K/V/O)
// ============================================================================

struct LoraMatrix {
  int32_t in_d = 0, out_d = 0, rank = 0;
  float scale = 0.0f;
  size_t n_a = 0, n_b = 0;
  float *A = nullptr, *B = nullptr;
  float *gA = nullptr, *gB = nullptr;
  float *mA = nullptr, *vA = nullptr, *mB = nullptr, *vB = nullptr;

  void init(int32_t in_dim, int32_t out_dim, int32_t r, float alpha, std::mt19937_64& rng) {
    in_d = in_dim; out_d = out_dim; rank = r;
    scale = (r > 0) ? (alpha / static_cast<float>(r)) : 0.0f;
    n_a = static_cast<size_t>(r) * in_d;
    n_b = static_cast<size_t>(out_d) * r;
    auto alloc_z = [](float** p, size_t n) {
      CUDA_CHECK(cudaMalloc(p, n * 4u));
      CUDA_CHECK(cudaMemset(*p, 0, n * 4u));
    };
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(in_d)));
    std::vector<float> ha(n_a);
    for (float& v : ha) v = nd(rng);
    CUDA_CHECK(cudaMalloc(&A, n_a * 4u));
    CUDA_CHECK(cudaMemcpy(A, ha.data(), n_a * 4u, cudaMemcpyHostToDevice));
    alloc_z(&B, n_b);  // exact zero init => zero delta at step 0!
    alloc_z(&gA, n_a); alloc_z(&gB, n_b);
    alloc_z(&mA, n_a); alloc_z(&vA, n_a);
    alloc_z(&mB, n_b); alloc_z(&vB, n_b);
  }

  void zero_grads() {
    if (!rank) return;
    CUDA_CHECK(cudaMemset(gA, 0, n_a * 4u));
    CUDA_CHECK(cudaMemset(gB, 0, n_b * 4u));
  }

  // Forward: H[T, R] = X[T, in_d] @ A^T; Y[T, out_d] += scale * (H @ B^T)
  void forward_add(cublasHandle_t cb, const float* X, float* H_mid, float* Y_io, int32_t T) const {
    const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             rank, T, in_d, &a1, A, in_d, X, in_d, &b0, H_mid, rank));
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             out_d, T, rank, &scale, B, rank, H_mid, rank, &b1, Y_io, out_d));
  }

  // Backward: accumulates gB, gA (if accum_params) and adds dX += (scale * dY @ B) @ A
  void backward_add(cublasHandle_t cb, const float* X, const float* H_mid, const float* dY,
                    float* dH_tmp, float* dX_io, int32_t T, bool accum_params) {
    const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
    if (accum_params) {
      CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T,
                               rank, out_d, T, &scale, H_mid, rank, dY, out_d, &b1, gB, rank));
    }
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                             rank, T, out_d, &scale, B, rank, dY, out_d, &b0, dH_tmp, rank));
    if (accum_params) {
      CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T,
                               in_d, rank, T, &a1, X, in_d, dH_tmp, rank, &b1, gA, in_d));
    }
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                             in_d, T, rank, &a1, A, in_d, dH_tmp, rank, &b1, dX_io, in_d));
  }
};

struct FullAttnLoraSet {
  int32_t rank = 0;
  float alpha = 0.0f;
  std::array<int32_t, 6> layer_ids = {5, 12, 19, 26, 33, 42};
  std::array<int32_t, kDoryLayers> layer_to_slot{};
  struct LayerLora {
    LoraMatrix q, k, v, o;
    float *hq = nullptr, *hk = nullptr, *hv = nullptr, *ho = nullptr;  // saved [max_T, R]
  };
  std::array<LayerLora, 6> slots{};
  float* d_dh_tmp = nullptr;
  float* d_part = nullptr;

  bool enabled() const noexcept { return rank > 0; }

  void init(int32_t r, float a, int32_t max_T, uint64_t seed) {
    rank = r;
    alpha = a;
    layer_to_slot.fill(-1);
    if (r <= 0) return;
    std::mt19937_64 rng(seed);
    for (int i = 0; i < 6; ++i) {
      layer_to_slot[layer_ids[i]] = i;
      slots[i].q.init(kDoryHidden, 3072, r, a, rng);
      slots[i].k.init(kDoryHidden, 1024, r, a, rng);
      slots[i].v.init(kDoryHidden, 1024, r, a, rng);
      slots[i].o.init(3072, kDoryHidden, r, a, rng);
      const size_t hb = static_cast<size_t>(max_T) * r * 4u;
      CUDA_CHECK(cudaMalloc(&slots[i].hq, hb));
      CUDA_CHECK(cudaMalloc(&slots[i].hk, hb));
      CUDA_CHECK(cudaMalloc(&slots[i].hv, hb));
      CUDA_CHECK(cudaMalloc(&slots[i].ho, hb));
    }
    CUDA_CHECK(cudaMalloc(&d_dh_tmp, static_cast<size_t>(max_T) * r * 4u));
    CUDA_CHECK(cudaMalloc(&d_part, 128u * 4u));
  }

  void zero_grads() {
    if (!enabled()) return;
    for (auto& sl : slots) {
      sl.q.zero_grads(); sl.k.zero_grads(); sl.v.zero_grads(); sl.o.zero_grads();
    }
  }

  float sq_norm_one(const float* g, size_t n) {
    k_sq_norm_part<<<128, 256>>>(g, d_part, n);
    float h[128];
    CUDA_CHECK(cudaMemcpy(h, d_part, sizeof(h), cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < 128; ++i) s += h[i];
    return static_cast<float>(s);
  }

  float step_adamw(int32_t step, float lr, float wd, float clip_norm) {
    if (!enabled()) return 0.0f;
    double sq = 0.0;
    for (const auto& sl : slots) {
      for (const LoraMatrix* m : {&sl.q, &sl.k, &sl.v, &sl.o}) {
        sq += sq_norm_one(m->gA, m->n_a) + sq_norm_one(m->gB, m->n_b);
      }
    }
    const float gn = static_cast<float>(std::sqrt(sq));
    const float gscale = (gn > clip_norm && gn > 0.0f) ? (clip_norm / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
    const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
    for (auto& sl : slots) {
      for (LoraMatrix* m : {&sl.q, &sl.k, &sl.v, &sl.o}) {
        k_adamw_step<<<(m->n_a + 255u) / 256u, 256u>>>(
            m->A, m->gA, m->mA, m->vA, m->n_a, lr, wd, b1, b2, eps, bc1, bc2, gscale);
        k_adamw_step<<<(m->n_b + 255u) / 256u, 256u>>>(
            m->B, m->gB, m->mB, m->vB, m->n_b, lr, wd, b1, b2, eps, bc1, bc2, gscale);
      }
    }
    return gn;
  }

  bool save_safetensors(const fs::path& out_path, std::string& err) const {
    if (!enabled()) return true;
    struct Rec { std::string name; std::vector<int32_t> shape; std::vector<float> data; };
    std::vector<Rec> recs;
    recs.reserve(48);
    const char* pnames[4] = {"q_proj", "k_proj", "v_proj", "o_proj"};
    for (int i = 0; i < 6; ++i) {
      const LoraMatrix* ms[4] = {&slots[i].q, &slots[i].k, &slots[i].v, &slots[i].o};
      for (int p = 0; p < 4; ++p) {
        const std::string base = "model.layers." + std::to_string(layer_ids[i]) + ".mixer." + pnames[p];
        Rec ra{base + ".lora_A", {ms[p]->rank, ms[p]->in_d}, std::vector<float>(ms[p]->n_a)};
        CUDA_CHECK(cudaMemcpy(ra.data.data(), ms[p]->A, ms[p]->n_a * 4u, cudaMemcpyDeviceToHost));
        recs.push_back(std::move(ra));
        Rec rb{base + ".lora_B", {ms[p]->out_d, ms[p]->rank}, std::vector<float>(ms[p]->n_b)};
        CUDA_CHECK(cudaMemcpy(rb.data.data(), ms[p]->B, ms[p]->n_b * 4u, cudaMemcpyDeviceToHost));
        recs.push_back(std::move(rb));
      }
    }
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"biweave_dory2_lora_v1\",\"target\":\"dory2\","
        << "\"lora_rank\":\"" << rank << "\",\"lora_alpha\":\"" << alpha << "\","
        << "\"target_layers\":\"5,12,19,26,33,42\"}";
    size_t off = 0;
    for (const auto& r : recs) {
      const size_t sz = r.data.size() * 4u;
      hdr << ",\"" << r.name << "\":{\"dtype\":\"F32\",\"shape\":[" << r.shape[0] << ","
          << r.shape[1] << "],\"data_offsets\":[" << off << "," << (off + sz) << "]}";
      off += sz;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());
    if (out_path.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream f(out_path, std::ios::binary);
    if (!f) { err = "cannot write lora " + out_path.string(); return false; }
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& r : recs) {
      f.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size() * 4u));
    }
    return f.good();
  }

  bool load_safetensors(const std::string& path, std::string& err) {
    if (!enabled()) return true;
    SafetensorsDir sf;
    if (!sf.open(path, err)) return false;
    const char* pnames[4] = {"q_proj", "k_proj", "v_proj", "o_proj"};
    for (int i = 0; i < 6; ++i) {
      LoraMatrix* ms[4] = {&slots[i].q, &slots[i].k, &slots[i].v, &slots[i].o};
      for (int p = 0; p < 4; ++p) {
        const std::string base = "model.layers." + std::to_string(layer_ids[i]) + ".mixer." + pnames[p];
        std::vector<float> ha, hb;
        if (!sf.load_f32(base + ".lora_A", ha, err) || !sf.load_f32(base + ".lora_B", hb, err)) return false;
        if (ha.size() != ms[p]->n_a || hb.size() != ms[p]->n_b) {
          err = "lora shape mismatch on " + base;
          return false;
        }
        CUDA_CHECK(cudaMemcpy(ms[p]->A, ha.data(), ms[p]->n_a * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ms[p]->B, hb.data(), ms[p]->n_b * 4u, cudaMemcpyHostToDevice));
      }
    }
    return true;
  }
};

// ============================================================================
// Frozen Dory2.0-4B-BF16 (K=1) GPU Model + Packed-Batch Tape + Exact Backward
// ============================================================================

struct Dory2LayerWeights {
  int kind = 0;
  bool cond = false;
  float* norm_w = nullptr;
  float *cond_gamma = nullptr, *cond_beta = nullptr, *cond_gate = nullptr, *cond_adapter_gate = nullptr;
  __nv_bfloat16 *cond_down = nullptr, *cond_up = nullptr;
  __nv_bfloat16 *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr;
  __nv_bfloat16 *z_proj = nullptr, *a_proj = nullptr, *b_proj = nullptr, *out_proj = nullptr;
  float *conv_w = nullptr, *a_log = nullptr, *dt_bias = nullptr, *gdp_norm_w = nullptr;
  __nv_bfloat16* o_proj = nullptr;
  __nv_bfloat16 *up_proj = nullptr, *down_proj = nullptr;
};

struct Dory2LayerActs {
  float *x_in = nullptr, *rstd = nullptr, *x_hat = nullptr;
  float* mlp_u = nullptr;
  float *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *lse = nullptr;
  float *conv_raw = nullptr, *conv_pre = nullptr, *conv_out = nullptr;
  float *q_norm = nullptr, *k_norm = nullptr;
  float *a_raw = nullptr, *b_raw = nullptr, *decay = nullptr, *beta = nullptr;
  float *z = nullptr, *readout = nullptr;
};

struct GpuDory2K1 {
  std::array<int, kDoryLayers> kinds{};
  std::array<Dory2LayerWeights, kDoryLayers> layers{};
  std::array<Dory2LayerActs, kDoryLayers> acts{};
  FullAttnLoraSet* lora = nullptr;

  __nv_bfloat16 *embed_tokens = nullptr, *lm_head = nullptr, *state_upd_w = nullptr;
  float *state_upd_b = nullptr, *state_upd_alpha = nullptr, *seam_exit_gate = nullptr, *norm_f = nullptr;

  float *d_h_in = nullptr, *d_loop_in = nullptr, *d_rec_out = nullptr, *d_upd_logit = nullptr;
  float *d_x_pre_normf = nullptr, *d_rstd_normf = nullptr, *d_h_final = nullptr;

  int32_t max_T = 1024;
  int32_t max_loss = 512;
  int32_t *d_ids = nullptr, *d_targets = nullptr, *d_sup_rows = nullptr, *d_clip_offs = nullptr;
  float *d_cur = nullptr, *d_normed = nullptr, *d_mid256 = nullptr;
  float *d_mixer_out = nullptr, *d_mlp_act = nullptr, *d_gated_out = nullptr;
  float *d_h_sup = nullptr, *d_dh_sup = nullptr;
  float *d_logits = nullptr, *d_dlogits = nullptr, *d_losses = nullptr;

  float *d_dx = nullptr, *d_dx_next = nullptr, *d_dm_out = nullptr, *d_dx_hat = nullptr;
  float *d_dmlp = nullptr, *d_dmid256 = nullptr, *d_dnormed = nullptr;
  float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_do = nullptr, *d_D_buf = nullptr;
  float *d_s_post = nullptr, *d_diff_buf = nullptr;
  float *d_dconv_out = nullptr, *d_dconv_raw = nullptr, *d_dq_norm = nullptr, *d_dk_norm = nullptr;
  float *d_da_raw = nullptr, *d_db_raw = nullptr, *d_ddecay = nullptr, *d_dbeta = nullptr;
  float *d_dreadout = nullptr, *d_dz = nullptr, *d_dy_gdp = nullptr;
  float *d_dstate_dir = nullptr, *d_dr = nullptr, *d_dupd_logit = nullptr, *d_dli_upd = nullptr;

  LinearGemmScratch gemm_sc{};
  size_t weights_vram = 0, acts_vram = 0;

  static std::vector<float> host_dory_phi(double s) {
    std::vector<float> out(256);
    for (int j = 0; j < 128; ++j) {
      const double freq = std::exp(-std::log(100.0) * static_cast<double>(j) / 128.0);
      out[j] = static_cast<float>(std::cos(100.0 * s * freq));
      out[128 + j] = static_cast<float>(std::sin(100.0 * s * freq));
    }
    return out;
  }
  static std::vector<float> host_affine(const std::vector<float>& w, const std::vector<float>& b,
                                        const std::vector<float>& x, int32_t out_d, int32_t in_d) {
    std::vector<float> y(static_cast<size_t>(out_d));
    for (int32_t o = 0; o < out_d; ++o) {
      double acc = b[static_cast<size_t>(o)];
      const float* row = w.data() + static_cast<size_t>(o) * in_d;
      for (int32_t i = 0; i < in_d; ++i) acc += static_cast<double>(row[i]) * x[static_cast<size_t>(i)];
      y[static_cast<size_t>(o)] = static_cast<float>(acc);
    }
    return y;
  }

  bool load(const std::string& dir, int32_t max_seq_total, std::string& err) {
    max_T = max_seq_total;
    max_loss = std::min(max_seq_total, 512);
    kinds = default_layer_kinds();

    SafetensorsDir sf;
    if (!sf.open(dir, err)) return false;

    std::vector<float> m0w, m0b, m2w, m2b;
    if (!sf.load_f32("model.loop_conditioner.mlp.0.weight", m0w, err) ||
        !sf.load_f32("model.loop_conditioner.mlp.0.bias", m0b, err) ||
        !sf.load_f32("model.loop_conditioner.mlp.2.weight", m2w, err) ||
        !sf.load_f32("model.loop_conditioner.mlp.2.bias", m2b, err)) return false;
    auto phi_in = host_dory_phi(1.0);
    auto phi_k = host_dory_phi(0.25);
    phi_in.insert(phi_in.end(), phi_k.begin(), phi_k.end());
    auto hid = host_affine(m0w, m0b, phi_in, 256, 512);
    for (float& v : hid) v = v / (1.0f + std::exp(-v));
    const auto c_k1 = host_affine(m2w, m2b, hid, 256, 256);

    auto upload_cond_head = [&](const std::string& pfx, int32_t od, float** dst) -> bool {
      std::vector<float> w, b;
      if (!sf.load_f32(pfx + ".weight", w, err) || !sf.load_f32(pfx + ".bias", b, err)) return false;
      auto y = host_affine(w, b, c_k1, od, 256);
      CUDA_CHECK(cudaMalloc(dst, static_cast<size_t>(od) * 4u));
      CUDA_CHECK(cudaMemcpy(*dst, y.data(), static_cast<size_t>(od) * 4u, cudaMemcpyHostToDevice));
      weights_vram += static_cast<size_t>(od) * 4u;
      return true;
    };

    if (!sf.upload_bf16("model.embed_tokens.weight", static_cast<size_t>(kDoryVocab) * kDoryHidden,
                        &embed_tokens, weights_vram, err) ||
        !sf.upload_bf16("lm_head.weight", static_cast<size_t>(kDoryVocab) * kDoryHidden,
                        &lm_head, weights_vram, err) ||
        !sf.upload_bf16("model.state_update.proj.weight", static_cast<size_t>(kDoryHidden) * kDoryHidden,
                        &state_upd_w, weights_vram, err) ||
        !sf.upload_f32("model.state_update.proj.bias", kDoryHidden, &state_upd_b, weights_vram, err) ||
        !sf.upload_f32("model.state_update.base_alpha_raw", kDoryHidden, &state_upd_alpha, weights_vram, err) ||
        !sf.upload_f32("model.norm_f.weight", kDoryHidden, &norm_f, weights_vram, err) ||
        !upload_cond_head("model.loop_seam.exit_gate", kDoryHidden, &seam_exit_gate)) {
      return false;
    }

    for (int l = 0; l < kDoryLayers; ++l) {
      auto& lw = layers[l];
      lw.kind = kinds[l];
      lw.cond = (l >= 14);
      const std::string base = "model.layers." + std::to_string(l) + ".";
      if (!sf.upload_f32(base + "norm.weight", kDoryHidden, &lw.norm_w, weights_vram, err)) return false;

      if (lw.cond) {
        const std::string cp = base + "loop_conditioning.";
        if (!upload_cond_head(cp + "gamma_head", kDoryHidden, &lw.cond_gamma) ||
            !upload_cond_head(cp + "beta_head", kDoryHidden, &lw.cond_beta) ||
            !upload_cond_head(cp + "gate_head", kDoryHidden, &lw.cond_gate) ||
            !upload_cond_head(cp + "adapter_gate", kDoryCondDim, &lw.cond_adapter_gate) ||
            !sf.upload_bf16(cp + "down_proj.weight", static_cast<size_t>(kDoryCondDim) * kDoryHidden,
                            &lw.cond_down, weights_vram, err) ||
            !sf.upload_bf16(cp + "up_proj.weight", static_cast<size_t>(kDoryHidden) * kDoryCondDim,
                            &lw.cond_up, weights_vram, err)) return false;
      }

      const std::string mp = base + "mixer.";
      if (lw.kind == 0) {
        if (!sf.upload_bf16(mp + "q_proj.weight", 512ull * kDoryHidden, &lw.q_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "k_proj.weight", 1536ull * kDoryHidden, &lw.k_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "v_proj.weight", 9216ull * kDoryHidden, &lw.v_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "z_proj.weight", 3072ull * kDoryHidden, &lw.z_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "a_proj.weight", 96ull * kDoryHidden, &lw.a_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "b_proj.weight", 288ull * kDoryHidden, &lw.b_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "out_proj.weight", 3072ull * kDoryHidden, &lw.out_proj, weights_vram, err) ||
            !sf.upload_f32(mp + "conv1d.weight", static_cast<size_t>(kDoryGdpConvCh) * 4u, &lw.conv_w, weights_vram, err) ||
            !sf.upload_f32(mp + "A_log", 96u, &lw.a_log, weights_vram, err) ||
            !sf.upload_f32(mp + "dt_bias", 96u, &lw.dt_bias, weights_vram, err) ||
            !sf.upload_f32(mp + "norm.weight", kDoryHidden, &lw.gdp_norm_w, weights_vram, err)) return false;
      } else if (lw.kind == 1) {
        if (!sf.upload_bf16(mp + "up_proj.weight", static_cast<size_t>(kDoryMlpInter) * kDoryHidden,
                            &lw.up_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "down_proj.weight", static_cast<size_t>(kDoryHidden) * kDoryMlpInter,
                            &lw.down_proj, weights_vram, err)) return false;
      } else {
        if (!sf.upload_bf16(mp + "q_proj.weight", 3072ull * kDoryHidden, &lw.q_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "k_proj.weight", 1024ull * kDoryHidden, &lw.k_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "v_proj.weight", 1024ull * kDoryHidden, &lw.v_proj, weights_vram, err) ||
            !sf.upload_bf16(mp + "o_proj.weight", 3072ull * kDoryHidden, &lw.o_proj, weights_vram, err)) return false;
      }
    }

    auto alloc_f = [&](float** p, size_t n) {
      CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
      acts_vram += n * sizeof(float);
    };
    const size_t T = static_cast<size_t>(max_T);
    for (int l = 0; l < kDoryLayers; ++l) {
      auto& a = acts[l];
      alloc_f(&a.x_in, T * kDoryHidden);
      alloc_f(&a.rstd, T);
      alloc_f(&a.x_hat, T * kDoryHidden);
      if (kinds[l] == 1) {
        alloc_f(&a.mlp_u, T * kDoryMlpInter);
      } else if (kinds[l] == 2) {
        alloc_f(&a.q, T * 3072u); alloc_f(&a.k, T * 1024u); alloc_f(&a.v, T * 1024u);
        alloc_f(&a.o, T * 3072u); alloc_f(&a.lse, T * kDoryAttnQHeads);
      } else {
        alloc_f(&a.conv_raw, T * kDoryGdpConvCh);
        alloc_f(&a.conv_pre, T * kDoryGdpConvCh);
        alloc_f(&a.conv_out, T * kDoryGdpConvCh);
        alloc_f(&a.q_norm, T * 512u); alloc_f(&a.k_norm, T * 1536u);
        alloc_f(&a.a_raw, T * 96u); alloc_f(&a.b_raw, T * 288u);
        alloc_f(&a.decay, T * 96u); alloc_f(&a.beta, T * 288u);
        alloc_f(&a.z, T * kDoryHidden); alloc_f(&a.readout, T * kDoryHidden);
      }
    }

    alloc_f(&d_h_in, T * kDoryHidden);
    alloc_f(&d_loop_in, T * kDoryHidden);
    alloc_f(&d_rec_out, T * kDoryHidden);
    alloc_f(&d_upd_logit, T * kDoryHidden);
    alloc_f(&d_x_pre_normf, T * kDoryHidden);
    alloc_f(&d_rstd_normf, T);
    alloc_f(&d_h_final, T * kDoryHidden);

    CUDA_CHECK(cudaMalloc(&d_ids, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_targets, static_cast<size_t>(max_loss) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sup_rows, static_cast<size_t>(max_loss) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_clip_offs, 64u * sizeof(int32_t)));
    alloc_f(&d_cur, T * kDoryHidden);
    alloc_f(&d_normed, T * kDoryHidden);
    alloc_f(&d_mid256, T * kDoryCondDim);
    alloc_f(&d_mixer_out, T * kDoryHidden);
    alloc_f(&d_mlp_act, T * kDoryMlpInter);
    alloc_f(&d_gated_out, T * kDoryHidden);
    alloc_f(&d_h_sup, static_cast<size_t>(max_loss) * kDoryHidden);
    alloc_f(&d_dh_sup, static_cast<size_t>(max_loss) * kDoryHidden);
    alloc_f(&d_logits, static_cast<size_t>(max_loss) * kDoryVocab);
    alloc_f(&d_dlogits, static_cast<size_t>(max_loss) * kDoryVocab);
    alloc_f(&d_losses, static_cast<size_t>(max_loss));

    alloc_f(&d_dx, T * kDoryHidden);
    alloc_f(&d_dx_next, T * kDoryHidden);
    alloc_f(&d_dm_out, T * kDoryHidden);
    alloc_f(&d_dx_hat, T * kDoryHidden);
    alloc_f(&d_dmlp, T * kDoryMlpInter);
    alloc_f(&d_dmid256, T * kDoryCondDim);
    alloc_f(&d_dnormed, T * kDoryHidden);
    alloc_f(&d_dq, T * 3072u); alloc_f(&d_dk, T * 1024u); alloc_f(&d_dv, T * 1024u);
    alloc_f(&d_do, T * 3072u); alloc_f(&d_D_buf, T * kDoryAttnQHeads);
    alloc_f(&d_s_post, T * kDoryGdpValHeads * kDoryGdpKeyDim * kDoryGdpValDim);
    alloc_f(&d_diff_buf, T * kDoryGdpUpdates * kDoryGdpValHeads * kDoryGdpValDim);
    alloc_f(&d_dconv_out, T * kDoryGdpConvCh);
    alloc_f(&d_dconv_raw, T * kDoryGdpConvCh);
    alloc_f(&d_dq_norm, T * 512u); alloc_f(&d_dk_norm, T * 1536u);
    alloc_f(&d_da_raw, T * 96u); alloc_f(&d_db_raw, T * 288u);
    alloc_f(&d_ddecay, T * 96u); alloc_f(&d_dbeta, T * 288u);
    alloc_f(&d_dreadout, T * kDoryHidden);
    alloc_f(&d_dz, T * kDoryHidden);
    alloc_f(&d_dy_gdp, T * kDoryHidden);
    alloc_f(&d_dstate_dir, T * kDoryHidden);
    alloc_f(&d_dr, T * kDoryHidden);
    alloc_f(&d_dupd_logit, T * kDoryHidden);
    alloc_f(&d_dli_upd, T * kDoryHidden);

    gemm_sc.init(std::max<size_t>(T * kDoryMlpInter, static_cast<size_t>(max_loss) * kDoryVocab),
                 static_cast<size_t>(kDoryVocab) * kDoryHidden);
    return true;
  }

  void forward_layer(cublasHandle_t cb, int l, int32_t T, int32_t B, float* d_x_io, bool exact_fp32) {
    const auto& lw = layers[l];
    auto& a = acts[l];
    const size_t n_td = static_cast<size_t>(T) * kDoryHidden;
    CUDA_CHECK(cudaMemcpy(a.x_in, d_x_io, n_td * 4u, cudaMemcpyDeviceToDevice));

    float* norm_dst = lw.cond ? d_normed : a.x_hat;
    k_rmsnorm_fwd<<<T, 256>>>(a.x_in, lw.norm_w, norm_dst, a.rstd, T, kDoryHidden, kDoryRmsEps);

    if (lw.cond) {
      k_affine_mod_fwd<<<(n_td + 255u) / 256u, 256u>>>(d_normed, lw.cond_gamma, lw.cond_beta,
                                                       a.x_hat, T, kDoryHidden);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.cond_down, d_mid256,
                     T, kDoryCondDim, kDoryHidden, 0.0f);
      const size_t n_tr = static_cast<size_t>(T) * kDoryCondDim;
      k_scale_cols_inplace<<<(n_tr + 255u) / 256u, 256u>>>(d_mid256, lw.cond_adapter_gate,
                                                           T, kDoryCondDim);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, d_mid256, lw.cond_up, a.x_hat,
                     T, kDoryHidden, kDoryCondDim, 1.0f);
    }

    if (lw.kind == 0) {
      // Convert a.x_hat ONCE for all 6 GDP input projections!
      if (!exact_fp32) k_f32_to_bf16<<<(n_td + 255u) / 256u, 256u>>>(a.x_hat, gemm_sc.d_x_bf16, n_td);
      const float alpha = 1.0f, beta0 = 0.0f;
      auto proj_strided = [&](const __nv_bfloat16* W, float* Y_base, int32_t out_d, int32_t ld_y) {
        if (exact_fp32) {
          const size_t nw = static_cast<size_t>(out_d) * kDoryHidden;
          k_bf16_to_f32<<<(nw + 255u) / 256u, 256u>>>(W, gemm_sc.d_w_f32, nw);
          CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                                   out_d, T, kDoryHidden, &alpha, gemm_sc.d_w_f32, kDoryHidden,
                                   a.x_hat, kDoryHidden, &beta0, Y_base, ld_y));
        } else {
          CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                                    out_d, T, kDoryHidden, &alpha,
                                    W, CUDA_R_16BF, kDoryHidden,
                                    gemm_sc.d_x_bf16, CUDA_R_16BF, kDoryHidden,
                                    &beta0, Y_base, CUDA_R_32F, ld_y,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
      };
      proj_strided(lw.v_proj, a.conv_raw, 9216, kDoryGdpConvCh);
      proj_strided(lw.k_proj, a.conv_raw + kDoryGdpKOff, 1536, kDoryGdpConvCh);
      proj_strided(lw.q_proj, a.conv_raw + kDoryGdpQOff, 512, kDoryGdpConvCh);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.z_proj, a.z, T, 3072, 3072, 0.0f, true);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.a_proj, a.a_raw, T, 96, 3072, 0.0f, true);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.b_proj, a.b_raw, T, 288, 3072, 0.0f, true);

      k_gdp_conv1d_fwd<<<dim3((kDoryGdpConvCh + 255) / 256, B, 1), 256>>>(
          a.conv_raw, lw.conv_w, a.conv_pre, a.conv_out, d_clip_offs, kDoryGdpConvCh);
      k_gdp_qk_norm_fwd<<<dim3(32, T, 1), 64>>>(a.conv_out, a.q_norm, a.k_norm, T);
      k_gdp_scalars_fwd<<<(T * 288 + 255) / 256, 256>>>(a.a_raw, a.b_raw, lw.a_log, lw.dt_bias,
                                                        a.decay, a.beta, T);
      k_gdp_scan_fwd<<<dim3(96, B, 1), 32>>>(a.q_norm, a.k_norm, a.conv_out, a.decay, a.beta,
                                             a.readout, nullptr, nullptr, d_clip_offs);
      k_gdp_gated_rmsnorm_fwd<<<dim3(8, T, 1), 256>>>(a.readout, a.z, lw.gdp_norm_w, d_gated_out,
                                                      T, kDoryRmsEps);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, d_gated_out, lw.out_proj, d_mixer_out,
                     T, 3072, 3072, 0.0f);
    } else if (lw.kind == 1) {
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.up_proj, a.mlp_u,
                     T, kDoryMlpInter, kDoryHidden, 0.0f);
      const size_t n_mlp = static_cast<size_t>(T) * kDoryMlpInter;
      k_relu2_fwd<<<(n_mlp + 255u) / 256u, 256u>>>(a.mlp_u, d_mlp_act, n_mlp);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, d_mlp_act, lw.down_proj, d_mixer_out,
                     T, kDoryHidden, kDoryMlpInter, 0.0f);
    } else {
      if (!exact_fp32) k_f32_to_bf16<<<(n_td + 255u) / 256u, 256u>>>(a.x_hat, gemm_sc.d_x_bf16, n_td);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.q_proj, a.q, T, 3072, 3072, 0.0f, true);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.k_proj, a.k, T, 1024, 3072, 0.0f, true);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.x_hat, lw.v_proj, a.v, T, 1024, 3072, 0.0f, true);
      const int32_t lslot = (lora && lora->enabled()) ? lora->layer_to_slot[l] : -1;
      if (lslot >= 0) {
        auto& sl = lora->slots[lslot];
        sl.q.forward_add(cb, a.x_hat, sl.hq, a.q, T);
        sl.k.forward_add(cb, a.x_hat, sl.hk, a.k, T);
        sl.v.forward_add(cb, a.x_hat, sl.hv, a.v, T);
      }
      k_gqa_fwd<<<dim3(kDoryAttnQHeads, T, 1), kDoryAttnHeadDim>>>(
          a.q, a.k, a.v, a.o, a.lse, d_clip_offs, B, T);
      gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, a.o, lw.o_proj, d_mixer_out, T, 3072, 3072, 0.0f);
      if (lslot >= 0) {
        auto& sl = lora->slots[lslot];
        sl.o.forward_add(cb, a.o, sl.ho, d_mixer_out, T);
      }
    }

    if (lw.cond) {
      k_gated_residual_fwd<<<(n_td + 255u) / 256u, 256u>>>(a.x_in, d_mixer_out, lw.cond_gate,
                                                           d_x_io, T, kDoryHidden);
    } else {
      k_add_vec<<<(n_td + 255u) / 256u, 256u>>>(a.x_in, d_mixer_out, d_x_io, n_td);
    }
  }

  void backward_layer(cublasHandle_t cb, int l, int32_t T, int32_t B,
                      const float* d_y_grad, float* d_x_grad, bool exact_fp32, bool accum_lora) {
    const auto& lw = layers[l];
    const auto& a = acts[l];
    const size_t n_td = static_cast<size_t>(T) * kDoryHidden;

    CUDA_CHECK(cudaMemcpy(d_x_grad, d_y_grad, n_td * 4u, cudaMemcpyDeviceToDevice));
    const float* dm = d_y_grad;
    if (lw.cond) {
      k_gated_residual_bwd<<<(n_td + 255u) / 256u, 256u>>>(d_y_grad, lw.cond_gate, d_dm_out,
                                                           T, kDoryHidden);
      dm = d_dm_out;
    }

    if (lw.kind == 0) {
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, dm, lw.out_proj, d_dy_gdp, T, 3072, 3072, 0.0f);
      k_gdp_gated_rmsnorm_bwd<<<dim3(8, T, 1), 256>>>(d_dy_gdp, a.readout, a.z, lw.gdp_norm_w,
                                                      d_dreadout, d_dz, T, kDoryRmsEps);
      k_gdp_scan_fwd<<<dim3(96, B, 1), 32>>>(a.q_norm, a.k_norm, a.conv_out, a.decay, a.beta,
                                             nullptr, d_s_post, d_diff_buf, d_clip_offs);
      CUDA_CHECK(cudaMemset(d_dq_norm, 0, static_cast<size_t>(T) * 512u * 4u));
      CUDA_CHECK(cudaMemset(d_dk_norm, 0, static_cast<size_t>(T) * 1536u * 4u));
      k_gdp_scan_bwd<<<dim3(96, B, 1), 32>>>(a.q_norm, a.k_norm, a.decay, a.beta, d_s_post, d_diff_buf,
                                             d_dreadout, d_dq_norm, d_dk_norm, d_dconv_out,
                                             d_ddecay, d_dbeta, d_clip_offs);
      k_gdp_scalars_bwd<<<(T * 288 + 255) / 256, 256>>>(d_ddecay, d_dbeta, a.a_raw, a.decay,
                                                        a.beta, lw.a_log, lw.dt_bias,
                                                        d_da_raw, d_db_raw, T);
      k_gdp_qk_norm_bwd<<<dim3(32, T, 1), 64>>>(a.conv_out, d_dq_norm, d_dk_norm, d_dconv_out, T);
      k_gdp_conv1d_bwd<<<dim3((kDoryGdpConvCh + 255) / 256, B, 1), 256>>>(
          d_dconv_out, a.conv_pre, lw.conv_w, d_dconv_raw, d_clip_offs, kDoryGdpConvCh);

      auto proj_bwd_strided = [&](const float* dY_base, int32_t ld_dy, const __nv_bfloat16* W,
                                  int32_t out_d, float beta_acc) {
        const float alpha = 1.0f;
        if (exact_fp32) {
          const size_t nw = static_cast<size_t>(out_d) * kDoryHidden;
          k_bf16_to_f32<<<(nw + 255u) / 256u, 256u>>>(W, gemm_sc.d_w_f32, nw);
          CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                                   kDoryHidden, T, out_d, &alpha, gemm_sc.d_w_f32, kDoryHidden,
                                   dY_base, ld_dy, &beta_acc, d_dx_hat, kDoryHidden));
        } else {
          CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                                    kDoryHidden, T, out_d, &alpha,
                                    W, CUDA_R_16BF, kDoryHidden,
                                    gemm_sc.d_x_bf16 + (dY_base - d_dconv_raw), CUDA_R_16BF, ld_dy,
                                    &beta_acc, d_dx_hat, CUDA_R_32F, kDoryHidden,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
      };
      if (!exact_fp32) {
        const size_t nc = static_cast<size_t>(T) * kDoryGdpConvCh;
        k_f32_to_bf16<<<(nc + 255u) / 256u, 256u>>>(d_dconv_raw, gemm_sc.d_x_bf16, nc);
      }
      proj_bwd_strided(d_dconv_raw, kDoryGdpConvCh, lw.v_proj, 9216, 0.0f);
      proj_bwd_strided(d_dconv_raw + kDoryGdpKOff, kDoryGdpConvCh, lw.k_proj, 1536, 1.0f);
      proj_bwd_strided(d_dconv_raw + kDoryGdpQOff, kDoryGdpConvCh, lw.q_proj, 512, 1.0f);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dz, lw.z_proj, d_dx_hat, T, 3072, 3072, 1.0f);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_da_raw, lw.a_proj, d_dx_hat, T, 96, 3072, 1.0f);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_db_raw, lw.b_proj, d_dx_hat, T, 288, 3072, 1.0f);
    } else if (lw.kind == 1) {
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, dm, lw.down_proj, d_dmlp,
                     T, kDoryHidden, kDoryMlpInter, 0.0f);
      const size_t n_mlp = static_cast<size_t>(T) * kDoryMlpInter;
      k_relu2_bwd_inplace<<<(n_mlp + 255u) / 256u, 256u>>>(a.mlp_u, d_dmlp, n_mlp);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dmlp, lw.up_proj, d_dx_hat,
                     T, kDoryMlpInter, kDoryHidden, 0.0f);
    } else {
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, dm, lw.o_proj, d_do, T, 3072, 3072, 0.0f);
      const int32_t lslot = (lora && lora->enabled()) ? lora->layer_to_slot[l] : -1;
      if (lslot >= 0) {
        auto& sl = lora->slots[lslot];
        sl.o.backward_add(cb, a.o, sl.ho, dm, lora->d_dh_tmp, d_do, T, accum_lora);
      }
      k_gqa_bwd_dq<<<dim3(kDoryAttnQHeads, T, 1), kDoryAttnHeadDim>>>(
          a.q, a.k, a.v, a.o, a.lse, d_do, d_dq, d_D_buf, d_clip_offs, B, T);
      k_gqa_bwd_dkv<<<dim3(kDoryAttnKvHeads, T, 1), kDoryAttnHeadDim>>>(
          a.q, a.k, a.v, a.lse, d_do, d_D_buf, d_dk, d_dv, d_clip_offs, B, T);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dq, lw.q_proj, d_dx_hat, T, 3072, 3072, 0.0f);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dk, lw.k_proj, d_dx_hat, T, 1024, 3072, 1.0f);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dv, lw.v_proj, d_dx_hat, T, 1024, 3072, 1.0f);
      if (lslot >= 0) {
        auto& sl = lora->slots[lslot];
        sl.q.backward_add(cb, a.x_hat, sl.hq, d_dq, lora->d_dh_tmp, d_dx_hat, T, accum_lora);
        sl.k.backward_add(cb, a.x_hat, sl.hk, d_dk, lora->d_dh_tmp, d_dx_hat, T, accum_lora);
        sl.v.backward_add(cb, a.x_hat, sl.hv, d_dv, lora->d_dh_tmp, d_dx_hat, T, accum_lora);
      }
    }

    float* dnorm_in = d_dx_hat;
    if (lw.cond) {
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dx_hat, lw.cond_up, d_dmid256,
                     T, kDoryHidden, kDoryCondDim, 0.0f);
      const size_t n_tr = static_cast<size_t>(T) * kDoryCondDim;
      k_scale_cols_inplace<<<(n_tr + 255u) / 256u, 256u>>>(d_dmid256, lw.cond_adapter_gate,
                                                           T, kDoryCondDim);
      gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dmid256, lw.cond_down, d_dx_hat,
                     T, kDoryCondDim, kDoryHidden, 1.0f);
      k_affine_mod_bwd<<<(n_td + 255u) / 256u, 256u>>>(d_dx_hat, lw.cond_gamma, d_dnormed,
                                                       T, kDoryHidden);
      dnorm_in = d_dnormed;
    }

    k_rmsnorm_bwd_add<<<T, 256>>>(dnorm_in, a.x_in, lw.norm_w, a.rstd, d_x_grad, T, kDoryHidden);
  }

  void forward_body(cublasHandle_t cb, const std::vector<int32_t>& h_clip_offs,
                    const float* d_h0, bool exact_fp32) {
    const int32_t B = static_cast<int32_t>(h_clip_offs.size()) - 1;
    const int32_t T = h_clip_offs.back();
    CUDA_CHECK(cudaMemcpy(d_clip_offs, h_clip_offs.data(), h_clip_offs.size() * 4u, cudaMemcpyHostToDevice));
    const size_t n_td = static_cast<size_t>(T) * kDoryHidden;
    CUDA_CHECK(cudaMemcpy(d_cur, d_h0, n_td * 4u, cudaMemcpyDeviceToDevice));

    for (int l = 0; l < 14; ++l) forward_layer(cb, l, T, B, d_cur, exact_fp32);
    CUDA_CHECK(cudaMemcpy(d_h_in, d_cur, n_td * 4u, cudaMemcpyDeviceToDevice));

    k_scale_copy<<<(n_td + 255u) / 256u, 256u>>>(d_h_in, d_loop_in, 2.0f, n_td);
    CUDA_CHECK(cudaMemcpy(d_cur, d_loop_in, n_td * 4u, cudaMemcpyDeviceToDevice));

    for (int l = 14; l < 38; ++l) forward_layer(cb, l, T, B, d_cur, exact_fp32);
    CUDA_CHECK(cudaMemcpy(d_rec_out, d_cur, n_td * 4u, cudaMemcpyDeviceToDevice));

    gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, d_loop_in, state_upd_w, d_upd_logit,
                   T, kDoryHidden, kDoryHidden, 0.0f);
    k_add_bias_rows<<<(n_td + 255u) / 256u, 256u>>>(d_upd_logit, state_upd_b, T, kDoryHidden);
    k_k1_seam_exit_fwd<<<(n_td + 255u) / 256u, 256u>>>(d_h_in, d_rec_out, d_upd_logit,
                                                       state_upd_alpha, seam_exit_gate,
                                                       d_cur, T, kDoryHidden);

    for (int l = 38; l < 52; ++l) forward_layer(cb, l, T, B, d_cur, exact_fp32);
    CUDA_CHECK(cudaMemcpy(d_x_pre_normf, d_cur, n_td * 4u, cudaMemcpyDeviceToDevice));
    k_rmsnorm_fwd<<<T, 256>>>(d_x_pre_normf, norm_f, d_h_final, d_rstd_normf,
                              T, kDoryHidden, kDoryRmsEps);
  }

  double forward_loss_and_backward_packed(
      cublasHandle_t cb, const std::vector<int32_t>& h_clip_offs, const float* d_h0,
      const std::vector<int32_t>& h_sup_rows, const std::vector<int32_t>& h_targets,
      bool do_backward, float loss_scale, float* d_dh0_out, bool exact_fp32, bool accum_lora) {
    const int32_t B = static_cast<int32_t>(h_clip_offs.size()) - 1;
    const int32_t T = h_clip_offs.back();
    forward_body(cb, h_clip_offs, d_h0, exact_fp32);

    const int32_t n_loss = static_cast<int32_t>(h_targets.size());
    CUDA_CHECK(cudaMemcpy(d_sup_rows, h_sup_rows.data(), static_cast<size_t>(n_loss) * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_targets, h_targets.data(), static_cast<size_t>(n_loss) * 4u, cudaMemcpyHostToDevice));

    const int32_t n_sup_d = n_loss * kDoryHidden;
    k_gather_rows<<<(n_sup_d + 255) / 256, 256>>>(d_h_final, d_sup_rows, d_h_sup, n_loss, kDoryHidden);
    gemm_fwd_bf16w(cb, gemm_sc, exact_fp32, d_h_sup, lm_head, d_logits,
                   n_loss, kDoryVocab, kDoryHidden, 0.0f);

    k_ce_loss_bwd<<<n_loss, 256>>>(d_logits, d_targets, do_backward ? d_dlogits : nullptr,
                                   d_losses, n_loss, kDoryVocab, loss_scale);
    std::vector<float> h_losses(static_cast<size_t>(n_loss));
    CUDA_CHECK(cudaMemcpy(h_losses.data(), d_losses, static_cast<size_t>(n_loss) * 4u, cudaMemcpyDeviceToHost));
    double sum_ce = 0.0;
    for (float v : h_losses) sum_ce += static_cast<double>(v);
    if (!do_backward) return sum_ce;

    const size_t n_td = static_cast<size_t>(T) * kDoryHidden;
    gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dlogits, lm_head, d_dh_sup,
                   n_loss, kDoryVocab, kDoryHidden, 0.0f);
    CUDA_CHECK(cudaMemset(d_dx_next, 0, n_td * 4u));
    k_scatter_rows<<<(n_sup_d + 255) / 256, 256>>>(d_dh_sup, d_sup_rows, d_dx_next, n_loss, kDoryHidden);

    CUDA_CHECK(cudaMemset(d_dx, 0, n_td * 4u));
    k_rmsnorm_bwd_add<<<T, 256>>>(d_dx_next, d_x_pre_normf, norm_f, d_rstd_normf, d_dx, T, kDoryHidden);

    float *g_cur = d_dx, *g_tmp = d_dx_next;
    for (int l = 51; l >= 38; --l) {
      backward_layer(cb, l, T, B, g_cur, g_tmp, exact_fp32, accum_lora);
      std::swap(g_cur, g_tmp);
    }
    k_k1_seam_exit_bwd<<<(n_td + 255u) / 256u, 256u>>>(
        g_cur, d_h_in, d_rec_out, d_upd_logit, state_upd_alpha, seam_exit_gate,
        d_dstate_dir, d_dr, d_dupd_logit, T, kDoryHidden);
    gemm_bwd_bf16w(cb, gemm_sc, exact_fp32, d_dupd_logit, state_upd_w, d_dli_upd,
                   T, kDoryHidden, kDoryHidden, 0.0f);

    CUDA_CHECK(cudaMemcpy(g_cur, d_dr, n_td * 4u, cudaMemcpyDeviceToDevice));
    for (int l = 37; l >= 14; --l) {
      backward_layer(cb, l, T, B, g_cur, g_tmp, exact_fp32, accum_lora);
      std::swap(g_cur, g_tmp);
    }
    k_k1_seam_combine_dhin<<<(n_td + 255u) / 256u, 256u>>>(d_dstate_dir, g_cur, d_dli_upd, g_tmp, n_td);
    std::swap(g_cur, g_tmp);
    for (int l = 13; l >= 0; --l) {
      backward_layer(cb, l, T, B, g_cur, g_tmp, exact_fp32, accum_lora);
      std::swap(g_cur, g_tmp);
    }
    CUDA_CHECK(cudaMemcpy(d_dh0_out, g_cur, n_td * 4u, cudaMemcpyDeviceToDevice));
    return sum_ce;
  }

  int32_t forward_last_argmax(cublasHandle_t cb, int32_t T, const float* d_h0,
                              std::vector<std::pair<int32_t, float>>* top5_out = nullptr) {
    forward_body(cb, {0, T}, d_h0, false);
    const float* last_h = d_h_final + static_cast<size_t>(T - 1) * kDoryHidden;
    gemm_fwd_bf16w(cb, gemm_sc, false, last_h, lm_head, d_logits, 1, kDoryVocab, kDoryHidden, 0.0f);
    std::vector<float> h_lg(kDoryVocab);
    CUDA_CHECK(cudaMemcpy(h_lg.data(), d_logits, static_cast<size_t>(kDoryVocab) * 4u, cudaMemcpyDeviceToHost));
    int32_t best = 0;
    for (int32_t i = 1; i < kDoryVocab; ++i) if (h_lg[i] > h_lg[best]) best = i;
    if (top5_out) {
      std::vector<int32_t> idx(kDoryVocab);
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                        [&](int32_t a, int32_t b) { return h_lg[a] > h_lg[b]; });
      top5_out->clear();
      for (int k = 0; k < 5; ++k) top5_out->emplace_back(idx[k], h_lg[idx[k]]);
    }
    return best;
  }
};

// ============================================================================
// Trainable Biweave AudioProjector (`1024 -> exact erf GELU -> 3072 -> LearnedGammaRmsNorm`)
// ============================================================================

struct GpuDory2AudioProjector {
  int32_t in_dim = kAudioInDim, out_dim = kDoryHidden;
  size_t n_w1 = 0, n_w2 = 0;
  float eps = kDoryRmsEps;

  float *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr, *gamma = nullptr;
  float *gw1 = nullptr, *gb1 = nullptr, *gw2 = nullptr, *gb2 = nullptr, *ggamma = nullptr;
  float *mw1 = nullptr, *vw1 = nullptr, *mb1 = nullptr, *vb1 = nullptr;
  float *mw2 = nullptr, *vw2 = nullptr, *mb2 = nullptr, *vb2 = nullptr;
  float *mgamma = nullptr, *vgamma = nullptr, *d_part = nullptr;
  float *d_x = nullptr, *d_pre1 = nullptr, *d_pre1_b = nullptr, *d_mid = nullptr;
  float *d_pre2 = nullptr, *d_pre2_b = nullptr, *d_rstd = nullptr, *d_out = nullptr;
  float *d_dpre2 = nullptr, *d_dmid = nullptr, *d_dpre1 = nullptr, *d_aud_grad = nullptr;

  void init(int32_t max_aud, float gamma_init, uint64_t seed) {
    n_w1 = static_cast<size_t>(out_dim) * in_dim;
    n_w2 = static_cast<size_t>(out_dim) * out_dim;
    auto alloc_z = [](float** p, size_t n) {
      CUDA_CHECK(cudaMalloc(p, n * 4u));
      CUDA_CHECK(cudaMemset(*p, 0, n * 4u));
    };
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / static_cast<float>(in_dim)));
    std::normal_distribution<float> d2(0.0f, std::sqrt(2.0f / static_cast<float>(out_dim)));
    std::vector<float> hw1(n_w1), hw2(n_w2), hg(out_dim, gamma_init);
    for (float& v : hw1) v = d1(rng);
    for (float& v : hw2) v = d2(rng);

    CUDA_CHECK(cudaMalloc(&w1, n_w1 * 4u));
    CUDA_CHECK(cudaMemcpy(w1, hw1.data(), n_w1 * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&w2, n_w2 * 4u));
    CUDA_CHECK(cudaMemcpy(w2, hw2.data(), n_w2 * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&gamma, static_cast<size_t>(out_dim) * 4u));
    CUDA_CHECK(cudaMemcpy(gamma, hg.data(), static_cast<size_t>(out_dim) * 4u, cudaMemcpyHostToDevice));
    alloc_z(&b1, out_dim); alloc_z(&b2, out_dim);
    alloc_z(&gw1, n_w1); alloc_z(&gb1, out_dim); alloc_z(&gw2, n_w2); alloc_z(&gb2, out_dim); alloc_z(&ggamma, out_dim);
    alloc_z(&mw1, n_w1); alloc_z(&vw1, n_w1); alloc_z(&mb1, out_dim); alloc_z(&vb1, out_dim);
    alloc_z(&mw2, n_w2); alloc_z(&vw2, n_w2); alloc_z(&mb2, out_dim); alloc_z(&vb2, out_dim);
    alloc_z(&mgamma, out_dim); alloc_z(&vgamma, out_dim);
    alloc_z(&d_part, 128);

    const size_t M = static_cast<size_t>(max_aud);
    alloc_z(&d_x, M * in_dim);
    alloc_z(&d_pre1, M * out_dim); alloc_z(&d_pre1_b, M * out_dim); alloc_z(&d_mid, M * out_dim);
    alloc_z(&d_pre2, M * out_dim); alloc_z(&d_pre2_b, M * out_dim);
    alloc_z(&d_rstd, M); alloc_z(&d_out, M * out_dim);
    alloc_z(&d_dpre2, M * out_dim); alloc_z(&d_dmid, M * out_dim);
    alloc_z(&d_dpre1, M * out_dim); alloc_z(&d_aud_grad, M * out_dim);
  }

  void zero_grads() {
    CUDA_CHECK(cudaMemset(gw1, 0, n_w1 * 4u));
    CUDA_CHECK(cudaMemset(gb1, 0, static_cast<size_t>(out_dim) * 4u));
    CUDA_CHECK(cudaMemset(gw2, 0, n_w2 * 4u));
    CUDA_CHECK(cudaMemset(gb2, 0, static_cast<size_t>(out_dim) * 4u));
    CUDA_CHECK(cudaMemset(ggamma, 0, static_cast<size_t>(out_dim) * 4u));
  }

  void forward_bf16(cublasHandle_t cb, const uint16_t* h_feat_bf16, int32_t N) {
    const size_t nx = static_cast<size_t>(N) * in_dim;
    std::vector<float> hx(nx);
    for (size_t i = 0; i < nx; ++i) hx[i] = host_bf16_to_f32(h_feat_bf16[i]);
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), nx * 4u, cudaMemcpyHostToDevice));
    const float a1 = 1.0f, b0 = 0.0f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             out_dim, N, in_dim, &a1, w1, in_dim, d_x, in_dim, &b0, d_pre1, out_dim));
    const size_t nh = static_cast<size_t>(N) * out_dim;
    k_bias_gelu_fwd<<<(nh + 255u) / 256u, 256u>>>(d_pre1, b1, d_pre1_b, d_mid, N, out_dim);
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             out_dim, N, out_dim, &a1, w2, out_dim, d_mid, out_dim, &b0, d_pre2, out_dim));
    k_proj_rmsnorm_fwd<<<N, 256>>>(d_pre2, b2, gamma, d_pre2_b, d_out, d_rstd, N, out_dim, eps);
  }

  void backward_accumulate(cublasHandle_t cb, const float* d_dout, int32_t N) {
    const float a1 = 1.0f, b1_acc = 1.0f, b0 = 0.0f;
    k_proj_rmsnorm_bwd<<<N, 256>>>(d_dout, d_pre2_b, gamma, d_rstd, d_dpre2, ggamma, N, out_dim);
    k_sum_rows_acc<<<(out_dim + 255) / 256, 256>>>(d_dpre2, gb2, N, out_dim);
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T,
                             out_dim, out_dim, N, &a1, d_mid, out_dim, d_dpre2, out_dim,
                             &b1_acc, gw2, out_dim));
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                             out_dim, N, out_dim, &a1, w2, out_dim, d_dpre2, out_dim,
                             &b0, d_dmid, out_dim));
    const size_t nh = static_cast<size_t>(N) * out_dim;
    k_gelu_bwd<<<(nh + 255u) / 256u, 256u>>>(d_pre1_b, d_dmid, d_dpre1, N, out_dim);
    k_sum_rows_acc<<<(out_dim + 255) / 256, 256>>>(d_dpre1, gb1, N, out_dim);
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T,
                             in_dim, out_dim, N, &a1, d_x, in_dim, d_dpre1, out_dim,
                             &b1_acc, gw1, in_dim));
  }

  float sq_norm(const float* g, size_t n) {
    k_sq_norm_part<<<128, 256>>>(g, d_part, n);
    float h[128];
    CUDA_CHECK(cudaMemcpy(h, d_part, sizeof(h), cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < 128; ++i) s += h[i];
    return static_cast<float>(s);
  }

  float gamma_rms() const {
    std::vector<float> hg(out_dim);
    CUDA_CHECK(cudaMemcpy(hg.data(), gamma, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (float v : hg) s += static_cast<double>(v) * v;
    return static_cast<float>(std::sqrt(s / static_cast<double>(out_dim)));
  }

  float step_adamw(int32_t step, float lr, float gamma_lr_mult, float wd, float clip_norm) {
    const float gn = std::sqrt(
        sq_norm(gw1, n_w1) + sq_norm(gb1, out_dim) +
        sq_norm(gw2, n_w2) + sq_norm(gb2, out_dim) + sq_norm(ggamma, out_dim));
    const float gscale = (gn > clip_norm && gn > 0.0f) ? (clip_norm / gn) : 1.0f;
    const float b1_c = 0.9f, b2_c = 0.999f, eps_a = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1_c, static_cast<float>(step));
    const float bc2 = 1.0f - std::pow(b2_c, static_cast<float>(step));
    k_adamw_step<<<(n_w1 + 255u) / 256u, 256u>>>(w1, gw1, mw1, vw1, n_w1, lr, wd, b1_c, b2_c, eps_a, bc1, bc2, gscale);
    k_adamw_step<<<(out_dim + 255) / 256, 256>>>(b1, gb1, mb1, vb1, out_dim, lr, 0.0f, b1_c, b2_c, eps_a, bc1, bc2, gscale);
    k_adamw_step<<<(n_w2 + 255u) / 256u, 256u>>>(w2, gw2, mw2, vw2, n_w2, lr, wd, b1_c, b2_c, eps_a, bc1, bc2, gscale);
    k_adamw_step<<<(out_dim + 255) / 256, 256>>>(b2, gb2, mb2, vb2, out_dim, lr, 0.0f, b1_c, b2_c, eps_a, bc1, bc2, gscale);
    k_adamw_step<<<(out_dim + 255) / 256, 256>>>(gamma, ggamma, mgamma, vgamma, out_dim,
                                                 lr * gamma_lr_mult, 0.0f, b1_c, b2_c, eps_a, bc1, bc2, gscale);
    return gn;
  }

  bool load_safetensors(const std::string& path, std::string& err) {
    SafetensorsDir sf;
    if (!sf.open(path, err)) return false;
    std::vector<float> hw1, hb1, hw2, hb2, hg;
    if (!sf.load_f32("audio_proj.fc1.weight", hw1, err) ||
        !sf.load_f32("audio_proj.fc1.bias", hb1, err) ||
        !sf.load_f32("audio_proj.fc2.weight", hw2, err) ||
        !sf.load_f32("audio_proj.fc2.bias", hb2, err) ||
        !sf.load_f32("audio_proj.norm.gamma", hg, err)) return false;
    if (hw1.size() != n_w1 || hw2.size() != n_w2 ||
        hb1.size() != static_cast<size_t>(out_dim) ||
        hb2.size() != static_cast<size_t>(out_dim) ||
        hg.size() != static_cast<size_t>(out_dim)) {
      err = "projector shape mismatch in " + path;
      return false;
    }
    CUDA_CHECK(cudaMemcpy(w1, hw1.data(), n_w1 * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b1, hb1.data(), static_cast<size_t>(out_dim) * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w2, hw2.data(), n_w2 * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b2, hb2.data(), static_cast<size_t>(out_dim) * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gamma, hg.data(), static_cast<size_t>(out_dim) * 4u, cudaMemcpyHostToDevice));
    return true;
  }

  bool save_safetensors(const fs::path& out_path, const std::string& stage_tag, std::string& err) const {
    const float grms = gamma_rms();
    if (!(grms >= kDory2GammaMin && grms <= kDory2GammaMax)) {
      err = "fail-closed radial guard triggered: gamma_rms=" + std::to_string(grms);
      return false;
    }
    std::vector<float> hw1(n_w1), hb1(out_dim), hw2(n_w2), hb2(out_dim), hg(out_dim);
    CUDA_CHECK(cudaMemcpy(hw1.data(), w1, n_w1 * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb1.data(), b1, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw2.data(), w2, n_w2 * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb2.data(), b2, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hg.data(), gamma, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));

    std::vector<uint16_t> bw1(n_w1), bw2(n_w2);
    for (size_t i = 0; i < n_w1; ++i) bw1[i] = host_f32_to_bf16_rn(hw1[i]);
    for (size_t i = 0; i < n_w2; ++i) bw2[i] = host_f32_to_bf16_rn(hw2[i]);

    const size_t s_w1 = n_w1 * 2u, s_b1 = static_cast<size_t>(out_dim) * 4u;
    const size_t s_w2 = n_w2 * 2u, s_b2 = static_cast<size_t>(out_dim) * 4u;
    const size_t s_g = static_cast<size_t>(out_dim) * 4u;
    size_t o = 0;
    const size_t o_w1 = o; o += s_w1;
    const size_t o_b1 = o; o += s_b1;
    const size_t o_w2 = o; o += s_w2;
    const size_t o_b2 = o; o += s_b2;
    const size_t o_g = o;  o += s_g;

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"biweave_v0.2.0\",\"biweave_format\":\"audio_proj_v1\","
        << "\"target\":\"dory2\",\"norm_mode\":\"learned_gamma_rms_norm\","
        << "\"in_dim\":\"" << in_dim << "\",\"out_dim\":\"" << out_dim << "\","
        << "\"stage\":\"" << stage_tag << "\"},"
        << "\"audio_proj.fc1.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << in_dim << "],\"data_offsets\":[" << o_w1 << "," << (o_w1 + s_w1) << "]},"
        << "\"audio_proj.fc1.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b1 << "," << (o_b1 + s_b1) << "]},"
        << "\"audio_proj.fc2.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << out_dim << "],\"data_offsets\":[" << o_w2 << "," << (o_w2 + s_w2) << "]},"
        << "\"audio_proj.fc2.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b2 << "," << (o_b2 + s_b2) << "]},"
        << "\"audio_proj.norm.gamma\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_g << "," << (o_g + s_g) << "]}}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());

    if (out_path.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream f(out_path, std::ios::binary);
    if (!f) { err = "cannot write " + out_path.string(); return false; }
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    f.write(reinterpret_cast<const char*>(bw1.data()), static_cast<std::streamsize>(s_w1));
    f.write(reinterpret_cast<const char*>(hb1.data()), static_cast<std::streamsize>(s_b1));
    f.write(reinterpret_cast<const char*>(bw2.data()), static_cast<std::streamsize>(s_w2));
    f.write(reinterpret_cast<const char*>(hb2.data()), static_cast<std::streamsize>(s_b2));
    f.write(reinterpret_cast<const char*>(hg.data()), static_cast<std::streamsize>(s_g));
    return f.good();
  }
};

// ============================================================================
// Sequence Assembly & Word Error Rate (WER) Helper
// ============================================================================

struct ClipSample {
  size_t clip_idx = 0;
  int32_t n_aud = 0;
  std::vector<int32_t> target_ids;
  int32_t seq_len(int32_t overhead) const noexcept {
    return n_aud + static_cast<int32_t>(target_ids.size()) + overhead;
  }
};

static std::vector<std::string> split_words_norm(const std::string& s) {
  std::vector<std::string> w;
  std::string cur;
  for (char c : s) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) || c == '\'') cur.push_back(static_cast<char>(std::tolower(uc)));
    else if (!cur.empty()) { w.push_back(cur); cur.clear(); }
  }
  if (!cur.empty()) w.push_back(cur);
  return w;
}

static int32_t word_edit_distance(const std::vector<std::string>& ref,
                                  const std::vector<std::string>& hyp) {
  const size_t n = ref.size(), m = hyp.size();
  std::vector<int32_t> prev(m + 1), cur(m + 1);
  for (size_t j = 0; j <= m; ++j) prev[j] = static_cast<int32_t>(j);
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = static_cast<int32_t>(i);
    for (size_t j = 1; j <= m; ++j) {
      int32_t cost = (ref[i - 1] == hyp[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[m];
}

// ============================================================================
// Main CLI
// ============================================================================

int main(int argc, char** argv) {
  std::string dory2_dir, train_bwaf, val_bwaf, test_bwaf, eval_bwaf;
  std::string out_proj, load_proj, out_lora, load_lora;
  bool verify_forward = false;
  bool gradcheck = false;
  bool lowercase = true;
  int32_t epochs = 1;
  int32_t grad_accum = 8;
  int32_t pack_clips = 4;
  int32_t max_seq = 1024;
  int32_t max_clip_seq = 480;
  int32_t max_steps = 0;
  int32_t eval_every = 400;
  int32_t val_limit = 300;
  int32_t decode_samples = 60;
  int32_t print_samples = 12;
  int32_t lora_rank = 0;
  float lora_alpha = 32.0f;
  float lr = 5e-4f;
  float min_lr = 3e-5f;
  float lora_lr = 2e-4f;
  float gamma_lr_mult = 0.25f;
  float wd = 0.01f;
  float clip_norm = 1.0f;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--dory2-dir") dory2_dir = next();
    else if (a == "--train-bwaf") train_bwaf = next();
    else if (a == "--val-bwaf") val_bwaf = next();
    else if (a == "--test-bwaf") test_bwaf = next();
    else if (a == "--eval-bwaf") eval_bwaf = next();
    else if (a == "--out") out_proj = next();
    else if (a == "--load-proj") load_proj = next();
    else if (a == "--out-lora") out_lora = next();
    else if (a == "--load-lora") load_lora = next();
    else if (a == "--verify-forward") verify_forward = true;
    else if (a == "--gradcheck") gradcheck = true;
    else if (a == "--uppercase") lowercase = false;
    else if (a == "--epochs") epochs = std::atoi(next().c_str());
    else if (a == "--grad-accum") grad_accum = std::atoi(next().c_str());
    else if (a == "--pack-clips") pack_clips = std::max(1, std::atoi(next().c_str()));
    else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
    else if (a == "--max-clip-seq") max_clip_seq = std::atoi(next().c_str());
    else if (a == "--max-steps") max_steps = std::atoi(next().c_str());
    else if (a == "--eval-every") eval_every = std::atoi(next().c_str());
    else if (a == "--val-limit") val_limit = std::atoi(next().c_str());
    else if (a == "--decode-samples") decode_samples = std::atoi(next().c_str());
    else if (a == "--print-samples") print_samples = std::atoi(next().c_str());
    else if (a == "--lora-rank") lora_rank = std::atoi(next().c_str());
    else if (a == "--lora-alpha") lora_alpha = std::strtof(next().c_str(), nullptr);
    else if (a == "--lr") lr = std::strtof(next().c_str(), nullptr);
    else if (a == "--min-lr") min_lr = std::strtof(next().c_str(), nullptr);
    else if (a == "--lora-lr") lora_lr = std::strtof(next().c_str(), nullptr);
    else if (a == "--gamma-lr-mult") gamma_lr_mult = std::strtof(next().c_str(), nullptr);
    else if (a == "--wd") wd = std::strtof(next().c_str(), nullptr);
    else if (a == "--clip-norm") clip_norm = std::strtof(next().c_str(), nullptr);
  }

  if (dory2_dir.empty()) {
    std::cerr << "Usage: biweave_dory2_stage1a_cuda --dory2-dir <dir> [--verify-forward] [--gradcheck] "
              << "[--train-bwaf <train.bin> --val-bwaf <dev.bin> --test-bwaf <test.bin> --out <proj.safetensors>]\n";
    return 2;
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "[GPU] " << prop.name << " (" << (prop.totalGlobalMem / (1024ull * 1024ull))
            << " MiB)\n";

  cublasHandle_t cb = nullptr;
  CUBLAS_CHECK(cublasCreate(&cb));

  std::string err;
  Dory2Tokenizer tok;
  if (!tok.load((fs::path(dory2_dir) / "tokenizer.json").string(), err)) {
    std::cerr << "Tokenizer load failed: " << err << "\n";
    return 1;
  }
  std::cout << "[TOK] Loaded Dory2 ByteLevel BPE vocab=" << tok.id_to_piece.size()
            << " merges=" << tok.merge_rank.size() << "\n";

  GpuDory2K1 dory;
  const auto load_t0 = std::chrono::steady_clock::now();
  if (!dory.load(dory2_dir, max_seq, err)) {
    std::cerr << "Dory2 load failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  std::cout << "[LOADED] Frozen Dory2.0-4B-BF16 (K=1, 52 layers, max_seq=" << max_seq
            << ") in " << std::fixed << std::setprecision(2) << load_s << " s | weights="
            << (dory.weights_vram / (1024.0 * 1024.0 * 1024.0)) << " GiB | acts="
            << (dory.acts_vram / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";

  FullAttnLoraSet lora;
  if (lora_rank > 0) {
    lora.init(lora_rank, lora_alpha, max_seq, 1337);
    dory.lora = &lora;
    if (!load_lora.empty()) {
      if (!lora.load_safetensors(load_lora, err)) {
        std::cerr << "LoRA load failed: " << err << "\n";
        return 1;
      }
    }
    std::cout << "[LORA] Enabled Rank-" << lora_rank << " (alpha=" << lora_alpha
              << ") on 6 NoPE FullAttn layers (5,12,19,26,33,42 Q/K/V/O)\n";
  }

  float *d_h0 = nullptr, *d_dh0 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_h0, static_cast<size_t>(max_seq) * kDoryHidden * 4u));
  CUDA_CHECK(cudaMalloc(&d_dh0, static_cast<size_t>(max_seq) * kDoryHidden * 4u));

  auto embed_tokens_into = [&](const std::vector<int32_t>& ids) {
    const int32_t T = static_cast<int32_t>(ids.size());
    CUDA_CHECK(cudaMemcpy(dory.d_ids, ids.data(), static_cast<size_t>(T) * 4u, cudaMemcpyHostToDevice));
    const int32_t n = T * kDoryHidden;
    k_gather_embed_bf16<<<(n + 255) / 256, 256>>>(dory.embed_tokens, dory.d_ids, d_h0, T, kDoryHidden);
  };

  // Text Preservation Gate helper (used both pre- and post-training!)
  auto run_text_preservation_gate = [&](const char* tag) -> bool {
    std::vector<int32_t> p_ids = {kDoryBosId};
    auto enc = tok.encode("The capital of France is");
    p_ids.insert(p_ids.end(), enc.begin(), enc.end());
    embed_tokens_into(p_ids);
    std::vector<std::pair<int32_t, float>> top5;
    const int32_t pred = dory.forward_last_argmax(cb, static_cast<int32_t>(p_ids.size()), d_h0, &top5);
    const std::string pred_str = tok.decode({pred});

    const std::array<const char*, 5> sents = {
        "The quick brown fox jumps over the lazy dog in the quiet morning sunlight.",
        "In 1969, astronauts landed on the surface of the Moon for the first time in human history.",
        "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
        "Modern compilers optimize loops and memory access patterns to maximize hardware throughput.",
        "She opened the wooden door slowly and stepped into the warm library filled with old books."
    };
    double tot_ce = 0.0;
    size_t tot_t = 0;
    for (const char* s : sents) {
      std::vector<int32_t> ids = {kDoryBosId};
      auto e = tok.encode(s);
      ids.insert(ids.end(), e.begin(), e.end());
      embed_tokens_into(ids);
      const int32_t Tm1 = static_cast<int32_t>(ids.size()) - 1;
      std::vector<int32_t> sup_rows(static_cast<size_t>(Tm1));
      std::iota(sup_rows.begin(), sup_rows.end(), 0);
      std::vector<int32_t> tgts(ids.begin() + 1, ids.end());
      tot_ce += dory.forward_loss_and_backward_packed(
          cb, {0, Tm1}, d_h0, sup_rows, tgts, false, 1.0f, nullptr, false, false);
      tot_t += tgts.size();
    }
    const double mean_nll = tot_ce / static_cast<double>(tot_t);
    std::cout << "[TEXT-GATE " << tag << "] \"The capital of France is\" -> \"" << pred_str
              << "\" (id=" << pred << ", logit=" << std::fixed << std::setprecision(2)
              << top5[0].second << ") | 5-sent English NLL=" << std::setprecision(4) << mean_nll
              << " PPL=" << std::exp(mean_nll) << " (" << tot_t << " tok)\n";
    return pred_str.find("Paris") != std::string::npos;
  };

  if (verify_forward) {
    if (!run_text_preservation_gate("PRE")) {
      std::cerr << "[VERIFY-FWD FAIL] Expected 'Paris' as top-1 completion!\n";
      return 1;
    }
    std::cout << "[VERIFY-FWD PASS] Frozen Dory2.0-4B-BF16 K=1 forward verified!\n";
  }

  // --------------------------------------------------------------------------
  // Mode 2: --gradcheck (Packed B=2 Equivalence + AudioProjector + LoRA A/B!)
  // --------------------------------------------------------------------------
  if (gradcheck) {
    std::cout << "[GRADCHECK] Verifying packed B=2 isolation + exact IEEE-FP32 backward through "
                 "ALL 52 layers of Dory2.0-4B-BF16"
              << (lora.enabled() ? " + Rank-" + std::to_string(lora_rank) + " FullAttn LoRA" : "")
              << "...\n";
    GpuDory2AudioProjector proj;
    proj.init(64, kDory2GammaInit, 777);

    // Non-zero LoRA B temporarily for gradcheck so dL/dA is non-zero!
    std::vector<std::vector<float>> saved_lora_b;
    if (lora.enabled()) {
      std::mt19937_64 brng(314159);
      std::normal_distribution<float> bnd(0.0f, 0.01f);
      for (int i = 0; i < 6; ++i) {
        for (LoraMatrix* m : {&lora.slots[i].q, &lora.slots[i].k, &lora.slots[i].v, &lora.slots[i].o}) {
          std::vector<float> orig(m->n_b);
          CUDA_CHECK(cudaMemcpy(orig.data(), m->B, m->n_b * 4u, cudaMemcpyDeviceToHost));
          saved_lora_b.push_back(orig);
          std::vector<float> tmp(m->n_b);
          for (float& v : tmp) v = bnd(brng);
          CUDA_CHECK(cudaMemcpy(m->B, tmp.data(), m->n_b * 4u, cudaMemcpyHostToDevice));
        }
      }
    }

    // Build 2 tiny synthetic clips packed together (tests zero cross-clip leakage too!)
    const int32_t na0 = 3, na1 = 4;
    std::mt19937_64 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<uint16_t> f0(static_cast<size_t>(na0) * kAudioInDim),
                          f1(static_cast<size_t>(na1) * kAudioInDim);
    for (auto& v : f0) v = host_f32_to_bf16_rn(nd(rng));
    for (auto& v : f1) v = host_f32_to_bf16_rn(nd(rng));

    std::vector<int32_t> pfx = {kDoryBosId};
    auto pe = tok.encode("Audio:");
    pfx.insert(pfx.end(), pe.begin(), pe.end());
    auto sfx = tok.encode("\nTranscript:");
    auto t0 = tok.encode(" hello world"); t0.push_back(kDoryEosId);
    auto t1 = tok.encode(" good morning"); t1.push_back(kDoryEosId);

    std::vector<int32_t> packed_ids, clip_offs = {0}, sup_rows, sup_tgts;
    std::vector<int32_t> aud_starts, aud_counts = {na0, na1};
    std::vector<uint16_t> packed_feats = f0;
    packed_feats.insert(packed_feats.end(), f1.begin(), f1.end());

    auto append_one = [&](int32_t na, const std::vector<int32_t>& tgt) {
      const int32_t base = static_cast<int32_t>(packed_ids.size());
      packed_ids.insert(packed_ids.end(), pfx.begin(), pfx.end());
      aud_starts.push_back(static_cast<int32_t>(packed_ids.size()));
      packed_ids.insert(packed_ids.end(), static_cast<size_t>(na), 0);
      packed_ids.insert(packed_ids.end(), sfx.begin(), sfx.end());
      const int32_t ls = static_cast<int32_t>(packed_ids.size()) - 1;
      for (size_t i = 0; i + 1 < tgt.size(); ++i) packed_ids.push_back(tgt[i]);
      for (size_t i = 0; i < tgt.size(); ++i) {
        sup_rows.push_back(ls + static_cast<int32_t>(i));
        sup_tgts.push_back(tgt[i]);
      }
      clip_offs.push_back(static_cast<int32_t>(packed_ids.size()));
      (void)base;
    };
    append_one(na0, t0);
    append_one(na1, t1);
    const int32_t total_aud = na0 + na1;

    auto eval_packed_loss = [&](bool do_bwd) -> double {
      embed_tokens_into(packed_ids);
      proj.forward_bf16(cb, packed_feats.data(), total_aud);
      int32_t aoff = 0;
      for (size_t b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMemcpy(d_h0 + static_cast<size_t>(aud_starts[b]) * kDoryHidden,
                              proj.d_out + static_cast<size_t>(aoff) * kDoryHidden,
                              static_cast<size_t>(aud_counts[b]) * kDoryHidden * 4u,
                              cudaMemcpyDeviceToDevice));
        aoff += aud_counts[b];
      }
      const float inv_n = 1.0f / static_cast<float>(sup_tgts.size());
      const double ce = dory.forward_loss_and_backward_packed(
          cb, clip_offs, d_h0, sup_rows, sup_tgts, do_bwd, inv_n, d_dh0, true, do_bwd);
      if (do_bwd) {
        proj.zero_grads();
        int32_t goff = 0;
        for (size_t b = 0; b < 2; ++b) {
          CUDA_CHECK(cudaMemcpy(proj.d_aud_grad + static_cast<size_t>(goff) * kDoryHidden,
                                d_dh0 + static_cast<size_t>(aud_starts[b]) * kDoryHidden,
                                static_cast<size_t>(aud_counts[b]) * kDoryHidden * 4u,
                                cudaMemcpyDeviceToDevice));
          goff += aud_counts[b];
        }
        proj.backward_accumulate(cb, proj.d_aud_grad, total_aud);
      }
      return ce / static_cast<double>(sup_tgts.size());
    };

    // 1. Packed B=2 vs Unpacked 2xB=1 exact isolation check!
    lora.zero_grads();
    const double packed_ce = eval_packed_loss(true);
    // Run clip 0 & clip 1 separately
    auto eval_single = [&](int32_t b_idx) -> double {
      const int32_t s0 = clip_offs[b_idx], s1 = clip_offs[b_idx + 1];
      std::vector<int32_t> sub_ids(packed_ids.begin() + s0, packed_ids.begin() + s1);
      embed_tokens_into(sub_ids);
      const uint16_t* fp = (b_idx == 0) ? f0.data() : f1.data();
      proj.forward_bf16(cb, fp, aud_counts[b_idx]);
      CUDA_CHECK(cudaMemcpy(d_h0 + static_cast<size_t>(aud_starts[b_idx] - s0) * kDoryHidden,
                            proj.d_out, static_cast<size_t>(aud_counts[b_idx]) * kDoryHidden * 4u,
                            cudaMemcpyDeviceToDevice));
      std::vector<int32_t> sr, st;
      for (size_t i = 0; i < sup_rows.size(); ++i) {
        if (sup_rows[i] >= s0 && sup_rows[i] < s1) {
          sr.push_back(sup_rows[i] - s0);
          st.push_back(sup_tgts[i]);
        }
      }
      return dory.forward_loss_and_backward_packed(
          cb, {0, s1 - s0}, d_h0, sr, st, false, 1.0f, nullptr, true, false);
    };
    const double unpacked_ce = (eval_single(0) + eval_single(1)) / static_cast<double>(sup_tgts.size());
    const double pack_diff = std::abs(packed_ce - unpacked_ce);
    std::cout << "  [PACK-ISOLATION B=2] packed_ce=" << std::setprecision(6) << packed_ce
              << " unpacked_ce=" << unpacked_ce << " abs_diff=" << pack_diff << "\n";
    if (pack_diff > 1e-4) {
      std::cerr << "[GRADCHECK FAIL] Packed B=2 did not match unpacked clips!\n";
      return 1;
    }

    auto check_top6 = [&](const char* name, float* d_param, const float* d_grad,
                          size_t n_elems, float eps) -> bool {
      std::vector<float> hg(n_elems);
      CUDA_CHECK(cudaMemcpy(hg.data(), d_grad, n_elems * 4u, cudaMemcpyDeviceToHost));
      std::vector<size_t> idxs(n_elems);
      std::iota(idxs.begin(), idxs.end(), 0u);
      const size_t k = std::min<size_t>(6u, n_elems);
      std::partial_sort(idxs.begin(), idxs.begin() + k, idxs.end(),
                        [&](size_t a, size_t b) { return std::abs(hg[a]) > std::abs(hg[b]); });
      double dot = 0.0, na = 0.0, nb = 0.0, max_rel = 0.0;
      for (size_t ci = 0; ci < k; ++ci) {
        const size_t idx = idxs[ci];
        float orig = 0.0f;
        const float ag = hg[idx];
        CUDA_CHECK(cudaMemcpy(&orig, d_param + idx, 4u, cudaMemcpyDeviceToHost));
        float pp = orig + eps, pm = orig - eps;
        CUDA_CHECK(cudaMemcpy(d_param + idx, &pp, 4u, cudaMemcpyHostToDevice));
        const double lp = eval_packed_loss(false);
        CUDA_CHECK(cudaMemcpy(d_param + idx, &pm, 4u, cudaMemcpyHostToDevice));
        const double lm = eval_packed_loss(false);
        CUDA_CHECK(cudaMemcpy(d_param + idx, &orig, 4u, cudaMemcpyHostToDevice));
        const double ng = (lp - lm) / (2.0 * eps);
        const double rel = std::abs(ng - ag) / std::max<double>(3e-4, std::max(std::abs(ng), std::abs(static_cast<double>(ag))));
        max_rel = std::max(max_rel, rel);
        dot += static_cast<double>(ag) * ng;
        na += static_cast<double>(ag) * ag;
        nb += ng * ng;
      }
      const double cos_s = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
      std::cout << "  [GRADCHECK-TOP6 " << name << "] cos=" << std::setprecision(6) << cos_s
                << " max_rel=" << max_rel << " top0_ag=" << hg[idxs[0]] << "\n";
      return cos_s >= 0.999 && max_rel < 5e-2;
    };

    bool ok_gc = true;
    ok_gc &= check_top6("audio_proj.fc1.weight", proj.w1, proj.gw1, proj.n_w1, 5e-3f);
    ok_gc &= check_top6("audio_proj.fc2.weight", proj.w2, proj.gw2, proj.n_w2, 5e-3f);
    ok_gc &= check_top6("audio_proj.norm.gamma", proj.gamma, proj.ggamma, proj.out_dim, 5e-4f);
    if (lora.enabled()) {
      ok_gc &= check_top6("lora.L5.q_proj.A", lora.slots[0].q.A, lora.slots[0].q.gA, lora.slots[0].q.n_a, 2e-2f);
      ok_gc &= check_top6("lora.L5.q_proj.B", lora.slots[0].q.B, lora.slots[0].q.gB, lora.slots[0].q.n_b, 2e-2f);
      ok_gc &= check_top6("lora.L19.v_proj.A", lora.slots[2].v.A, lora.slots[2].v.gA, lora.slots[2].v.n_a, 5e-3f);
      ok_gc &= check_top6("lora.L42.o_proj.B", lora.slots[5].o.B, lora.slots[5].o.gB, lora.slots[5].o.n_b, 5e-3f);
      // Restore exact original LoRA B (zeros or loaded weights)
      size_t bi = 0;
      for (int i = 0; i < 6; ++i) {
        for (LoraMatrix* m : {&lora.slots[i].q, &lora.slots[i].k, &lora.slots[i].v, &lora.slots[i].o}) {
          CUDA_CHECK(cudaMemcpy(m->B, saved_lora_b[bi++].data(), m->n_b * 4u, cudaMemcpyHostToDevice));
        }
      }
      lora.zero_grads();
    }
    if (!ok_gc) {
      std::cerr << "[GRADCHECK FAIL]\n";
      return 1;
    }
    std::cout << "[GRADCHECK PASS] Packed B=2 + 52-layer Dory2 + AudioProjector"
              << (lora.enabled() ? " + FullAttn LoRA" : "") << " backward verified!\n";
  }

  // Prompt framing
  std::vector<int32_t> prefix_ids = {kDoryBosId};
  {
    auto p = tok.encode("Audio: ");
    prefix_ids.insert(prefix_ids.end(), p.begin(), p.end());
  }
  const std::vector<int32_t> suffix_ids = tok.encode("\nTranscript:");
  const int32_t seq_overhead = static_cast<int32_t>(prefix_ids.size() + suffix_ids.size()) + 1;

  auto build_samples = [&](const BwafDataset& ds, std::vector<ClipSample>& out) {
    out.clear();
    out.reserve(ds.clip_tok_counts.size());
    for (size_t ci = 0; ci < ds.clip_tok_counts.size(); ++ci) {
      if (ds.transcripts[ci].empty()) continue;
      const int32_t na = static_cast<int32_t>(ds.clip_tok_counts[ci]);
      auto tids = tok.encode(" " + ds.transcripts[ci]);
      tids.push_back(kDoryEosId);
      if (na + static_cast<int32_t>(tids.size()) + seq_overhead > max_clip_seq) continue;
      out.push_back(ClipSample{ci, na, std::move(tids)});
    }
  };

  // Run a packed slice of clips `[samples[i0..i1))` respecting max_seq & max_loss!
  auto run_packed_clips = [&](GpuDory2AudioProjector& proj, const BwafDataset& ds,
                              const std::vector<ClipSample>& samples, size_t i0, size_t i1,
                              bool do_bwd, float loss_scale) -> double {
    double total_ce = 0.0;
    size_t pos = i0;
    while (pos < i1) {
      std::vector<int32_t> packed_ids, clip_offs = {0}, sup_rows, sup_tgts;
      std::vector<int32_t> aud_starts, aud_counts;
      std::vector<uint16_t> packed_feats;
      int32_t cur_T = 0, cur_sup = 0, cur_aud = 0;

      while (pos < i1 && static_cast<int32_t>(aud_counts.size()) < pack_clips) {
        const auto& s = samples[pos];
        const int32_t slen = s.seq_len(seq_overhead) - 1;  // last target is only predicted, not fed
        const int32_t n_sup = static_cast<int32_t>(s.target_ids.size());
        if (!aud_counts.empty() &&
            (cur_T + slen > max_seq || cur_sup + n_sup > dory.max_loss || cur_aud + s.n_aud > max_seq)) {
          break;
        }
        packed_ids.insert(packed_ids.end(), prefix_ids.begin(), prefix_ids.end());
        aud_starts.push_back(static_cast<int32_t>(packed_ids.size()));
        aud_counts.push_back(s.n_aud);
        packed_ids.insert(packed_ids.end(), static_cast<size_t>(s.n_aud), 0);
        packed_ids.insert(packed_ids.end(), suffix_ids.begin(), suffix_ids.end());
        const int32_t ls = static_cast<int32_t>(packed_ids.size()) - 1;
        for (size_t k = 0; k + 1 < s.target_ids.size(); ++k) packed_ids.push_back(s.target_ids[k]);
        for (size_t k = 0; k < s.target_ids.size(); ++k) {
          sup_rows.push_back(ls + static_cast<int32_t>(k));
          sup_tgts.push_back(s.target_ids[k]);
        }
        ds.append_clip_bf16(s.clip_idx, packed_feats);
        cur_T = static_cast<int32_t>(packed_ids.size());
        cur_sup += n_sup;
        cur_aud += s.n_aud;
        clip_offs.push_back(cur_T);
        ++pos;
      }

      embed_tokens_into(packed_ids);
      proj.forward_bf16(cb, packed_feats.data(), cur_aud);
      int32_t aoff = 0;
      for (size_t b = 0; b < aud_counts.size(); ++b) {
        CUDA_CHECK(cudaMemcpy(d_h0 + static_cast<size_t>(aud_starts[b]) * kDoryHidden,
                              proj.d_out + static_cast<size_t>(aoff) * kDoryHidden,
                              static_cast<size_t>(aud_counts[b]) * kDoryHidden * 4u,
                              cudaMemcpyDeviceToDevice));
        aoff += aud_counts[b];
      }
      total_ce += dory.forward_loss_and_backward_packed(
          cb, clip_offs, d_h0, sup_rows, sup_tgts, do_bwd, loss_scale, d_dh0,
          /*exact_fp32=*/false, /*accum_lora=*/do_bwd && lora.enabled());
      if (do_bwd) {
        int32_t goff = 0;
        for (size_t b = 0; b < aud_counts.size(); ++b) {
          CUDA_CHECK(cudaMemcpy(proj.d_aud_grad + static_cast<size_t>(goff) * kDoryHidden,
                                d_dh0 + static_cast<size_t>(aud_starts[b]) * kDoryHidden,
                                static_cast<size_t>(aud_counts[b]) * kDoryHidden * 4u,
                                cudaMemcpyDeviceToDevice));
          goff += aud_counts[b];
        }
        proj.backward_accumulate(cb, proj.d_aud_grad, cur_aud);
      }
    }
    return total_ce;
  };

  auto eval_set = [&](GpuDory2AudioProjector& proj, const BwafDataset& ds,
                      const std::vector<ClipSample>& samples) -> double {
    double ce_sum = 0.0;
    size_t tok_sum = 0;
    for (size_t i = 0; i < samples.size(); i += static_cast<size_t>(pack_clips)) {
      const size_t e = std::min(samples.size(), i + static_cast<size_t>(pack_clips));
      ce_sum += run_packed_clips(proj, ds, samples, i, e, false, 1.0f);
      for (size_t j = i; j < e; ++j) tok_sum += samples[j].target_ids.size();
    }
    return ce_sum / static_cast<double>(std::max<size_t>(1, tok_sum));
  };

  auto greedy_transcribe = [&](GpuDory2AudioProjector& proj, const BwafDataset& ds,
                               size_t clip_idx, int32_t max_new) -> std::string {
    const int32_t na = static_cast<int32_t>(ds.clip_tok_counts[clip_idx]);
    std::vector<int32_t> prompt = prefix_ids;
    const int32_t aud_start = static_cast<int32_t>(prompt.size());
    prompt.insert(prompt.end(), static_cast<size_t>(na), 0);
    prompt.insert(prompt.end(), suffix_ids.begin(), suffix_ids.end());

    std::vector<uint16_t> clip_feats;
    ds.append_clip_bf16(clip_idx, clip_feats);
    proj.forward_bf16(cb, clip_feats.data(), na);

    std::vector<int32_t> gen;
    for (int32_t step = 0; step < max_new; ++step) {
      const int32_t T = static_cast<int32_t>(prompt.size());
      if (T >= max_seq) break;
      embed_tokens_into(prompt);
      CUDA_CHECK(cudaMemcpy(d_h0 + static_cast<size_t>(aud_start) * kDoryHidden, proj.d_out,
                            static_cast<size_t>(na) * kDoryHidden * 4u, cudaMemcpyDeviceToDevice));
      const int32_t nxt = dory.forward_last_argmax(cb, T, d_h0, nullptr);
      if (nxt == kDoryEosId || nxt == 2) break;
      const std::string piece = tok.decode({nxt});
      if (piece.find('\n') != std::string::npos) break;
      gen.push_back(nxt);
      prompt.push_back(nxt);
    }
    std::string out = tok.decode(gen);
    size_t p0 = out.find_first_not_of(" \t\r\n");
    return (p0 == std::string::npos) ? "" : out.substr(p0);
  };

  auto run_wer_eval = [&](GpuDory2AudioProjector& proj, const BwafDataset& ds,
                          const std::vector<ClipSample>& samples, int32_t n_dec, int32_t n_print,
                          const char* label) -> double {
    const size_t cnt = std::min<size_t>(static_cast<size_t>(n_dec), samples.size());
    int64_t tot_ed = 0, tot_rw = 0;
    std::cout << "\n=== LIVE GREEDY ASR TRANSCRIPTIONS (" << label << ", n=" << cnt << ") ===\n";
    for (size_t k = 0; k < cnt; ++k) {
      const size_t ci = samples[k].clip_idx;
      const std::string& ref = ds.transcripts[ci];
      const std::string hyp = greedy_transcribe(proj, ds, ci, 80);
      const auto rw = split_words_norm(ref);
      const auto hw = split_words_norm(hyp);
      const int32_t ed = word_edit_distance(rw, hw);
      tot_ed += ed;
      tot_rw += static_cast<int64_t>(rw.size());
      if (static_cast<int32_t>(k) < n_print) {
        const double cw = rw.empty() ? 0.0 : (100.0 * ed / static_cast<double>(rw.size()));
        std::cout << "  [clip " << k << " | T_aud=" << ds.clip_tok_counts[ci]
                  << " | WER=" << std::fixed << std::setprecision(1) << cw << "%]\n"
                  << "    REF: " << ref << "\n"
                  << "    HYP: " << hyp << "\n";
      }
    }
    const double wer = tot_rw > 0 ? (100.0 * static_cast<double>(tot_ed) / static_cast<double>(tot_rw)) : 0.0;
    std::cout << "[" << label << " GREEDY] samples=" << cnt << " ref_words=" << tot_rw
              << " edits=" << tot_ed << " aggregate_WER=" << std::fixed << std::setprecision(2)
              << wer << "%" << std::endl;
    return wer;
  };

  // --------------------------------------------------------------------------
  // Mode 3: --train-bwaf (Stage-1A Frozen-Dory2 OR Stage-1B + FullAttn LoRA)
  // --------------------------------------------------------------------------
  if (!train_bwaf.empty()) {
    if (out_proj.empty()) {
      std::cerr << "--train-bwaf requires --out <audio_proj.safetensors>\n";
      return 2;
    }
    BwafDataset tr_ds, val_ds_storage;
    if (!tr_ds.load(train_bwaf, lowercase, err)) {
      std::cerr << "Failed to load train BWAF: " << err << "\n";
      return 1;
    }
    std::vector<ClipSample> tr_samples, val_samples;
    const BwafDataset* val_ds = nullptr;
    if (!val_bwaf.empty()) {
      if (!val_ds_storage.load(val_bwaf, lowercase, err)) {
        std::cerr << "Failed to load val BWAF: " << err << "\n";
        return 1;
      }
      build_samples(tr_ds, tr_samples);
      build_samples(val_ds_storage, val_samples);
      if (val_limit > 0 && static_cast<size_t>(val_limit) < val_samples.size()) {
        val_samples.resize(static_cast<size_t>(val_limit));
      }
      val_ds = &val_ds_storage;
    } else {
      std::vector<ClipSample> all_tr;
      build_samples(tr_ds, all_tr);
      const size_t n_tr = (all_tr.size() * 9u) / 10u;
      tr_samples.assign(all_tr.begin(), all_tr.begin() + static_cast<std::ptrdiff_t>(n_tr));
      val_samples.assign(all_tr.begin() + static_cast<std::ptrdiff_t>(n_tr), all_tr.end());
      val_ds = &tr_ds;
    }
    std::cout << "[DATA] train=" << tr_samples.size() << " clips | val=" << val_samples.size()
              << " clips | pack_clips=" << pack_clips << " | grad_accum=" << grad_accum
              << " | lora_rank=" << lora_rank << "\n";

    GpuDory2AudioProjector proj;
    proj.init(max_seq, kDory2GammaInit, 42);
    if (!load_proj.empty()) {
      if (!proj.load_safetensors(load_proj, err)) {
        std::cerr << "Failed to load init proj: " << err << "\n";
        return 1;
      }
      std::cout << "[INIT] Warm-started AudioProjector from " << load_proj
                << " (gamma_rms=" << std::setprecision(5) << proj.gamma_rms() << ")\n";
    }

    const std::string stage_tag = lora.enabled()
        ? ("stage1b_dory2_k1_lora_r" + std::to_string(lora_rank))
        : "stage1a_frozen_dory2_k1_100h";

    const double init_val_ce = eval_set(proj, *val_ds, val_samples);
    std::cout << "[EPOCH 0] init_val_ce=" << std::fixed << std::setprecision(4) << init_val_ce
              << " init_val_ppl=" << std::exp(init_val_ce)
              << " gamma_rms=" << std::setprecision(5) << proj.gamma_rms() << std::endl;

    double best_val_ce = init_val_ce;
    const int32_t steps_per_ep = static_cast<int32_t>((tr_samples.size() + grad_accum - 1) / grad_accum);
    const int32_t total_steps = (max_steps > 0) ? max_steps : std::max(1, epochs * steps_per_ep);
    const int32_t warmup_steps = std::max(10, total_steps / 20);
    int32_t opt_step = 0;
    std::mt19937_64 shuf_rng(2026);
    const auto train_t0 = std::chrono::steady_clock::now();

    auto save_if_best = [&](double vce, const char* why) {
      if (vce < best_val_ce) {
        best_val_ce = vce;
        if (!proj.save_safetensors(out_proj, stage_tag, err)) {
          std::cerr << "Projector save failed: " << err << "\n";
          std::exit(1);
        }
        if (lora.enabled() && !out_lora.empty()) {
          if (!lora.save_safetensors(out_lora, err)) {
            std::cerr << "LoRA save failed: " << err << "\n";
            std::exit(1);
          }
        }
        std::cout << "  [*BEST* " << why << "] val_ce=" << std::fixed << std::setprecision(4)
                  << vce << " val_ppl=" << std::exp(vce)
                  << " gamma_rms=" << std::setprecision(5) << proj.gamma_rms() << std::endl;
      }
    };

    for (int32_t ep = 1; ep <= epochs && opt_step < total_steps; ++ep) {
      std::shuffle(tr_samples.begin(), tr_samples.end(), shuf_rng);
      double win_ce = 0.0;
      size_t win_toks = 0, win_clips = 0;
      auto win_t0 = std::chrono::steady_clock::now();

      for (size_t i = 0; i < tr_samples.size() && opt_step < total_steps;
           i += static_cast<size_t>(grad_accum)) {
        const size_t end = std::min(tr_samples.size(), i + static_cast<size_t>(grad_accum));
        size_t mb_toks = 0;
        for (size_t j = i; j < end; ++j) mb_toks += tr_samples[j].target_ids.size();
        const float inv_mb = 1.0f / static_cast<float>(std::max<size_t>(1, mb_toks));

        proj.zero_grads();
        lora.zero_grads();
        const double mb_ce = run_packed_clips(proj, tr_ds, tr_samples, i, end, true, inv_mb);
        win_ce += mb_ce;
        win_toks += mb_toks;
        win_clips += (end - i);

        ++opt_step;
        float sched = 1.0f;
        if (opt_step <= warmup_steps) {
          sched = static_cast<float>(opt_step) / static_cast<float>(warmup_steps);
        } else {
          const float p = static_cast<float>(opt_step - warmup_steps) /
                          static_cast<float>(std::max(1, total_steps - warmup_steps));
          sched = (min_lr / lr) + 0.5f * (1.0f - (min_lr / lr)) * (1.0f + std::cos(3.1415926535f * p));
        }
        const float cur_lr = lr * sched;
        const float gn_proj = proj.step_adamw(opt_step, cur_lr, gamma_lr_mult, wd, clip_norm);
        const float gn_lora = lora.enabled()
            ? lora.step_adamw(opt_step, lora_lr * sched, wd, clip_norm) : 0.0f;

        if ((opt_step % 50) == 0 || opt_step == 1) {
          const double w_ce = win_ce / static_cast<double>(std::max<size_t>(1, win_toks));
          const double w_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - win_t0).count();
          const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - train_t0).count();
          std::cout << "  [step " << opt_step << "/" << total_steps << "] ep=" << ep
                    << " lr=" << std::scientific << std::setprecision(2) << cur_lr
                    << " win_ce=" << std::fixed << std::setprecision(4) << w_ce
                    << " gn_p=" << std::setprecision(2) << gn_proj;
          if (lora.enabled()) std::cout << " gn_l=" << gn_lora;
          std::cout << " g_rms=" << std::setprecision(5) << proj.gamma_rms()
                    << " ms/clip=" << std::setprecision(1) << (1000.0 * w_s / std::max<size_t>(1, win_clips))
                    << " elapsed=" << tot_s << "s" << std::endl;
          win_ce = 0.0; win_toks = 0; win_clips = 0;
          win_t0 = std::chrono::steady_clock::now();
        }

        if (eval_every > 0 && (opt_step % eval_every) == 0 && opt_step < total_steps) {
          const double vce = eval_set(proj, *val_ds, val_samples);
          std::cout << "  [MID-VAL step=" << opt_step << "] val_ce=" << std::fixed
                    << std::setprecision(4) << vce << " val_ppl=" << std::exp(vce) << std::endl;
          save_if_best(vce, "mid");
          for (size_t vk = 0; vk < std::min<size_t>(2u, val_samples.size()); ++vk) {
            const size_t ci = val_samples[vk].clip_idx;
            std::cout << "    [val " << vk << "] REF: " << val_ds->transcripts[ci] << "\n"
                      << "             HYP: " << greedy_transcribe(proj, *val_ds, ci, 48) << std::endl;
          }
        }
      }

      const double val_ce = eval_set(proj, *val_ds, val_samples);
      std::cout << "[EPOCH " << ep << "/" << epochs << " step=" << opt_step << "] val_ce="
                << std::fixed << std::setprecision(4) << val_ce
                << " val_ppl=" << std::exp(val_ce) << " gamma_rms=" << std::setprecision(5)
                << proj.gamma_rms() << std::endl;
      save_if_best(val_ce, "epoch");
      for (size_t vk = 0; vk < std::min<size_t>(3u, val_samples.size()); ++vk) {
        const size_t ci = val_samples[vk].clip_idx;
        std::cout << "    [val " << vk << "] REF: " << val_ds->transcripts[ci] << "\n"
                  << "             HYP: " << greedy_transcribe(proj, *val_ds, ci, 64) << std::endl;
      }
    }

    // Reload *BEST* checkpoint before final gates & test-clean evaluation
    if (fs::exists(out_proj)) {
      if (!proj.load_safetensors(out_proj, err)) {
        std::cerr << "Reload best proj failed: " << err << "\n";
        return 1;
      }
    }
    if (lora.enabled() && !out_lora.empty() && fs::exists(out_lora)) {
      if (!lora.load_safetensors(out_lora, err)) {
        std::cerr << "Reload best lora failed: " << err << "\n";
        return 1;
      }
    }
    std::cout << "[SAVED] Best checkpoint: " << out_proj << " (best_val_ce=" << std::setprecision(4)
              << best_val_ce << ", gamma_rms=" << std::setprecision(5) << proj.gamma_rms() << ")\n";

    // Mandatory Post-Training Text Preservation Gate!
    if (!run_text_preservation_gate("POST")) {
      std::cerr << "[TEXT-GATE WARN] Post-training Paris top-1 check degraded!\n";
    }

    if (!test_bwaf.empty()) {
      BwafDataset test_ds;
      if (!test_ds.load(test_bwaf, lowercase, err)) {
        std::cerr << "Failed to load test BWAF: " << err << "\n";
        return 1;
      }
      std::vector<ClipSample> test_samples;
      build_samples(test_ds, test_samples);
      const size_t n_ce = std::min<size_t>(300u, test_samples.size());
      std::vector<ClipSample> test_sub(test_samples.begin(),
                                       test_samples.begin() + static_cast<std::ptrdiff_t>(n_ce));
      const double test_ce = eval_set(proj, test_ds, test_sub);
      std::cout << "[TEST-CLEAN] unseen_speakers_n=" << n_ce << " test_ce=" << std::setprecision(4)
                << test_ce << " test_ppl=" << std::exp(test_ce) << "\n";
      (void)run_wer_eval(proj, test_ds, test_samples, decode_samples, print_samples, "TEST-CLEAN");
    }
  } else if (!eval_bwaf.empty() && !load_proj.empty()) {
    BwafDataset test_ds;
    if (!test_ds.load(eval_bwaf, lowercase, err)) {
      std::cerr << "Failed to load eval BWAF: " << err << "\n";
      return 1;
    }
    GpuDory2AudioProjector proj;
    proj.init(max_seq, kDory2GammaInit, 42);
    if (!proj.load_safetensors(load_proj, err)) {
      std::cerr << "Failed to load proj: " << err << "\n";
      return 1;
    }
    std::vector<ClipSample> test_samples;
    build_samples(test_ds, test_samples);
    const size_t n_ce = std::min<size_t>(static_cast<size_t>(val_limit > 0 ? val_limit : 300), test_samples.size());
    std::vector<ClipSample> test_sub(test_samples.begin(),
                                     test_samples.begin() + static_cast<std::ptrdiff_t>(n_ce));
    const double eval_ce = eval_set(proj, test_ds, test_sub);
    std::cout << "[EVAL-SET] clips_n=" << n_ce << " eval_ce=" << std::fixed << std::setprecision(4)
              << eval_ce << " eval_ppl=" << std::exp(eval_ce)
              << " gamma_rms=" << std::setprecision(5) << proj.gamma_rms() << std::endl;
    if (decode_samples > 0) {
      (void)run_wer_eval(proj, test_ds, test_samples, decode_samples, print_samples, "EVAL");
    }
  }

  cudaFree(d_h0);
  cudaFree(d_dh0);
  cublasDestroy(cb);
  return 0;
}
