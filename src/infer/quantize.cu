#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/kernels.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace flint {

namespace {

bool is_quantizable_linear(const std::string& name) {
    return name.find(".attn.wq.weight")    != std::string::npos ||
           name.find(".attn.wk.weight")    != std::string::npos ||
           name.find(".attn.wv.weight")    != std::string::npos ||
           name.find(".attn.wo.weight")    != std::string::npos ||
           name.find(".ffn.w_gate.weight") != std::string::npos ||
           name.find(".ffn.w_up.weight")   != std::string::npos ||
           name.find(".ffn.w_down.weight") != std::string::npos;
}

std::string strip_weight_suffix(const std::string& name) {
    const std::string suffix = ".weight";
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return name.substr(0, name.size() - suffix.size());
    }
    return name;
}

struct OutputTensorBlob {
    FlintTensorEntry entry{};
    std::vector<u8>  data;
};

void print_quantize_usage() {
    std::printf(
        "Usage: flint quantize --input <in.flint> --output <out.flint> --mode <bf16|int8|w4a16> [options]\n"
        "  --input <path>       Input BF16 .flint file (required)\n"
        "  --output <path>      Output .flint file (required)\n"
        "  --mode <mode>        Target format: bf16 | int8 | w4a16 (default w4a16)\n"
        "  --group-size <N>     Group size for W4A16 (default 128)\n"
        "  --device <id>        CUDA device ID (default 0)\n");
}

} // namespace

int cmd_quantize(int argc, char** argv) {
    std::string input_path, output_path;
    std::string mode = "w4a16";
    u32 group_size = 128;
    i32 device_id  = 0;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[quantize] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_quantize_usage(); return 0; }
        else if (a == "--input" || a == "-i")  { if (auto* v = need(a.c_str())) input_path = v; else return 1; }
        else if (a == "--output" || a == "-o") { if (auto* v = need(a.c_str())) output_path = v; else return 1; }
        else if (a == "--mode" || a == "-m")   { if (auto* v = need(a.c_str())) mode = v; else return 1; }
        else if (a == "--group-size")          { if (auto* v = need(a.c_str())) group_size = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--device")              { if (auto* v = need(a.c_str())) device_id = std::atoi(v); else return 1; }
        else { std::fprintf(stderr, "[quantize] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (input_path.empty() || output_path.empty()) {
        std::fprintf(stderr, "[quantize][ERROR] --input and --output are required.\n");
        return 1;
    }

    DType target_dtype = DType::W4A16;
    if (mode == "bf16")       target_dtype = DType::BF16;
    else if (mode == "int8")  target_dtype = DType::INT8;
    else if (mode == "w4a16") target_dtype = DType::W4A16;
    else {
        std::fprintf(stderr, "[quantize][ERROR] Unsupported --mode '%s' (expected bf16|int8|w4a16)\n", mode.c_str());
        return 1;
    }

    // mmap input BF16 .flint
    int fd = ::open(input_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[quantize][ERROR] Cannot open input: %s\n", input_path.c_str());
        return 1;
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(FlintHeader))) {
        ::close(fd);
        std::fprintf(stderr, "[quantize][ERROR] Invalid input file size.\n");
        return 1;
    }
    const u64 in_size = static_cast<u64>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(in_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        std::fprintf(stderr, "[quantize][ERROR] mmap failed.\n");
        return 1;
    }

    const auto* base = static_cast<const u8*>(mapped);
    FlintHeader in_hdr{};
    std::memcpy(&in_hdr, base, sizeof(in_hdr));
    Status vst = validate_flint_header(in_hdr, in_size);
    if (!vst.ok() || in_hdr.weight_dtype != static_cast<u32>(DType::BF16)) {
        ::munmap(mapped, static_cast<std::size_t>(in_size));
        std::fprintf(stderr, "[quantize][ERROR] Input must be a valid BF16 .flint file (%s)\n", vst.message.c_str());
        return 1;
    }

    FLINT_CUDA_CHECK(cudaSetDevice(device_id));
    NvmlGuard guard;
    VramGuardConfig vcfg;
    vcfg.device_id = device_id;
    (void)guard.init(vcfg);

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    const auto* in_entries = reinterpret_cast<const FlintTensorEntry*>(base + sizeof(FlintHeader));
    std::vector<OutputTensorBlob> out_blobs;
    out_blobs.reserve(in_hdr.num_tensors * 3);

    u64 max_mat_bytes = 0;
    for (u32 i = 0; i < in_hdr.num_tensors; ++i) {
        max_mat_bytes = std::max(max_mat_bytes, in_entries[i].byte_size);
    }

    // Small temporary GPU buffers for single-matrix quantization (4 buffers: src, qout, scales, zeros)
    Status alloc_st = guard.check_allocation_allowed(max_mat_bytes * 4ULL, 0);
    if (!alloc_st.ok()) {
        ::munmap(mapped, static_cast<std::size_t>(in_size));
        cudaStreamDestroy(stream);
        std::fprintf(stderr, "[quantize][ERROR] %s\n", alloc_st.message.c_str());
        return 1;
    }

    bf16*     d_src    = nullptr;
    u8*       d_qout   = nullptr;
    u8*       d_scales = nullptr;
    u8*       d_zeros  = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_src,    static_cast<std::size_t>(std::max<u64>(256, max_mat_bytes))));
    FLINT_CUDA_CHECK(cudaMalloc(&d_qout,   static_cast<std::size_t>(std::max<u64>(256, max_mat_bytes))));
    FLINT_CUDA_CHECK(cudaMalloc(&d_scales, static_cast<std::size_t>(std::max<u64>(256, max_mat_bytes))));
    FLINT_CUDA_CHECK(cudaMalloc(&d_zeros,  static_cast<std::size_t>(std::max<u64>(256, max_mat_bytes))));

    u32 quantized_layers = 0;
    double sq_err_sum = 0.0;
    double sq_ref_sum = 0.0;

    for (u32 i = 0; i < in_hdr.num_tensors; ++i) {
        const FlintTensorEntry& e = in_entries[i];
        const std::string tname(e.name);
        const u8* src_bytes = base + in_hdr.data_offset + e.byte_offset;

        if (target_dtype == DType::BF16 || !is_quantizable_linear(tname) || e.ndim != 2) {
            OutputTensorBlob blob;
            blob.entry = e;
            blob.data.assign(src_bytes, src_bytes + e.byte_size);
            out_blobs.push_back(std::move(blob));
            continue;
        }

        const i32 N = static_cast<i32>(e.shape[0]);
        const i32 K = static_cast<i32>(e.shape[1]);
        const std::string prefix = strip_weight_suffix(tname);
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_src, src_bytes, static_cast<std::size_t>(e.byte_size),
                                         cudaMemcpyHostToDevice, stream));

        if (target_dtype == DType::INT8) {
            auto* d_wq = reinterpret_cast<i8*>(d_qout);
            auto* d_sc = reinterpret_cast<float*>(d_scales);
            kernels::quantize_bf16_to_int8(d_src, d_wq, d_sc, N, K, stream);
            FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

            OutputTensorBlob w_blob, s_blob;
            std::memset(&w_blob.entry, 0, sizeof(FlintTensorEntry));
            std::snprintf(w_blob.entry.name, sizeof(w_blob.entry.name), "%s.weight", prefix.c_str());
            w_blob.entry.dtype     = static_cast<u32>(DType::INT8);
            w_blob.entry.ndim      = 2;
            w_blob.entry.shape[0]  = static_cast<u64>(N);
            w_blob.entry.shape[1]  = static_cast<u64>(K);
            w_blob.entry.byte_size = static_cast<u64>(N) * K * sizeof(i8);
            w_blob.data.resize(static_cast<std::size_t>(w_blob.entry.byte_size));
            FLINT_CUDA_CHECK(cudaMemcpy(w_blob.data.data(), d_wq, w_blob.data.size(), cudaMemcpyDeviceToHost));

            std::memset(&s_blob.entry, 0, sizeof(FlintTensorEntry));
            std::snprintf(s_blob.entry.name, sizeof(s_blob.entry.name), "%s.scale", prefix.c_str());
            s_blob.entry.dtype     = static_cast<u32>(DType::FP32);
            s_blob.entry.ndim      = 1;
            s_blob.entry.shape[0]  = static_cast<u64>(N);
            s_blob.entry.byte_size = static_cast<u64>(N) * sizeof(float);
            s_blob.data.resize(static_cast<std::size_t>(s_blob.entry.byte_size));
            FLINT_CUDA_CHECK(cudaMemcpy(s_blob.data.data(), d_sc, s_blob.data.size(), cudaMemcpyDeviceToHost));

            // Compute relative L2 quantization error on host for telemetry
            const auto* ref_bf16 = reinterpret_cast<const bf16*>(src_bytes);
            const auto* q_i8     = reinterpret_cast<const i8*>(w_blob.data.data());
            const auto* sc_f32   = reinterpret_cast<const float*>(s_blob.data.data());
            for (i32 r = 0; r < N; ++r) {
                const float sc = sc_f32[r];
                for (i32 c = 0; c < K; ++c) {
                    const double orig = static_cast<double>(bf16_to_float(ref_bf16[static_cast<std::size_t>(r) * K + c]));
                    const double recon = static_cast<double>(q_i8[static_cast<std::size_t>(r) * K + c]) * sc;
                    const double diff = orig - recon;
                    sq_err_sum += diff * diff;
                    sq_ref_sum += orig * orig;
                }
            }

            out_blobs.push_back(std::move(w_blob));
            out_blobs.push_back(std::move(s_blob));
            ++quantized_layers;
        } else if (target_dtype == DType::W4A16) {
            if (K % static_cast<i32>(group_size) != 0 || K % 8 != 0) {
                std::fprintf(stderr, "[quantize][ERROR] Tensor %s K=%d not divisible by group_size=%u or 8\n",
                             tname.c_str(), K, group_size);
                ::munmap(mapped, static_cast<std::size_t>(in_size));
                cudaFree(d_src); cudaFree(d_qout); cudaFree(d_scales); cudaFree(d_zeros); cudaStreamDestroy(stream);
                return 1;
            }
            const u32 num_groups = static_cast<u32>(K) / group_size;
            auto* d_wp = reinterpret_cast<u32*>(d_qout);
            auto* d_sc = reinterpret_cast<bf16*>(d_scales);
            auto* d_zr = reinterpret_cast<bf16*>(d_zeros);
            kernels::quantize_bf16_to_w4a16(d_src, d_wp, d_sc, d_zr, N, K, static_cast<i32>(group_size), stream);
            FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

            OutputTensorBlob w_blob, s_blob, z_blob;
            std::memset(&w_blob.entry, 0, sizeof(FlintTensorEntry));
            std::snprintf(w_blob.entry.name, sizeof(w_blob.entry.name), "%s.weight", prefix.c_str());
            w_blob.entry.dtype            = static_cast<u32>(DType::UINT32);
            w_blob.entry.ndim             = 2;
            w_blob.entry.shape[0]         = static_cast<u64>(N);
            w_blob.entry.shape[1]         = static_cast<u64>(K / 8);
            w_blob.entry.byte_size        = static_cast<u64>(N) * (K / 8) * sizeof(u32);
            w_blob.entry.quant_group_size = group_size;
            w_blob.data.resize(static_cast<std::size_t>(w_blob.entry.byte_size));
            FLINT_CUDA_CHECK(cudaMemcpy(w_blob.data.data(), d_wp, w_blob.data.size(), cudaMemcpyDeviceToHost));

            std::memset(&s_blob.entry, 0, sizeof(FlintTensorEntry));
            std::snprintf(s_blob.entry.name, sizeof(s_blob.entry.name), "%s.scale", prefix.c_str());
            s_blob.entry.dtype            = static_cast<u32>(DType::BF16);
            s_blob.entry.ndim             = 2;
            s_blob.entry.shape[0]         = static_cast<u64>(N);
            s_blob.entry.shape[1]         = static_cast<u64>(num_groups);
            s_blob.entry.byte_size        = static_cast<u64>(N) * num_groups * sizeof(bf16);
            s_blob.entry.quant_group_size = group_size;
            s_blob.data.resize(static_cast<std::size_t>(s_blob.entry.byte_size));
            FLINT_CUDA_CHECK(cudaMemcpy(s_blob.data.data(), d_sc, s_blob.data.size(), cudaMemcpyDeviceToHost));

            std::memset(&z_blob.entry, 0, sizeof(FlintTensorEntry));
            std::snprintf(z_blob.entry.name, sizeof(z_blob.entry.name), "%s.zero", prefix.c_str());
            z_blob.entry.dtype            = static_cast<u32>(DType::BF16);
            z_blob.entry.ndim             = 2;
            z_blob.entry.shape[0]         = static_cast<u64>(N);
            z_blob.entry.shape[1]         = static_cast<u64>(num_groups);
            z_blob.entry.byte_size        = static_cast<u64>(N) * num_groups * sizeof(bf16);
            z_blob.entry.quant_group_size = group_size;
            z_blob.data.resize(static_cast<std::size_t>(z_blob.entry.byte_size));
            FLINT_CUDA_CHECK(cudaMemcpy(z_blob.data.data(), d_zr, z_blob.data.size(), cudaMemcpyDeviceToHost));

            // Relative L2 error measurement
            const auto* ref_bf16 = reinterpret_cast<const bf16*>(src_bytes);
            const auto* wp_u32   = reinterpret_cast<const u32*>(w_blob.data.data());
            const auto* sc_bf16  = reinterpret_cast<const bf16*>(s_blob.data.data());
            const auto* zr_bf16  = reinterpret_cast<const bf16*>(z_blob.data.data());
            const i32 k_words = K / 8;
            for (i32 r = 0; r < N; ++r) {
                for (i32 c = 0; c < K; ++c) {
                    const u32 g = static_cast<u32>(c) / group_size;
                    const u32 word = wp_u32[static_cast<std::size_t>(r) * k_words + (c >> 3)];
                    const u32 q4   = (word >> ((c & 7) * 4)) & 0xFU;
                    const float sc = bf16_to_float(sc_bf16[static_cast<std::size_t>(r) * num_groups + g]);
                    const float zr = bf16_to_float(zr_bf16[static_cast<std::size_t>(r) * num_groups + g]);
                    const double orig  = static_cast<double>(bf16_to_float(ref_bf16[static_cast<std::size_t>(r) * K + c]));
                    const double recon = (static_cast<double>(q4) - static_cast<double>(zr)) * static_cast<double>(sc);
                    const double diff  = orig - recon;
                    sq_err_sum += diff * diff;
                    sq_ref_sum += orig * orig;
                }
            }

            out_blobs.push_back(std::move(w_blob));
            out_blobs.push_back(std::move(s_blob));
            out_blobs.push_back(std::move(z_blob));
            ++quantized_layers;
        }
    }

    ::munmap(mapped, static_cast<std::size_t>(in_size));
    cudaFree(d_src);
    cudaFree(d_qout);
    cudaFree(d_scales);
    cudaFree(d_zeros);
    cudaStreamDestroy(stream);

    // Serialize output .flint with 256B aligned tensor payloads
    ModelConfig mcfg = model_config_from_header(in_hdr);
    FlintHeader out_hdr = make_flint_header(
        mcfg, target_dtype,
        target_dtype == DType::W4A16 ? group_size : 0U,
        static_cast<u32>(out_blobs.size()));

    u64 rel_off = 0;
    for (auto& b : out_blobs) {
        b.entry.byte_offset = rel_off;
        rel_off = align_up(rel_off + b.entry.byte_size, TENSOR_ALIGNMENT);
    }
    out_hdr.total_file_bytes = out_hdr.data_offset + rel_off;

    std::ofstream ofs(output_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[quantize][ERROR] Cannot write output: %s\n", output_path.c_str());
        return 1;
    }
    ofs.write(reinterpret_cast<const char*>(&out_hdr), sizeof(out_hdr));
    for (const auto& b : out_blobs) {
        ofs.write(reinterpret_cast<const char*>(&b.entry), sizeof(FlintTensorEntry));
    }
    const u64 table_end = sizeof(FlintHeader) + out_blobs.size() * sizeof(FlintTensorEntry);
    const std::vector<char> zeros(TENSOR_ALIGNMENT, 0);
    if (out_hdr.data_offset > table_end) {
        ofs.write(zeros.data(), static_cast<std::streamsize>(out_hdr.data_offset - table_end));
    }
    for (const auto& b : out_blobs) {
        ofs.write(reinterpret_cast<const char*>(b.data.data()), static_cast<std::streamsize>(b.data.size()));
        const u64 pad = align_up(b.entry.byte_size, TENSOR_ALIGNMENT) - b.entry.byte_size;
        if (pad > 0) ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
    }
    if (!ofs) {
        std::fprintf(stderr, "[quantize][ERROR] Failed writing output file.\n");
        return 1;
    }

    const double rel_l2 = (sq_ref_sum > 0.0) ? std::sqrt(sq_err_sum / sq_ref_sum) * 100.0 : 0.0;
    const double ratio  = static_cast<double>(in_size) / static_cast<double>(out_hdr.total_file_bytes);
    std::printf("[quantize][DONE] %s -> %s (%s, group=%u)\n"
                "  Quantized %u linear matrices | Size: %.2f MiB -> %.2f MiB (%.2fx compression) | Rel-L2 error: %.3f%%\n",
                input_path.c_str(), output_path.c_str(), dtype_name(target_dtype),
                target_dtype == DType::W4A16 ? group_size : 0U,
                quantized_layers,
                static_cast<double>(in_size) / static_cast<double>(MiB),
                static_cast<double>(out_hdr.total_file_bytes) / static_cast<double>(MiB),
                ratio, rel_l2);
    return 0;
}

} // namespace flint
