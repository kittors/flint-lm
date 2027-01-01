#include "dataloader.hpp"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <sstream>

namespace flint {

FbinDataset::~FbinDataset() {
    close();
}

Status FbinDataset::open(const std::string& path_spec, u32 expected_vocab_size) {
    close();
    if (path_spec.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Empty .fbin path");
    }

    std::vector<std::string> paths;
    std::stringstream ss(path_spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) paths.push_back(item);
    }
    if (paths.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "No valid .fbin paths in spec: " + path_spec);
    }

    u64 offset = 0;
    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            close();
            return Status::Error(StatusCode::IO_ERROR, "Cannot open .fbin shard: " + p);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FbinHeader))) {
            ::close(fd);
            close();
            return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .fbin shard size: " + p);
        }
        const u64 fsize = static_cast<u64>(st.st_size);
        void* mapped = ::mmap(nullptr, static_cast<std::size_t>(fsize), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            close();
            return Status::Error(StatusCode::IO_ERROR, "mmap failed for .fbin shard: " + p);
        }
#ifdef MADV_SEQUENTIAL
        ::madvise(mapped, static_cast<std::size_t>(fsize), MADV_SEQUENTIAL);
#endif

        FbinHeader hdr{};
        std::memcpy(&hdr, mapped, sizeof(hdr));
        Status vst = validate_fbin_header(hdr, fsize);
        if (!vst.ok()) {
            ::munmap(mapped, static_cast<std::size_t>(fsize));
            close();
            return vst;
        }
        if (expected_vocab_size != 0 && hdr.vocab_size != expected_vocab_size) {
            ::munmap(mapped, static_cast<std::size_t>(fsize));
            close();
            return Status::Error(StatusCode::FORMAT_ERROR,
                                 "Shard vocab_size mismatch in " + p);
        }
        if (vocab_size_ == 0) {
            vocab_size_ = hdr.vocab_size;
        } else if (vocab_size_ != hdr.vocab_size) {
            ::munmap(mapped, static_cast<std::size_t>(fsize));
            close();
            return Status::Error(StatusCode::FORMAT_ERROR, "Inconsistent vocab_size across .fbin shards");
        }
        if (hdr.num_tokens == 0) {
            ::munmap(mapped, static_cast<std::size_t>(fsize));
            continue;
        }

        Shard s;
        s.path          = p;
        s.mapped        = mapped;
        s.file_size     = fsize;
        s.tokens        = reinterpret_cast<const u16*>(static_cast<const u8*>(mapped) + sizeof(FbinHeader));
        s.num_tokens    = hdr.num_tokens;
        s.global_offset = offset;
        offset         += hdr.num_tokens;
        shards_.push_back(std::move(s));
    }

    total_tokens_ = offset;
    if (total_tokens_ < 2) {
        close();
        return Status::Error(StatusCode::FORMAT_ERROR, "Dataset must contain at least 2 tokens");
    }
    return Status::Ok();
}

void FbinDataset::close() {
    for (auto& s : shards_) {
        if (s.mapped != nullptr && s.mapped != MAP_FAILED) {
            ::munmap(s.mapped, static_cast<std::size_t>(s.file_size));
        }
    }
    shards_.clear();
    total_tokens_ = 0;
    vocab_size_   = 0;
}

void FbinDataset::read_tokens_i32(u64 start_pos, u64 count, i32* dst_i32) const {
    if (total_tokens_ == 0 || count == 0) return;

    u64 remaining = count;
    u64 pos = start_pos % total_tokens_;
    u64 out_idx = 0;

    while (remaining > 0) {
        // Binary search shard containing `pos`
        std::size_t lo = 0, hi = shards_.size();
        while (lo + 1 < hi) {
            std::size_t mid = lo + (hi - lo) / 2;
            if (shards_[mid].global_offset <= pos) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const Shard& s = shards_[lo];
        const u64 local_off = pos - s.global_offset;
        const u64 take = std::min<u64>(remaining, s.num_tokens - local_off);
        const u16* src = s.tokens + local_off;
        for (u64 i = 0; i < take; ++i) {
            dst_i32[out_idx + i] = static_cast<i32>(src[i]);
        }
        out_idx   += take;
        remaining -= take;
        pos       += take;
        if (pos >= total_tokens_) {
            pos -= total_tokens_;
        }
    }
}

AsyncFbinDataLoader::~AsyncFbinDataLoader() {
    stop();
}

Status AsyncFbinDataLoader::init(const std::string& path_spec,
                                 u32 batch_size,
                                 u32 seq_len,
                                 u64 initial_cursor,
                                 u32 expected_vocab_size) {
    stop();
    if (batch_size == 0 || seq_len == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Invalid batch_size or seq_len");
    }

    Status st = dataset_.open(path_spec, expected_vocab_size);
    if (!st.ok()) {
        return st;
    }

    B_               = batch_size;
    T_               = seq_len;
    produce_cursor_  = initial_cursor % dataset_.total_tokens();
    consumed_cursor_ = produce_cursor_;
    consume_idx_     = 0;
    produce_idx_     = 0;

    const std::size_t bytes = static_cast<std::size_t>(B_) * T_ * sizeof(i32);
    for (int i = 0; i < 2; ++i) {
        slots_[i].ready = false;
        cudaError_t e1 = cudaHostAlloc(reinterpret_cast<void**>(&slots_[i].h_inputs),  bytes, cudaHostAllocDefault);
        cudaError_t e2 = cudaHostAlloc(reinterpret_cast<void**>(&slots_[i].h_targets), bytes, cudaHostAllocDefault);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            stop();
            return Status::Error(StatusCode::CUDA_ERROR, "cudaHostAlloc failed for AsyncFbinDataLoader");
        }
    }
    cudaEvent_t ev = nullptr;
    FLINT_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    copy_event_ = ev;

    running_ = true;
    worker_  = std::thread(&AsyncFbinDataLoader::prefetch_loop, this);
    return Status::Ok();
}

void AsyncFbinDataLoader::stop() {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        running_ = false;
    }
    cv_empty_.notify_all();
    cv_ready_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (copy_event_ != nullptr) {
        cudaEventDestroy(static_cast<cudaEvent_t>(copy_event_));
        copy_event_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (slots_[i].h_inputs) {
            cudaFreeHost(slots_[i].h_inputs);
            slots_[i].h_inputs = nullptr;
        }
        if (slots_[i].h_targets) {
            cudaFreeHost(slots_[i].h_targets);
            slots_[i].h_targets = nullptr;
        }
        slots_[i].ready = false;
    }
    dataset_.close();
}

void AsyncFbinDataLoader::fill_slot(PinnedSlot& slot) {
    const u64 stride = static_cast<u64>(T_) + 1ULL;
    std::vector<i32> tmp(static_cast<std::size_t>(stride));

    for (u32 b = 0; b < B_; ++b) {
        dataset_.read_tokens_i32(produce_cursor_, stride, tmp.data());
        std::memcpy(slot.h_inputs  + static_cast<std::size_t>(b) * T_, tmp.data(),     static_cast<std::size_t>(T_) * sizeof(i32));
        std::memcpy(slot.h_targets + static_cast<std::size_t>(b) * T_, tmp.data() + 1, static_cast<std::size_t>(T_) * sizeof(i32));
        produce_cursor_ = (produce_cursor_ + T_) % dataset_.total_tokens();
    }
    slot.cursor_after = produce_cursor_;
}

void AsyncFbinDataLoader::prefetch_loop() {
    while (true) {
        int idx = 0;
        {
            std::unique_lock<std::mutex> lk(mutex_);
            cv_empty_.wait(lk, [&]() { return !running_ || !slots_[produce_idx_].ready; });
            if (!running_) break;
            idx = produce_idx_;
        }

        fill_slot(slots_[idx]);

        {
            std::lock_guard<std::mutex> lk(mutex_);
            slots_[idx].ready = true;
            produce_idx_ = 1 - produce_idx_;
        }
        cv_ready_.notify_one();
    }
}

Status AsyncFbinDataLoader::next_batch(i32* d_inputs, i32* d_targets, u64* out_cursor_after, cudaStream_t stream) {
    int idx = 0;
    {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_ready_.wait(lk, [&]() { return !running_ || slots_[consume_idx_].ready; });
        if (!running_ && !slots_[consume_idx_].ready) {
            return Status::Error(StatusCode::RUNTIME_ERROR, "AsyncFbinDataLoader stopped");
        }
        idx = consume_idx_;
    }

    const std::size_t bytes = static_cast<std::size_t>(B_) * T_ * sizeof(i32);
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_inputs,  slots_[idx].h_inputs,  bytes, cudaMemcpyHostToDevice, stream));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_targets, slots_[idx].h_targets, bytes, cudaMemcpyHostToDevice, stream));
    // Record lightweight event right after H2D copy so we only wait for copy completion, not later kernels.
    auto ev = static_cast<cudaEvent_t>(copy_event_);
    FLINT_CUDA_CHECK(cudaEventRecord(ev, stream));
    FLINT_CUDA_CHECK(cudaEventSynchronize(ev));

    consumed_cursor_ = slots_[idx].cursor_after;
    if (out_cursor_after) {
        *out_cursor_after = consumed_cursor_;
    }

    {
        std::lock_guard<std::mutex> lk(mutex_);
        slots_[idx].ready = false;
        consume_idx_ = 1 - consume_idx_;
    }
    cv_empty_.notify_one();
    return Status::Ok();
}

} // namespace flint
