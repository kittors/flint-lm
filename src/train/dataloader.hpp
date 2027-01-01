#pragma once

#include "flint/format.hpp"
#include "flint/types.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace flint {

// Zero-copy mmap view over one or more concatenated .fbin token shards.
class FbinDataset {
public:
    FbinDataset() = default;
    ~FbinDataset();

    FbinDataset(const FbinDataset&) = delete;
    FbinDataset& operator=(const FbinDataset&) = delete;

    // Supports a single .fbin path or comma-separated list of .fbin shards.
    Status open(const std::string& path_spec, u32 expected_vocab_size = 0);
    void close();

    bool is_open() const noexcept { return total_tokens_ > 0; }
    u64  total_tokens() const noexcept { return total_tokens_; }
    u32  vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_shards() const noexcept { return shards_.size(); }

    // Copy [start, start + count) tokens (wrapping seamlessly at end) into dst_i32.
    void read_tokens_i32(u64 start_pos, u64 count, i32* dst_i32) const;

private:
    struct Shard {
        std::string path;
        void*       mapped    = nullptr;
        u64         file_size = 0;
        const u16*  tokens    = nullptr;
        u64         num_tokens = 0;
        u64         global_offset = 0;
    };

    std::vector<Shard> shards_;
    u64 total_tokens_ = 0;
    u32 vocab_size_   = 0;
};

// Double-buffered pinned-memory asynchronous DataLoader for .fbin token streams.
// Background CPU thread fills pinned host buffers while the GPU executes the current micro-batch.
class AsyncFbinDataLoader {
public:
    AsyncFbinDataLoader() = default;
    ~AsyncFbinDataLoader();

    AsyncFbinDataLoader(const AsyncFbinDataLoader&) = delete;
    AsyncFbinDataLoader& operator=(const AsyncFbinDataLoader&) = delete;

    Status init(const std::string& path_spec,
                u32 batch_size,
                u32 seq_len,
                u64 initial_cursor = 0,
                u32 expected_vocab_size = 0);
    void stop();

    // Copies the next prefetched micro-batch asynchronously to device buffers on `stream`.
    // Returns the token cursor *after* this batch for exact checkpoint resume.
    Status next_batch(i32* d_inputs, i32* d_targets, u64* out_cursor_after, cudaStream_t stream = nullptr);

    u64 total_tokens() const noexcept { return dataset_.total_tokens(); }
    u64 current_cursor() const noexcept { return consumed_cursor_; }

private:
    struct PinnedSlot {
        i32* h_inputs  = nullptr;
        i32* h_targets = nullptr;
        u64  cursor_after = 0;
        bool ready = false;
    };

    void prefetch_loop();
    void fill_slot(PinnedSlot& slot);

    FbinDataset dataset_;
    u32 B_ = 0;
    u32 T_ = 0;
    u64 produce_cursor_  = 0;
    u64 consumed_cursor_ = 0;

    PinnedSlot slots_[2]{};
    int consume_idx_ = 0;
    int produce_idx_ = 0;
    void* copy_event_ = nullptr; // cudaEvent_t tracking H2D completion without draining compute stream

    std::mutex mutex_;
    std::condition_variable cv_ready_;
    std::condition_variable cv_empty_;
    std::thread worker_;
    bool running_ = false;
};

} // namespace flint
