// SPDX-License-Identifier: Apache-2.0
// Minimal zero-dependency Linux io_uring ring for DMA-BUF and host fixed buffers.

#ifndef __FASTSAFETENSORS_IO_URING_RING_HPP__
#define __FASTSAFETENSORS_IO_URING_RING_HPP__

#ifdef __linux__

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fst_iouring {

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif

constexpr uint8_t OP_READ_FIXED = 4;
constexpr uint8_t OP_WRITE_FIXED = 5;

constexpr uint8_t SQE_FIXED_FILE = 1U << 0;

constexpr uint32_t SETUP_CQSIZE = 1U << 3;
constexpr uint32_t SETUP_COOP_TASKRUN = 1U << 8;
constexpr uint32_t SETUP_TASKRUN_FLAG = 1U << 9;
constexpr uint32_t SETUP_SINGLE_ISSUER = 1U << 12;
constexpr uint32_t SETUP_DEFER_TASKRUN = 1U << 13;

constexpr uint32_t ENTER_GETEVENTS = 1U << 0;

constexpr off_t OFF_SQ_RING = 0;
constexpr off_t OFF_CQ_RING = 0x8000000ULL;
constexpr off_t OFF_SQES = 0x10000000ULL;

constexpr uint32_t REGISTER_FILES = 2;
constexpr uint32_t UNREGISTER_FILES = 3;
constexpr uint32_t REGISTER_BUFFERS2 = 15;
constexpr uint32_t REGISTER_BUFFERS_UPDATE = 16;

constexpr uint32_t RSRC_REGISTER_SPARSE = 1U << 0;
constexpr uint32_t RSRC_UPDATE_EXTENDED = 1U << 1;
constexpr uint32_t REGBUF_TYPE_DMABUF = 2;

constexpr uint32_t FEAT_SINGLE_MMAP = 1U << 0;

struct sqring_offsets_t {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t flags;
    uint32_t dropped;
    uint32_t array;
    uint32_t resv1;
    uint64_t user_addr;
};

struct cqring_offsets_t {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t overflow;
    uint32_t cqes;
    uint32_t flags;
    uint32_t resv1;
    uint64_t user_addr;
};

struct params_t {
    uint32_t sq_entries;
    uint32_t cq_entries;
    uint32_t flags;
    uint32_t sq_thread_cpu;
    uint32_t sq_thread_idle;
    uint32_t features;
    uint32_t wq_fd;
    uint32_t resv[3];
    sqring_offsets_t sq_off;
    cqring_offsets_t cq_off;
};

struct rsrc_register_t {
    uint32_t nr;
    uint32_t flags;
    uint64_t resv2;
    uint64_t data;
    uint64_t tags;
};

struct rsrc_update2_t {
    uint32_t offset;
    uint32_t flags;
    uint64_t data;
    uint64_t tags;
    uint32_t nr;
    uint32_t resv2;
};

struct regbuf_desc_t {
    uint32_t type;
    uint32_t flags;
    uint64_t size;
    uint64_t uaddr;
    int32_t dmabuf_fd;
    int32_t target_fd;
    uint64_t resv[6];
};
static_assert(sizeof(regbuf_desc_t) == 80, "io_uring_regbuf_desc must be 80 bytes");

struct sqe_t {
    uint8_t opcode;
    uint8_t flags;
    uint16_t ioprio;
    int32_t fd;
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint32_t rw_flags;
    uint64_t user_data;
    uint16_t buf_index;
    uint16_t personality;
    int32_t splice_fd_in;
    uint64_t addr3;
    uint64_t pad2;
};
static_assert(sizeof(sqe_t) == 64, "io_uring_sqe must be 64 bytes");

struct cqe_t {
    uint64_t user_data;
    int32_t res;
    uint32_t flags;
};
static_assert(sizeof(cqe_t) == 16, "io_uring_cqe must be 16 bytes");

struct OsError : public std::runtime_error {
    int err;
    OsError(int err_no, const std::string& what)
        : std::runtime_error(what + ": " + std::strerror(err_no)), err(err_no) {}
};

using ReadOp = std::tuple<uint64_t, int, uint64_t, uint32_t>;

class CppIoUring {
public:
    CppIoUring(int entries = 64, int buffer_slots = 64, bool coop_taskrun = true,
               bool defer_taskrun = false)
        : fd_(-1),
          sq_mm_(MAP_FAILED),
          cq_mm_(MAP_FAILED),
          sqes_mm_(MAP_FAILED),
          sq_mm_size_(0),
          cq_mm_size_(0),
          sqes_mm_size_(0),
          single_mmap_(false),
          sq_head_(nullptr),
          sq_tail_(nullptr),
          sq_array_(nullptr),
          sq_mask_(0),
          sq_entries_(0),
          cq_head_(nullptr),
          cq_tail_(nullptr),
          cq_cqes_(nullptr),
          cq_mask_(0),
          pending_(0),
          inflight_(0),
          next_user_data_(1),
          buffer_slots_(buffer_slots),
          features_(0),
          setup_flags_(0),
          closed_(false) {
        if (entries <= 0 || buffer_slots <= 0) {
            throw std::invalid_argument("entries and buffer_slots must be positive");
        }

        params_t params{};
        uint32_t candidate_flags[3];
        int num_candidates = 0;
        if (defer_taskrun) {
            candidate_flags[num_candidates++] =
                SETUP_CQSIZE | SETUP_SINGLE_ISSUER | SETUP_DEFER_TASKRUN;
        }
        if (coop_taskrun) {
            candidate_flags[num_candidates++] =
                SETUP_CQSIZE | SETUP_COOP_TASKRUN | SETUP_TASKRUN_FLAG;
        }
        candidate_flags[num_candidates++] = SETUP_CQSIZE;

        long fd = -1;
        int last_err = 0;
        for (int i = 0; i < num_candidates; ++i) {
            std::memset(&params, 0, sizeof(params));
            params.flags = candidate_flags[i];
            params.cq_entries = static_cast<uint32_t>(entries) * 2U;
            fd = ::syscall(__NR_io_uring_setup, static_cast<uint32_t>(entries), &params);
            if (fd >= 0) {
                setup_flags_ = candidate_flags[i];
                break;
            }
            last_err = errno;
            if (last_err != EINVAL) {
                throw OsError(last_err, "io_uring_setup");
            }
        }
        if (fd < 0) {
            throw OsError(last_err, "io_uring_setup");
        }

        fd_ = static_cast<int>(fd);
        features_ = params.features;

        try {
            size_t sq_size = static_cast<size_t>(params.sq_off.array) +
                             static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
            size_t cq_size = static_cast<size_t>(params.cq_off.cqes) +
                             static_cast<size_t>(params.cq_entries) * sizeof(cqe_t);

            if (params.features & FEAT_SINGLE_MMAP) {
                single_mmap_ = true;
                sq_mm_size_ = (sq_size > cq_size) ? sq_size : cq_size;
                sq_mm_ = ::mmap(nullptr, sq_mm_size_, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, fd_, OFF_SQ_RING);
                if (sq_mm_ == MAP_FAILED) {
                    throw OsError(errno, "mmap(sq_ring)");
                }
                cq_mm_ = sq_mm_;
                cq_mm_size_ = sq_mm_size_;
            } else {
                sq_mm_size_ = sq_size;
                sq_mm_ = ::mmap(nullptr, sq_mm_size_, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, fd_, OFF_SQ_RING);
                if (sq_mm_ == MAP_FAILED) {
                    throw OsError(errno, "mmap(sq_ring)");
                }
                cq_mm_size_ = cq_size;
                cq_mm_ = ::mmap(nullptr, cq_mm_size_, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, fd_, OFF_CQ_RING);
                if (cq_mm_ == MAP_FAILED) {
                    throw OsError(errno, "mmap(cq_ring)");
                }
            }

            sqes_mm_size_ = static_cast<size_t>(params.sq_entries) * sizeof(sqe_t);
            sqes_mm_ = ::mmap(nullptr, sqes_mm_size_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, fd_, OFF_SQES);
            if (sqes_mm_ == MAP_FAILED) {
                throw OsError(errno, "mmap(sqes)");
            }

            auto* sq_base = static_cast<uint8_t*>(sq_mm_);
            auto* cq_base = static_cast<uint8_t*>(cq_mm_);
            sq_head_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
            sq_tail_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
            sq_mask_ = *reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
            sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);
            sq_entries_ = params.sq_entries;

            cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
            cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
            cq_mask_ = *reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
            cq_cqes_ = reinterpret_cast<cqe_t*>(cq_base + params.cq_off.cqes);

            slot_used_.assign(static_cast<size_t>(buffer_slots), false);
            for (int i = 0; i < buffer_slots; ++i) {
                free_slots_.push_back(i);
            }
            register_sparse_(static_cast<uint32_t>(buffer_slots));
        } catch (...) {
            close();
            throw;
        }
    }

    ~CppIoUring() { close(); }

    CppIoUring(const CppIoUring&) = delete;
    CppIoUring& operator=(const CppIoUring&) = delete;

    int register_dmabuf(int dmabuf_fd, int target_fd) {
        ensure_open_();
        int index = take_slot_();
        regbuf_desc_t desc{};
        desc.type = REGBUF_TYPE_DMABUF;
        desc.flags = 0;
        desc.size = 0;
        desc.uaddr = 0;
        desc.dmabuf_fd = dmabuf_fd;
        desc.target_fd = target_fd;
        try {
            update_slot_(static_cast<uint32_t>(index), &desc, RSRC_UPDATE_EXTENDED);
        } catch (...) {
            return_slot_front_(index);
            throw;
        }
        return index;
    }

    int register_host(uintptr_t addr, size_t length) {
        ensure_open_();
        int index = take_slot_();
        struct iovec iov{};
        iov.iov_base = reinterpret_cast<void*>(addr);
        iov.iov_len = length;
        try {
            update_slot_(static_cast<uint32_t>(index), &iov, 0);
        } catch (...) {
            return_slot_front_(index);
            throw;
        }
        return index;
    }

    void unregister(int index) {
        ensure_open_();
        if (index < 0 || index >= buffer_slots_ || !slot_used_[static_cast<size_t>(index)]) {
            throw std::invalid_argument("invalid or unused buffer slot");
        }
        struct iovec iov{};
        iov.iov_base = nullptr;
        iov.iov_len = 0;
        update_slot_(static_cast<uint32_t>(index), &iov, 0);
        slot_used_[static_cast<size_t>(index)] = false;
        free_slots_.push_back(index);
    }

    void register_files(const std::vector<int>& fds) {
        ensure_open_();
        if (fds.empty()) {
            throw std::invalid_argument("fds must be nonempty");
        }
        register_call_(REGISTER_FILES, fds.data(), static_cast<uint32_t>(fds.size()));
    }

    void unregister_files() {
        ensure_open_();
        register_call_(UNREGISTER_FILES, nullptr, 0);
    }

    uint64_t read_fixed(int fd, uint64_t file_off, int slot, uint64_t buf_addr,
                        uint64_t length, bool fixed_file = false) {
        return queue_rw_fixed_(OP_READ_FIXED, fd, file_off, slot, buf_addr, length, fixed_file);
    }

    uint64_t write_fixed(int fd, uint64_t file_off, int slot, uint64_t buf_addr,
                         uint64_t length, bool fixed_file = false) {
        return queue_rw_fixed_(OP_WRITE_FIXED, fd, file_off, slot, buf_addr, length, fixed_file);
    }

    int submit(int wait_nr = 0) {
        ensure_open_();
        uint32_t to_submit = pending_;
        if (to_submit == 0 && wait_nr <= 0) {
            return 0;
        }
        uint32_t min_complete = (wait_nr > 0) ? static_cast<uint32_t>(wait_nr) : 0U;
        uint32_t flags = (min_complete > 0) ? ENTER_GETEVENTS : 0U;
        long rc = enter_(to_submit, min_complete, flags);
        pending_ -= static_cast<uint32_t>(rc);
        inflight_ += static_cast<uint32_t>(rc);
        reap_();
        return static_cast<int>(rc);
    }

    int32_t wait(uint64_t user_data) {
        ensure_open_();
        while (true) {
            auto it = completions_.find(user_data);
            if (it != completions_.end()) {
                int32_t res = it->second;
                completions_.erase(it);
                return res;
            }
            if (pending_ > 0) {
                submit(1);
                continue;
            }
            if (inflight_ == 0) {
                throw std::runtime_error("request was never submitted");
            }
            enter_(0, 1, ENTER_GETEVENTS);
            reap_();
        }
    }

    std::vector<uint64_t> submit_read_runs(int fd, const std::vector<ReadOp>& ops,
                                           uint32_t queue_depth, bool fixed_file = false) {
        ensure_open_();
        uint32_t qd = (queue_depth > 0) ? queue_depth : 1U;
        if (qd > sq_entries_) {
            qd = sq_entries_;
        }
        std::vector<uint64_t> tokens;
        tokens.reserve(ops.size());
        for (const auto& op : ops) {
            while (inflight_ + pending_ >= qd) {
                submit(1);
            }
            uint64_t ud = queue_rw_fixed_(OP_READ_FIXED, fd, std::get<0>(op),
                                          std::get<1>(op), std::get<2>(op),
                                          static_cast<uint64_t>(std::get<3>(op)),
                                          fixed_file);
            tokens.push_back(ud);
        }
        if (pending_ > 0) {
            submit(0);
        }
        return tokens;
    }

    std::vector<int32_t> wait_batch(const std::vector<uint64_t>& user_datas) {
        ensure_open_();
        std::vector<int32_t> results;
        results.reserve(user_datas.size());
        for (uint64_t ud : user_datas) {
            results.push_back(wait(ud));
        }
        return results;
    }

    std::vector<int32_t> read_fixed_runs(int fd, const std::vector<ReadOp>& ops,
                                         uint32_t queue_depth, bool fixed_file = false) {
        auto tokens = submit_read_runs(fd, ops, queue_depth, fixed_file);
        return wait_batch(tokens);
    }

    void close() noexcept {
        if (closed_) {
            return;
        }
        closed_ = true;
        if (sqes_mm_ != MAP_FAILED) {
            ::munmap(sqes_mm_, sqes_mm_size_);
            sqes_mm_ = MAP_FAILED;
        }
        if (sq_mm_ != MAP_FAILED) {
            ::munmap(sq_mm_, sq_mm_size_);
            sq_mm_ = MAP_FAILED;
        }
        if (!single_mmap_ && cq_mm_ != MAP_FAILED) {
            ::munmap(cq_mm_, cq_mm_size_);
        }
        cq_mm_ = MAP_FAILED;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    int fd() const { return fd_; }
    uint32_t pending() const { return pending_; }
    uint32_t inflight() const { return inflight_; }
    int buffer_slots() const { return buffer_slots_; }
    uint32_t features() const { return features_; }
    uint32_t setup_flags() const { return setup_flags_; }

private:
    void ensure_open_() const {
        if (closed_ || fd_ < 0) {
            throw std::runtime_error("io_uring instance is closed");
        }
    }

    void register_call_(uint32_t opcode, const void* arg, uint32_t nr_args) {
        long rc = ::syscall(__NR_io_uring_register, static_cast<uint32_t>(fd_),
                            opcode, arg, nr_args);
        if (rc < 0) {
            throw OsError(errno, "io_uring_register(opcode=" + std::to_string(opcode) + ")");
        }
    }

    void register_sparse_(uint32_t count) {
        rsrc_register_t reg{};
        reg.nr = count;
        reg.flags = RSRC_REGISTER_SPARSE;
        register_call_(REGISTER_BUFFERS2, &reg, sizeof(reg));
    }

    void update_slot_(uint32_t index, const void* data, uint32_t flags) {
        rsrc_update2_t up{};
        up.offset = index;
        up.flags = flags;
        up.data = reinterpret_cast<uintptr_t>(data);
        up.tags = 0;
        up.nr = 1;
        up.resv2 = 0;
        register_call_(REGISTER_BUFFERS_UPDATE, &up, sizeof(up));
    }

    int take_slot_() {
        if (free_slots_.empty()) {
            throw std::runtime_error("io_uring fixed-buffer table is full");
        }
        int idx = free_slots_.front();
        free_slots_.pop_front();
        slot_used_[static_cast<size_t>(idx)] = true;
        return idx;
    }

    void return_slot_front_(int idx) {
        slot_used_[static_cast<size_t>(idx)] = false;
        free_slots_.push_front(idx);
    }

    uint64_t queue_rw_fixed_(uint8_t opcode, int fd, uint64_t file_off, int slot,
                             uint64_t buf_addr, uint64_t length, bool fixed_file) {
        ensure_open_();
        if (length == 0 || length >= (1ULL << 32)) {
            throw std::invalid_argument("read/write length out of range");
        }
        uint32_t tail = *sq_tail_;
        uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (static_cast<uint32_t>(tail - head) >= sq_entries_) {
            throw std::runtime_error("submission queue is full; call submit() first");
        }
        uint32_t idx = tail & sq_mask_;
        uint64_t user_data = next_user_data_++;
        auto* sqes = static_cast<sqe_t*>(sqes_mm_);
        sqe_t& sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = opcode;
        sqe.flags = fixed_file ? SQE_FIXED_FILE : 0;
        sqe.fd = fd;
        sqe.off = file_off;
        sqe.addr = buf_addr;
        sqe.len = static_cast<uint32_t>(length);
        sqe.user_data = user_data;
        sqe.buf_index = static_cast<uint16_t>(slot);
        sq_array_[idx] = idx;
        __atomic_store_n(sq_tail_, tail + 1U, __ATOMIC_RELEASE);
        ++pending_;
        return user_data;
    }

    long enter_(uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
        while (true) {
            long rc = ::syscall(__NR_io_uring_enter, static_cast<uint32_t>(fd_),
                                to_submit, min_complete, flags, nullptr,
                                static_cast<size_t>(0));
            if (rc >= 0) {
                return rc;
            }
            if (errno == EINTR) {
                continue;
            }
            throw OsError(errno, "io_uring_enter");
        }
    }

    void reap_() {
        uint32_t head = *cq_head_;
        uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        while (head != tail) {
            const cqe_t& cqe = cq_cqes_[head & cq_mask_];
            completions_[cqe.user_data] = cqe.res;
            --inflight_;
            ++head;
        }
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    }

    int fd_;
    void* sq_mm_;
    void* cq_mm_;
    void* sqes_mm_;
    size_t sq_mm_size_;
    size_t cq_mm_size_;
    size_t sqes_mm_size_;
    bool single_mmap_;

    uint32_t* sq_head_;
    uint32_t* sq_tail_;
    uint32_t* sq_array_;
    uint32_t sq_mask_;
    uint32_t sq_entries_;

    uint32_t* cq_head_;
    uint32_t* cq_tail_;
    cqe_t* cq_cqes_;
    uint32_t cq_mask_;

    uint32_t pending_;
    uint32_t inflight_;
    uint64_t next_user_data_;
    int buffer_slots_;
    uint32_t features_;
    uint32_t setup_flags_;
    bool closed_;

    std::deque<int> free_slots_;
    std::vector<bool> slot_used_;
    std::unordered_map<uint64_t, int32_t> completions_;
};

}  // namespace fst_iouring

#endif  // __linux__

#endif  // __FASTSAFETENSORS_IO_URING_RING_HPP__
