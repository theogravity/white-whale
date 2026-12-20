// Each peer runs full, unchanged index tiles in its own default stream.
// The existing MoE event link makes owner keys/queries visible to the peer.
// The checked join covers both peer-written IDs and every owner-buffer read.
struct PeerEvents;
extern "C" int ds_moe_peer_begin(PeerEvents **link, int primary, int peer);
extern "C" void ds_moe_peer_free(PeerEvents *link);

namespace {
constexpr int peer_index_unavailable = -1099;
constexpr size_t peer_index_limit = size_t(256) << 20;
constexpr size_t peer_index_granule = size_t(1) << 20;
size_t peer_index_round(size_t bytes) {
    return (bytes+peer_index_granule-1)/peer_index_granule*peer_index_granule;
}
struct IndexMirror {
    uint64_t identity=0, stamp=0;
    uint8_t *data=nullptr;
    size_t capacity=0, valid=0;
};
struct PeerIndexCache {
    int owner, peer;
    PeerEvents *events=nullptr;
    IndexMirror mirrors[3]{};
    uint64_t clock=0, uploaded=0, tiles=0;
    uint8_t *stage=nullptr;
    size_t stage_capacity=0, query_offset=0, weights_offset=0;
    IndexMirror *current=nullptr;
    bool active=false;
    // The last ds4_index_peer_begin returned "unavailable" because a stage or
    // mirror cudaMalloc was refused (the caller may evict and begin again).
    bool malloc_oom=false;
    // `WW_PROMPT_SYNC_DIET=1` (`ds4_index_peer_set_headroom`): a growing mirror
    // gets room for the next chunks' keys (`mirror_target`), so it is not
    // freed and allocated again (two device syncs on the peer, and a full
    // re-copy of the keys) at almost every prompt chunk.
    bool headroom=false;

    size_t bytes() const {
        size_t n=stage_capacity;
        for (const auto &m:mirrors) n+=m.capacity;
        return n;
    }
    IndexMirror *slot(uint64_t id) {
        IndexMirror *oldest=mirrors;
        for (auto &m:mirrors) {
            if (m.identity==id) return &m;
            if (m.stamp<oldest->stamp) oldest=&m;
        }
        return oldest;
    }
};
struct IndexOwnerGuard {
    int owner;
    ~IndexOwnerGuard(){ cudaSetDevice(owner); }
};
size_t peer_stage_bytes(size_t workspace,int rows) {
    return peer_index_round(workspace+size_t(rows)*ih*(idim+1)*sizeof(float));
}
int optional_peer_status(cudaError_t status) {
    if (status==cudaErrorMemoryAllocation || status==cudaErrorPeerAccessUnsupported || status==cudaErrorTooManyPeers) {
        cudaGetLastError();
        return peer_index_unavailable;
    }
    return int(status);
}
std::atomic<unsigned long long> peer_mirror_allocs{0};
// The capacity a growing mirror is allocated with. Without headroom, or when
// the budget needs an eviction anyway: exactly `mirror` (today's size). With
// headroom: up to 1.5 x `mirror`, but never more than a third of the slack
// left under the budget after the stage, the other mirrors and this one, so
// the other mirrors keep room to grow. Same value in growth and begin (both
// call it before any eviction).
size_t mirror_target(const PeerIndexCache *p, const IndexMirror *selected, size_t mirror, size_t stage) {
    if (!p->headroom || mirror <= selected->capacity) return mirror;
    size_t others=0;
    for (const auto &m:p->mirrors) if (&m!=selected) others+=m.capacity;
    const size_t st=std::max(stage,p->stage_capacity);
    if (others+st+mirror>peer_index_limit) return mirror;
    const size_t slack=peer_index_limit-others-st-mirror;
    const size_t extra=std::min(peer_index_round(mirror/2), slack/3/peer_index_granule*peer_index_granule);
    return mirror+extra;
}
int discard_mirror(IndexMirror &m) {
    if (m.data) {
        auto rc=cudaFree(m.data);
        if (rc!=cudaSuccess) return int(rc);
    }
    m=IndexMirror{};
    return 0;
}
// Pull each peer tile's two input tensors once. Re-reading weights from
// remote memory inside each score CTA costs far more than a coalesced copy.
__global__ void stage_index_inputs(const uint4 *query,const uint4 *weights,
        uint4 *peer_query,uint4 *peer_weights,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n*ih*idim/4) peer_query[i]=query[i];
    if (i<n*ih/4) peer_weights[i]=weights[i];
}
}  // namespace

extern "C" int ds4_index_peer_new(int owner,int peer,PeerIndexCache **out) {
    int supported=0;
    TRY(cudaDeviceCanAccessPeer(&supported,peer,owner));
    if (!supported) return peer_index_unavailable;
    TRY(cudaDeviceCanAccessPeer(&supported,owner,peer));
    if (!supported) return peer_index_unavailable;
    auto *cache=new(std::nothrow) PeerIndexCache{owner,peer};
    if (!cache) return peer_index_unavailable;
    *out=cache;
    return 0;
}

extern "C" size_t ds4_index_peer_bytes(const PeerIndexCache *p){return p ? p->bytes() : 0;}
extern "C" void ds4_index_peer_stats(const PeerIndexCache *p,uint64_t *bytes,uint64_t *tiles){
    *bytes=p->uploaded; *tiles=p->tiles;
}

extern "C" size_t ds4_index_peer_growth(PeerIndexCache *p,uint64_t id,size_t keys,size_t work,int rows){
    auto *slot=p->slot(id);
    size_t stage=peer_stage_bytes(work,rows);
    size_t mirror=peer_index_round(keys);
    if (stage+mirror>peer_index_limit) return SIZE_MAX;
    // A slot that `begin` would re-key starts empty there only in validity;
    // its capacity is reused, as below.
    const size_t target=mirror_target(p,slot,mirror,stage);
    return (stage>p->stage_capacity ? stage-p->stage_capacity:0) +
           (target>slot->capacity ? target-slot->capacity:0);
}
// `WW_PROMPT_SYNC_DIET=1`: set per scan by the Rust caller (src/attention_peer_index.rs).
extern "C" void ds4_index_peer_set_headroom(PeerIndexCache *p,int on){ if (p) p->headroom=on!=0; }
extern "C" unsigned long long ds4_index_peer_mirror_allocs(){ return peer_mirror_allocs.load(std::memory_order_relaxed); }

extern "C" int ds4_index_peer_finish(PeerIndexCache *p) {
    if (!p || !p->active) return 0;
    // The owner may immediately free a key, query or output allocation when
    // this returns. cudaFree on the owner need not retire a peer's UVA reads.
    IndexOwnerGuard guard{p->owner};
    auto status=cudaSetDevice(p->peer);
    if (status==cudaSuccess) status=cudaStreamSynchronize(ds_lane_or_legacy());
    int rc=int(status);
    p->active=false;
    if (rc && p->current) p->current->valid=0;
    p->current=nullptr;
    return rc;
}

// `WW_PROMPT_SYNC_DIET=1` (src/sync_diet.rs), only with the allocator's
// all-stream lifetime fences (`ds_track_streams()`): the join without the
// host wait. An event recorded on the peer's stream after its tiles; the
// owner's stream waits for it, so every later owner kernel (the readers of
// the picks the peer wrote, and the writers of the keys, queries and weights
// it read) runs after the peer's tiles, exactly as when the host waited. A
// buffer the peer still reads is neither reissued nor freed early: the pool
// reissue and the deferred frees fence the peer's legacy stream too. Without
// the fences this falls back to `ds4_index_peer_finish` (returns 1).
extern "C" int ds4_index_peer_finish_async(PeerIndexCache *p) {
    if (!p || !p->active) return 0;
    if (!ds_track_streams()) {
        int rc = ds4_index_peer_finish(p);
        return rc ? rc : 1;
    }
    IndexOwnerGuard guard{p->owner};
    cudaEvent_t done = nullptr;
    auto status = cudaSetDevice(p->peer);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventRecord(done, ds_lane_or_legacy());
    if (status == cudaSuccess) status = cudaSetDevice(p->owner);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(ds_lane_or_legacy(), done, 0);
    if (done) cudaEventDestroy(done);  // released once the recorded work completes
    if (status != cudaSuccess) {
        // Never leave the owner unordered behind the peer: take the host join.
        cudaSetDevice(p->peer);
        auto sync = cudaStreamSynchronize(ds_lane_or_legacy());
        if (sync != cudaSuccess) status = sync;
    }
    int rc = int(status);
    p->active = false;
    if (rc && p->current) p->current->valid = 0;
    p->current = nullptr;
    return rc;
}

// 1 when the last ds4_index_peer_begin was refused a cudaMalloc (its stage
// or the selected mirror is then empty, nothing was submitted).
extern "C" int ds4_index_peer_malloc_oom(const PeerIndexCache *p) { return p && p->malloc_oom; }

extern "C" int ds4_index_peer_begin(PeerIndexCache *p,uint64_t id,const void *owner_keys,
        size_t keys,size_t work,int rows) {
    IndexOwnerGuard guard{p->owner};
    p->malloc_oom=false;
    if (p->active) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(p->peer));
    size_t stage=peer_stage_bytes(work,rows), mirror=peer_index_round(keys);
    if (stage+mirror>peer_index_limit) return peer_index_unavailable;
    auto *selected=p->slot(id);
    if (selected->identity!=id) {
        selected->identity=id;
        selected->valid=0;
    }
    // Before any eviction, as `ds4_index_peer_growth` computes it.
    const size_t target=mirror_target(p,selected,mirror,stage);
    // This limit covers all mirrors and staging on this GPU, across sessions.
    while (p->bytes()-p->stage_capacity-selected->capacity +
           std::max(stage,p->stage_capacity)+std::max(mirror,selected->capacity)>peer_index_limit) {
        IndexMirror *old=nullptr;
        for (auto &m:p->mirrors)
            if (&m!=selected && m.capacity && (!old || m.stamp<old->stamp)) old=&m;
        if (!old) return peer_index_unavailable;
        int rc=discard_mirror(*old); if (rc) return rc;
    }
    if (stage>p->stage_capacity) {
        if (p->stage) { TRY(cudaFree(p->stage)); p->stage=nullptr; p->stage_capacity=0; }
        auto rc=cudaMalloc(&p->stage,stage);
        if (rc!=cudaSuccess) { p->stage=nullptr; p->malloc_oom=rc==cudaErrorMemoryAllocation; return optional_peer_status(rc); }
        p->stage_capacity=stage;
    }
    if (mirror>selected->capacity) {
        int rc=discard_mirror(*selected); if(rc) return rc;
        // With headroom the target can only be taken while the budget still
        // holds it (an eviction above may have changed nothing for it).
        size_t alloc=target;
        if (p->bytes()-p->stage_capacity+std::max(stage,p->stage_capacity)+alloc>peer_index_limit) alloc=mirror;
        auto status=cudaMalloc(&selected->data,alloc);
        if (status!=cudaSuccess) {
            selected->data=nullptr;
            p->malloc_oom=status==cudaErrorMemoryAllocation;
            return optional_peer_status(status);
        }
        selected->capacity=alloc; selected->identity=id;
        if (p->headroom) peer_mirror_allocs.fetch_add(1,std::memory_order_relaxed);
    }
    if (selected->valid>keys) selected->valid=0;
    p->query_offset=work;
    p->weights_offset=work+size_t(rows)*ih*idim*sizeof(float);
    int rc=ds_moe_peer_begin(&p->events,p->owner,p->peer);
    if (rc) return optional_peer_status(static_cast<cudaError_t>(rc));
    p->active=true;
    p->current=selected;
    selected->stamp=++p->clock;
    if (keys>selected->valid) {
        auto *src=static_cast<const uint8_t *>(static_cast<const Buffer *>(owner_keys)->ptr);
        auto status=cudaSetDevice(p->peer);
        if (status==cudaSuccess)
            status=cudaMemcpyPeerAsync(selected->data+selected->valid, p->peer, src+selected->valid, p->owner, keys-selected->valid, ds_stream());
        if (status!=cudaSuccess) {
            selected->valid=0;
            int finish=ds4_index_peer_finish(p);
            return finish ? finish:optional_peer_status(status);
        }
        p->uploaded+=keys-selected->valid;
        selected->valid=keys;
    }
    return 0;
}

extern "C" int ds4_index_peer_tile(PeerIndexCache *p,const float *query,const float *weights,
        int width,int pos,int ratio,int rows,int *picks,int mode) {
    IndexOwnerGuard guard{p->owner};
    if (!p->active || !p->current) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(p->peer));
    auto *q=reinterpret_cast<float *>(p->stage+p->query_offset);
    auto *w=reinterpret_cast<float *>(p->stage+p->weights_offset);
    stage_index_inputs<<<(rows*ih*idim/4+255)/256, 256, 0, ds_stream()>>>(reinterpret_cast<const uint4 *>(query),
        reinterpret_cast<const uint4 *>(weights),reinterpret_cast<uint4 *>(q),reinterpret_cast<uint4 *>(w),rows);
    TRY(cudaGetLastError());
    int rc=select_index_data(p->peer,p->stage,p->current->data,q,w,nullptr,width,pos,ratio,rows,picks,nullptr,mode);
    if (rc) return optional_peer_status(static_cast<cudaError_t>(rc));
    ++p->tiles;
    return 0;
}

#include "peer_index_pressure.h"
extern "C" int ds4_index_peer_trim_idle(PeerIndexCache *p) {
    return trim_idle_index(*p, int(cudaErrorNotReady), cudaGetDevice, cudaSetDevice,
                           [](void *ptr) { return int(cudaFree(ptr)); });
}

extern "C" void ds4_index_peer_free(PeerIndexCache *p) {
    if (!p) return;
    int prior=p->owner;
    cudaGetDevice(&prior);
    ds4_index_peer_finish(p);
    ds_moe_peer_free(p->events);
    if (cudaSetDevice(p->peer)==cudaSuccess) {
        for (auto &m:p->mirrors) if(m.data) cudaFree(m.data);
        if(p->stage) cudaFree(p->stage);
    }
    delete p;
    cudaSetDevice(prior);
}
#include "stream.cuh"
