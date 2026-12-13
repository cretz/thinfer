use crate::arbiter::{MemArbiter, MemReclaimer, RECLAIM_IDLE_POOL};
use crate::backend::{AccelFence, Backend, Binding, BufRef};
use crate::tensor::GpuBufferId;
use crate::trace;
use crate::weight::WeightId;
use std::cell::{RefCell, RefMut};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Owned physical GPU allocation. `Drop` calls `backend.free`.
///
/// `OwnedBuffer`s live in two places: inside an outstanding `WsBuf` (rented),
/// or inside the pool's free-list (idle). Either way, when they finally drop,
/// the physical buffer is released back to the backend.
pub struct OwnedBuffer<B: Backend> {
    id: GpuBufferId,
    class: u64,
    backend: Arc<B>,
}

impl<B: Backend> OwnedBuffer<B> {
    pub fn id(&self) -> GpuBufferId {
        self.id
    }
    pub fn class(&self) -> u64 {
        self.class
    }
}

impl<B: Backend> Drop for OwnedBuffer<B> {
    fn drop(&mut self) {
        tracing::trace!(
            target: trace::WS,
            op = "drop",
            id = self.id.0,
            class = self.class,
        );
        self.backend.free(self.id);
    }
}

struct WorkspaceInner<B: Backend> {
    free: HashMap<u64, Vec<OwnedBuffer<B>>>,
    /// Sum of size classes currently held in `free`. Maintained by the
    /// `alloc`, `WsBuf::Drop`, `spill`, and `drain_pool` paths. Read by
    /// the dispatch layer to exclude reusable pool bytes from the "live
    /// workspace" term in the packer budget.
    pool_bytes: u64,
    /// Sum of size classes currently rented out, and its high-water mark.
    rented_bytes: u64,
    rented_peak: u64,
    /// Strict (hard-ceiling) budget mode. When set, a pool-miss alloc that the
    /// arbiter can't fit under the budget (reclaim ran dry) FAILS with
    /// `budget_oom_error` instead of overshooting into `backend.allocate` (a
    /// real device OOM), and the pool spills down to nothing on demand. Default
    /// off (soft budget = overshoot + trace). The LTX VAE turns it on so its
    /// adaptive tiler shrinks at the budget boundary rather than after a device
    /// OOM (which can poison a long-lived device).
    strict: bool,
}

/// Pop free-list entries up to `at_least` bytes; entries drop, releasing the
/// underlying GPU buffer (and the MemAccount charge) via `OwnedBuffer::Drop`.
/// Smallest size class first: preserves the largest reusable buffers, since
/// re-allocating those is the expensive case.
///
/// A soft-budget pool never spills below its own rented high-water mark: the
/// working set comes back on the next pass (every DiT block rents the same
/// buffers), so spilling it cannot lower peak VRAM and only turns each pass
/// into fresh allocations (exportable + CUDA-imported ones are costly).
/// Activations are not budget-bounded; only the surplus above the peak goes.
fn spill_pool_locked<B: Backend>(inner: &mut WorkspaceInner<B>, at_least: u64) -> u64 {
    let at_least = if inner.strict {
        at_least
    } else {
        let surplus = (inner.pool_bytes + inner.rented_bytes).saturating_sub(inner.rented_peak);
        at_least.min(surplus)
    };
    if at_least == 0 {
        return 0;
    }
    let mut classes: Vec<u64> = inner.free.keys().copied().collect();
    classes.sort_unstable();
    let mut freed: u64 = 0;
    for class in classes {
        let bufs = inner.free.get_mut(&class).expect("class came from keys()");
        while freed < at_least && bufs.pop().is_some() {
            freed = freed.saturating_add(class);
        }
        if bufs.is_empty() {
            inner.free.remove(&class);
        }
        if freed >= at_least {
            break;
        }
    }
    inner.pool_bytes = inner.pool_bytes.saturating_sub(freed);
    if freed > 0 {
        tracing::debug!(
            target: trace::WS,
            op = "spill",
            at_least = at_least,
            freed = freed,
        );
    }
    freed
}

/// Idle-pool reclaimer for the [`MemArbiter`] chain. Registered by
/// [`Workspace::new`] at `RECLAIM_IDLE_POOL`. Holds a `Weak` to the pool's
/// inner state (not to `Workspace` itself), so a dropped per-generate
/// workspace leaves a dead entry the arbiter prunes on the next `register`.
struct PoolReclaimer<B: Backend> {
    inner: Weak<Mutex<WorkspaceInner<B>>>,
}

impl<B: Backend + Send + Sync> MemReclaimer for PoolReclaimer<B> {
    fn label(&self) -> &'static str {
        "workspace-pool"
    }

    fn alive(&self) -> bool {
        self.inner.strong_count() > 0
    }

    fn reclaim(&self, at_least: u64) -> u64 {
        match self.inner.upgrade() {
            Some(inner) => spill_pool_locked(&mut inner.lock().unwrap(), at_least),
            None => 0,
        }
    }
}

/// Size-classed pool of GPU scratch buffers used for activations.
///
/// `alloc()` returns a `WsBuf` guard. The guard's `Drop` pushes the underlying
/// `OwnedBuffer` back into the pool's free-list (LIFO per class), so the next
/// `alloc()` at the same size class hands out the same physical buffer without
/// a `backend.allocate`. When `Workspace` itself drops, the pool drops, and
/// every idle `OwnedBuffer` drops in turn — releasing the physical GPU memory.
///
/// One buffer per rent: wgpu disallows binding the same buffer object as
/// storage-read and storage-read-write in one dispatch (even at disjoint
/// offsets), so we can't sub-slice one mega-buffer for chained activations.
///
/// Size class is `bytes.next_multiple_of(256).max(256)`. Bucket policy is a
/// knob if traces ever show fragmentation.
///
/// `&self` (not `&mut self`) for `alloc`: the pool is `Arc<Mutex<_>>` inside,
/// so concurrent borrows compose. The mutex is uncontended in single-task
/// usage; it's there to make the `WsBuf::Drop` path safe alongside `alloc`.
pub struct Workspace<B: Backend> {
    backend: Arc<B>,
    inner: Arc<Mutex<WorkspaceInner<B>>>,
    /// Shared VRAM budget owner. On `alloc` miss the arbiter reclaims (this
    /// pool's idle entries, other clients' caches, evictable weights) until
    /// the pending class fits under the budget, before `backend.allocate`
    /// runs. [`MemArbiter::unlimited`] disables the gate (unit tests that
    /// don't care about VRAM accounting).
    arbiter: Arc<MemArbiter>,
}

impl<B: Backend> Workspace<B> {
    pub fn new(backend: Arc<B>, arbiter: Arc<MemArbiter>) -> Self
    where
        B: Send + Sync,
    {
        let inner = Arc::new(Mutex::new(WorkspaceInner {
            free: HashMap::new(),
            pool_bytes: 0,
            rented_bytes: 0,
            rented_peak: 0,
            strict: false,
        }));
        arbiter.register(
            RECLAIM_IDLE_POOL,
            Box::new(PoolReclaimer {
                inner: Arc::downgrade(&inner),
            }),
        );
        Self {
            backend,
            inner,
            arbiter,
        }
    }

    /// Enable/disable strict (hard-ceiling) budget allocation. See
    /// `WorkspaceInner::strict`. Idempotent; interior mutability so callers
    /// holding `&self` (e.g. inside `decode`) can scope it.
    pub fn set_strict_budget(&self, strict: bool) {
        self.inner.lock().unwrap().strict = strict;
    }

    /// Current sum of idle pool bytes. Cheap. Used by dispatch-layer
    /// callers (e.g. dit.rs packer-budget) to subtract pool from the
    /// "in-flight workspace" reading on `MemAccount` — pool buffers are
    /// reusable, so they shouldn't count against the next phase's budget.
    pub fn pool_bytes(&self) -> u64 {
        self.inner.lock().unwrap().pool_bytes
    }

    pub(crate) fn size_class(bytes: u64) -> u64 {
        bytes.next_multiple_of(256).max(256)
    }

    /// Rent a scratch buffer at least `bytes` long. Returned `WsBuf.len()` is
    /// the request size (not the rounded-up class), so kernel uniform reads
    /// of `arrayLength` stay accurate via the binding `size`.
    ///
    /// The returned guard must outlive any `submit` whose encoder reads or
    /// writes its binding. In straight-line code Rust scope handles this for
    /// free; helper functions that return an encoder while letting locally
    /// allocated `WsBuf`s drop are the pattern to avoid.
    pub fn alloc(&self, bytes: u64) -> Result<WsBuf<B>, B::Error> {
        let class = Self::size_class(bytes);
        // Pop outside the arbiter call: the reclaim chain re-enters this
        // pool via `PoolReclaimer`, so the inner lock must not be held when
        // `ensure_headroom` runs (lock order is arbiter -> client).
        let (popped, strict) = {
            let mut inner = self.inner.lock().unwrap();
            let popped = inner.free.get_mut(&class).and_then(|v| v.pop());
            if popped.is_some() {
                inner.pool_bytes = inner.pool_bytes.saturating_sub(class);
            }
            (popped, inner.strict)
        };
        let (owned, reused) = match popped {
            Some(owned) => (owned, true),
            None => {
                // Pool miss → about to grow VRAM. The arbiter reclaims
                // (idle pool entries, then evictable weights) until the new
                // class fits under the budget. In SOFT mode, if even the full
                // chain can't make room, `backend.allocate` overshoots and the
                // test budget assert surfaces the true working-set overrun. In
                // STRICT mode, a dry reclaim FAILS here (budget = hard ceiling)
                // so the caller shrinks + retries before any device OOM.
                if strict {
                    if !self
                        .arbiter
                        .reclaim_until_fits(self.backend.mem_account(), class)
                    {
                        return Err(self.backend.budget_oom_error(class));
                    }
                } else {
                    self.arbiter
                        .ensure_headroom(self.backend.mem_account(), class);
                }
                let id = self.backend.allocate(class)?;
                (
                    OwnedBuffer {
                        id,
                        class,
                        backend: Arc::clone(&self.backend),
                    },
                    false,
                )
            }
        };
        {
            let mut inner = self.inner.lock().unwrap();
            inner.rented_bytes += class;
            inner.rented_peak = inner.rented_peak.max(inner.rented_bytes);
        }
        tracing::trace!(
            target: trace::WS,
            op = "alloc",
            id = owned.id.0,
            bytes = bytes,
            class = class,
            reused = reused,
        );
        let view = BufRef {
            id: owned.id,
            offset: 0,
            len: bytes,
        };
        Ok(WsBuf {
            view,
            owned: Some(owned),
            pool: Arc::downgrade(&self.inner),
        })
    }

    /// Open a `BatchScope` — owns one command encoder and a guard vec that
    /// holds every `WsBuf` allocated through `scope.alloc` / `write_uniform`
    /// until the scope is consumed by `submit`. Guarantees no pool reuse of
    /// any in-scope buffer during the lifetime of the encoder being built,
    /// which is what makes the scope-escape bug class unconstructible:
    /// uniforms allocated for one dispatch cannot be recycled into another
    /// dispatch in the same submit.
    pub fn batch(&self) -> BatchScope<'_, B> {
        let encoder = self.backend.create_command_encoder();
        BatchScope {
            workspace: self,
            backend: &self.backend,
            encoder: RefCell::new(Some(encoder)),
            deferred: Deferred {
                backend: &self.backend,
                on: std::cell::Cell::new(false),
                mixed: std::cell::Cell::new(false),
                wgpu_dirty: std::cell::Cell::new(false),
                accel_pending: std::cell::Cell::new(false),
                backend_work: std::cell::Cell::new(false),
            },
            guards: RefCell::new(Vec::new()),
            spare: RefCell::new(Vec::new()),
            scope_id: NEXT_SCOPE_ID.fetch_add(1, Ordering::Relaxed),
            gemm_scratch: RefCell::new(None),
            _life: PhantomData,
        }
    }

    /// Drop every idle buffer in the pool, freeing the underlying GPU
    /// allocations back to the backend. Phase-boundary use: call between
    /// text_encode -> DiT -> VAE so size classes from the prior phase don't
    /// sit live in VRAM while the next phase allocates its own working set.
    /// In-flight `WsBuf` rentals are unaffected; only buffers currently in
    /// the free-list drop.
    pub fn drain_pool(&self) {
        let mut inner = self.inner.lock().unwrap();
        // `inner.free` is consumed by drain(); each Vec<OwnedBuffer> drops at
        // the iterator step, then each OwnedBuffer::Drop calls backend.free.
        let total: usize = inner.free.drain().map(|(_, v)| v.len()).sum();
        inner.pool_bytes = 0;
        tracing::debug!(
            target: trace::WS,
            op = "drain_pool",
            freed = total as u64,
        );
    }

    /// Total idle buffers currently sitting in the pool's free-list. Test /
    /// diagnostics only.
    pub fn free_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .free
            .values()
            .map(|v| v.len())
            .sum()
    }
}

/// RAII rent-guard for a pooled scratch buffer. On `Drop` the underlying
/// `OwnedBuffer` returns to the pool's free-list (or, if the pool is already
/// gone, the `OwnedBuffer` drops directly, freeing the physical buffer).
pub struct WsBuf<B: Backend> {
    /// Cached `BufRef` view of the owned buffer. Stored separately so `Deref`
    /// can return a `&BufRef` without re-constructing it each call.
    view: BufRef,
    owned: Option<OwnedBuffer<B>>,
    pool: Weak<Mutex<WorkspaceInner<B>>>,
}

impl<B: Backend> WsBuf<B> {
    pub fn id(&self) -> GpuBufferId {
        self.view.id
    }
    pub fn len(&self) -> u64 {
        self.view.len
    }
    pub fn is_empty(&self) -> bool {
        self.view.len == 0
    }
    pub fn as_buf_ref(&self) -> BufRef {
        self.view
    }
    pub fn binding(&self, slot: u32) -> Binding {
        self.view.binding(slot)
    }
}

impl<B: Backend> core::ops::Deref for WsBuf<B> {
    type Target = BufRef;
    fn deref(&self) -> &BufRef {
        &self.view
    }
}

impl<B: Backend> Drop for WsBuf<B> {
    fn drop(&mut self) {
        let owned = self.owned.take().expect("WsBuf double-drop");
        tracing::trace!(
            target: trace::WS,
            op = "release",
            id = owned.id.0,
            class = owned.class,
        );
        // Pool alive → return to free-list. Pool gone → `owned` falls out
        // of scope here and OwnedBuffer::Drop calls backend.free.
        if let Some(pool) = self.pool.upgrade() {
            let class = owned.class;
            let mut inner = pool.lock().unwrap();
            inner.rented_bytes = inner.rented_bytes.saturating_sub(class);
            inner.pool_bytes = inner.pool_bytes.saturating_add(class);
            inner.free.entry(class).or_default().push(owned);
        }
    }
}

/// Resolve a `WeightId` to a `BufRef` that's already resident on the device.
/// The runtime guarantees this resolves for every weight declared in
/// `ModuleSignature.weights` before `forward` is invoked.
pub trait WeightTable<B: Backend> {
    fn get(&self, id: &WeightId) -> Option<BufRef>;
}

/// Monotonic counter that mints a unique id for every `BatchScope`. Used by
/// the runtime cross-scope-confusion check: every `BatchBuf` carries the
/// scope_id it was minted from, every dispatch asserts buf.scope_id matches
/// the scope it's being dispatched into. Wraps after 2^64 scopes — not a
/// concern in practice.
static NEXT_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

/// A batched encoder + its scratch lifetime, the only way to allocate
/// uniforms/intermediates without risking pool reuse-into-pending-dispatch.
///
/// Construction: `workspace.batch()`. The scope owns one command encoder and
/// a `Vec<WsBuf>` of every allocation made through it. Every `scope.alloc` /
/// `scope.write_uniform` returns a `BatchBuf` handle (Copy) whose underlying
/// `WsBuf` is held in the scope until `submit` consumes the scope. Imported
/// (caller-owned) buffers flow in via `scope.import(&BufRef)` and are NOT
/// tracked in guards — the caller's borrow lifetime keeps them alive.
///
/// Use:
/// ```ignore
/// let scope = workspace.batch();
/// let dims = scope.write_uniform(&dim_bytes)?;
/// let out  = scope.alloc(out_bytes)?;
/// scope.matmul(
///     pipe, &matmul_op,
///     scope.import(&x_in), scope.import(&w_ref), dims, out,
///     n_rows, out_dim,
/// )?;
/// let owned: WsBuf<_> = scope.submit(out).await?;
/// ```
pub struct BatchScope<'wsp, B: Backend> {
    workspace: &'wsp Workspace<B>,
    backend: &'wsp B,
    encoder: RefCell<Option<B::CommandEncoder>>,
    /// Accelerator ops enqueue without per-op drains or syncs (see
    /// [`Self::accel_begin`]); [`Self::accel_end`] or submit waits for them.
    /// Declared before `guards` so it drops first (see [`Deferred`]).
    deferred: Deferred<'wsp, B>,
    guards: RefCell<Vec<WsBuf<B>>>,
    /// [`Self::recycle`]d guards (size class, id) a later [`Self::alloc`]
    /// may hand out again; they stay in `guards` until submit.
    spare: RefCell<Vec<(u64, GpuBufferId)>>,
    scope_id: u64,
    /// The NVFP4 GEMMs' activation scratch, shared by every call in the
    /// scope (see [`Self::gemm_scratch`]).
    gemm_scratch: RefCell<Option<BufRef>>,
    /// Marker to make `BatchScope<'wsp, B>` carry its lifetime even when the
    /// `'wsp` shows up only behind references; not load-bearing for safety.
    _life: PhantomData<&'wsp ()>,
}

/// [`crate::backend::Nvfp4Epilogue`] over scope buffers.
#[expect(clippy::large_enum_variant, reason = "a per-call argument")]
pub enum Nvfp4Epi<'wsp> {
    Store,
    GateAdd(BatchBuf<'wsp>, crate::backend::RowSegments),
    SwiGlu,
    QkNormRope(crate::backend::Nvfp4QkNormRope),
}

/// Deferred accelerator mode of a [`BatchScope`]. A scope dropped while
/// deferred (an error return mid-block) waits here for its enqueued
/// accelerator work before the buffers that work touches return to the pool.
struct Deferred<'wsp, B: Backend> {
    backend: &'wsp B,
    on: std::cell::Cell<bool>,
    /// [`BatchScope::accel_begin_mixed`]: backend work may interleave with
    /// the accelerator's in any order; each switch of engine waits once.
    mixed: std::cell::Cell<bool>,
    /// Mixed mode: backend work (or a queue write) is encoded since the last
    /// drain, so the next accelerator op flushes and drains first.
    wgpu_dirty: std::cell::Cell<bool>,
    /// Mixed mode: accelerator work is enqueued since the last wait, so the
    /// next backend encode or queue write waits for it first.
    accel_pending: std::cell::Cell<bool>,
    /// Backend work (an encode or queue write) since [`BatchScope::accel_begin`]
    /// or the last drain: it runs at submit, after the accelerator's, so
    /// buffers stop recycling until a drain completes it.
    backend_work: std::cell::Cell<bool>,
}

impl<B: Backend> Drop for Deferred<'_, B> {
    fn drop(&mut self) {
        if self.on.get()
            && let Some(acc) = self.backend.accelerator()
            && let Err(e) = acc.sync()
        {
            tracing::error!(target: crate::trace::ADAPTER, error = %e, "accelerator sync failed abandoning a deferred scope");
        }
    }
}

/// Await a scope's [`BatchScope::accel_end_fence`]. A failed fence is a lost
/// device, as for a blocking wait.
async fn await_fence(fence: Option<AccelFence>) {
    if let Some(f) = fence
        && let Err(e) = f.await
    {
        panic!("accelerator sync failed: {e}");
    }
}

/// Handle for an allocation made inside a `BatchScope`. Copy; can ONLY be
/// passed back to the scope's `dispatch_*` methods — there is no exposed
/// way to extract a naked `BufRef` from it, which is what prevents the
/// pool-reuse-into-pending-dispatch bug class from being reconstructible
/// in scope-managed code. Carries a `scope_id` so dispatching a handle
/// into the wrong scope is a debug_assert (cross-scope confusion mitigation
/// for the residual case where two scopes share a `'wsp` lifetime).
///
/// The `'s` lifetime is **invariant** (via `PhantomData<*mut &'s ()>`) so the
/// borrow checker can't silently shrink it — that would let a `BatchBuf` outlive
/// the scope that minted it (covariant would re-enable the leak).
/// Compile-fail test in `tests/batchbuf_invariance.rs` proves this.
#[derive(Clone, Copy, Debug)]
pub struct BatchBuf<'s> {
    buf: BufRef,
    scope_id: u64,
    _phantom: PhantomData<*mut &'s ()>,
}

/// The optional parts of [`BatchScope::try_gemm_fused`]'s epilogue
/// (`out = residual + gate * (acc + bias)`), as scope buffers.
#[derive(Clone, Copy, Debug, Default)]
pub struct GemmEpi<'s> {
    pub bias: Option<BatchBuf<'s>>,
    pub residual: Option<BatchBuf<'s>>,
    pub gate: Option<BatchBuf<'s>>,
}

impl<'s> BatchBuf<'s> {
    pub fn len(&self) -> u64 {
        self.buf.len
    }

    pub fn is_empty(&self) -> bool {
        self.buf.len == 0
    }

    /// A BYTE sub-range of this buffer as a raw [`BufRef`], to be re-imported
    /// into the same scope.
    ///
    /// For kernels that address a slice of an activation rather than the whole
    /// thing: MiniMax-H3 modulates each contiguous run of packed rows against a
    /// different row of its AdaLN table, which is a per-segment binding rather
    /// than a gather. `offset` must satisfy the backend's storage-binding
    /// alignment (256 bytes on WebGPU); callers pick row-aligned offsets.
    pub fn sub(&self, offset: u64, len: u64) -> BufRef {
        debug_assert!(
            offset + len <= self.buf.len,
            "sub-range {offset}+{len} exceeds buffer length {}",
            self.buf.len
        );
        BufRef::view(self.buf.id, self.buf.offset + offset, len)
    }
}

impl<'wsp, B: Backend> BatchScope<'wsp, B> {
    /// Allocate a scratch buffer of `bytes` from the pool. The `WsBuf` is
    /// retained in `guards` for the life of the scope; the returned handle
    /// is the safe way to bind it to dispatches.
    pub fn alloc(&self, bytes: u64) -> Result<BatchBuf<'wsp>, B::Error> {
        if self.recycles() {
            let class = Workspace::<B>::size_class(bytes);
            let mut spare = self.spare.borrow_mut();
            if let Some(i) = spare.iter().position(|&(c, _)| c == class) {
                let (_, id) = spare.swap_remove(i);
                return Ok(BatchBuf {
                    buf: BufRef::view(id, 0, bytes),
                    scope_id: self.scope_id,
                    _phantom: PhantomData,
                });
            }
        }
        let ws = self.workspace.alloc(bytes)?;
        let buf = ws.as_buf_ref();
        self.guards.borrow_mut().push(ws);
        Ok(BatchBuf {
            buf,
            scope_id: self.scope_id,
            _phantom: PhantomData,
        })
    }

    /// Declare `b`'s last use: a later [`Self::alloc`] of its size class in
    /// this scope may hand the same buffer out again. Only in a pure
    /// accelerator stretch ([`Self::accel_begin`], no backend work since):
    /// those ops run in enqueue order on one stream, so the new writer runs
    /// after every earlier reader. Anywhere else (and for imports) a no-op,
    /// the buffer staying live until submit as usual.
    pub fn recycle(&self, b: BatchBuf<'wsp>) {
        if !self.recycles() || b.buf.offset != 0 {
            return;
        }
        let guards = self.guards.borrow();
        let Some(g) = guards.iter().find(|g| g.id() == b.buf.id) else {
            return;
        };
        let mut spare = self.spare.borrow_mut();
        if !spare.iter().any(|&(_, id)| id == b.buf.id) {
            spare.push((Workspace::<B>::size_class(g.len()), b.buf.id));
        }
    }

    fn recycles(&self) -> bool {
        self.deferred.on.get() && !self.deferred.mixed.get() && !self.deferred.backend_work.get()
    }

    /// Allocate one scratch buffer of `a_bytes + b_bytes` and return three
    /// views over it: the full fused span, the first `a_bytes` (offset 0),
    /// and the trailing `b_bytes` (offset `a_bytes`). The fused span is
    /// what a kernel binds as one `var<storage>` reading both halves; the
    /// `a` and `b` views are what producers bind when they write each half
    /// independently. All three share one `WsBuf` retained in guards.
    pub fn alloc_pair(
        &self,
        a_bytes: u64,
        b_bytes: u64,
    ) -> Result<(BatchBuf<'wsp>, BatchBuf<'wsp>, BatchBuf<'wsp>), B::Error> {
        let ws = self.workspace.alloc(a_bytes + b_bytes)?;
        let id = ws.id();
        self.guards.borrow_mut().push(ws);
        let fused = BatchBuf {
            buf: BufRef::view(id, 0, a_bytes + b_bytes),
            scope_id: self.scope_id,
            _phantom: PhantomData,
        };
        let a = BatchBuf {
            buf: BufRef::view(id, 0, a_bytes),
            scope_id: self.scope_id,
            _phantom: PhantomData,
        };
        let b = BatchBuf {
            buf: BufRef::view(id, a_bytes, b_bytes),
            scope_id: self.scope_id,
            _phantom: PhantomData,
        };
        Ok((fused, a, b))
    }

    /// A sub-view of an existing scope buffer at `byte_offset` for `byte_len`
    /// bytes (same backing allocation, no new alloc). Used to slice a
    /// query-row range out of an sdpa Q/Out buffer for watchdog-safe chunked
    /// dispatch. `byte_offset` must satisfy the backend's storage-binding
    /// alignment (256B on the wgpu path); callers chunk on 64-row boundaries,
    /// which is aligned for every act dtype in use. Borrows `src` (BatchBuf is
    /// not Copy) so the caller can re-slice the same buffer across chunks.
    pub fn subview(&self, src: &BatchBuf<'wsp>, byte_offset: u64, byte_len: u64) -> BatchBuf<'wsp> {
        debug_assert!(
            byte_offset + byte_len <= src.buf.len,
            "subview out of range: {byte_offset}+{byte_len} > {}",
            src.buf.len
        );
        BatchBuf {
            buf: BufRef::view(src.buf.id, src.buf.offset + byte_offset, byte_len),
            scope_id: self.scope_id,
            _phantom: PhantomData,
        }
    }

    /// Recompose a fused storage view from two BatchBufs that were minted as
    /// adjacent halves of one `alloc_pair` allocation. Asserts shared id and
    /// adjacency. Used to rebuild an `ActBuf::fused` after pack/unpack across
    /// a phase boundary (carry only preserves the data + scale views).
    pub fn fuse_pair(&self, a: BatchBuf<'wsp>, b: BatchBuf<'wsp>) -> BatchBuf<'wsp> {
        debug_assert_eq!(
            a.buf.id, b.buf.id,
            "fuse_pair: views must share a GpuBufferId"
        );
        debug_assert_eq!(
            a.buf.offset + a.buf.len,
            b.buf.offset,
            "fuse_pair: views must be adjacent (a end == b start)"
        );
        BatchBuf {
            buf: BufRef::view(a.buf.id, a.buf.offset, a.buf.len + b.buf.len),
            scope_id: self.scope_id,
            _phantom: PhantomData,
        }
    }

    /// Allocate a uniform-sized scratch buffer and upload `bytes` to it via
    /// `backend.write_buffer`. Common case for kernel uniform parameters.
    pub fn write_uniform(&self, bytes: &[u8]) -> Result<BatchBuf<'wsp>, B::Error> {
        let h = self.alloc(bytes.len() as u64)?;
        self.note_backend_work();
        self.backend.write_buffer(h.buf.id, 0, bytes)?;
        Ok(h)
    }

    /// Convenience: `[u32; N]` uniform.
    pub fn u32x4_uniform(
        &self,
        a: u32,
        b: u32,
        c: u32,
        d: u32,
    ) -> Result<BatchBuf<'wsp>, B::Error> {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&a.to_le_bytes());
        bytes[4..8].copy_from_slice(&b.to_le_bytes());
        bytes[8..12].copy_from_slice(&c.to_le_bytes());
        bytes[12..16].copy_from_slice(&d.to_le_bytes());
        self.write_uniform(&bytes)
    }

    /// Bring a caller-owned `BufRef` into the scope without taking ownership.
    /// The borrow must outlive the scope's `'wsp` lifetime — a weak hint
    /// (caller could still drop the source `WsBuf` mid-submit; that's a
    /// runtime invariant we cannot encode today). TODO: redesign `BufRef`
    /// itself to carry a borrow on its `OwnedBuffer` so this constraint is
    /// real, not just a marker.
    pub fn import(&self, buf: &'wsp BufRef) -> BatchBuf<'wsp> {
        BatchBuf {
            buf: *buf,
            scope_id: self.scope_id,
            _phantom: PhantomData,
        }
    }

    /// Like [`Self::import`] but takes a Copy `BufRef` directly — no
    /// `&'wsp` tether. The caller must keep the backing `WsBuf` alive until
    /// the scope's submit completes; the lifetime can't express that
    /// statically. Used by [`ScopePacker`], which owns carry `WsBuf`s in its
    /// own hold-bag across scope boundaries so no `&'wsp BufRef` is in scope.
    pub fn import_copy(&self, buf: BufRef) -> BatchBuf<'wsp> {
        BatchBuf {
            buf,
            scope_id: self.scope_id,
            _phantom: PhantomData,
        }
    }

    /// Internal: resolve a handle back to `BufRef`. Crate-private to keep
    /// naked `BufRef` (Copy) from escaping scope-managed code paths. Asserts
    /// the handle was minted from this scope (cross-scope confusion guard).
    pub(crate) fn resolve(&self, h: BatchBuf<'_>) -> BufRef {
        debug_assert_eq!(
            h.scope_id, self.scope_id,
            "BatchBuf came from a different scope (scope_id mismatch)"
        );
        h.buf
    }

    pub(crate) fn encoder_mut(&self) -> RefMut<'_, B::CommandEncoder> {
        self.note_backend_work();
        RefMut::map(self.encoder.borrow_mut(), |o| {
            o.as_mut().expect("BatchScope encoder already taken")
        })
    }

    /// Submit the commands encoded so far as a standalone command buffer and
    /// keep encoding into a fresh one, WITHOUT consuming the scope or awaiting
    /// GPU completion (see [`Backend::flush_encoder`]). Scratch guards are
    /// retained, so the flushed work reads valid buffers. Used to bound a single
    /// submit's GPU time under the OS GPU watchdog when one scope would otherwise
    /// encode a multi-second run of heavy dispatches (the video DiT
    /// self-attention). A no-op-shaped flush is cheap but not free (a real
    /// submit), so callers flush only when they have actually split heavy work.
    pub fn flush(&self) -> Result<(), B::Error> {
        let mut slot = self.encoder.borrow_mut();
        let enc = slot.take().expect("BatchScope encoder already taken");
        self.backend.flush_encoder(enc)?;
        *slot = Some(self.backend.create_command_encoder());
        Ok(())
    }

    /// Consume the scope: submit the encoder, await GPU completion, then
    /// release scratch guards back to the pool. The `out` handle's backing
    /// `WsBuf` is moved out and returned to the caller — it survives the
    /// scope. (Imported buffers are unaffected; they're caller-owned.)
    ///
    /// Async-cancellation hazard: if this future is
    /// dropped between `backend.submit(enc)` queuing and the `await`
    /// resolving, guards drop while GPU work is still pending → next batch
    /// reuses those buffer ids → write_buffer overwrites them before the GPU
    /// reads them. Mitigation requires `submit_with_guards`: wgpu
    /// `Queue::on_submitted_work_done` callback owns the `Vec<WsBuf>` so
    /// guards live until GPU completion regardless of future state. v1
    /// callers don't cancel submit futures; tracked as a follow-up.
    pub async fn submit(self, out: BatchBuf<'wsp>) -> Result<WsBuf<B>, B::Error> {
        let fence = self.accel_end_fence();
        debug_assert_eq!(
            out.scope_id, self.scope_id,
            "submit output BatchBuf came from a different scope"
        );
        let enc = self
            .encoder
            .into_inner()
            .expect("BatchScope encoder already taken (double submit?)");
        let mut guards = self.guards.into_inner();
        // `out` must be one of our owned allocations, not an import. Find it
        // by id (id is unique within a scope — pool reuse is suppressed by
        // the guards vec itself).
        let idx = guards
            .iter()
            .position(|g| g.id() == out.buf.id)
            .expect("submit output BatchBuf was not allocated by this scope");
        let out_ws = guards.swap_remove(idx);
        self.backend.submit(enc).await?;
        await_fence(fence).await;
        Ok(out_ws)
    }

    /// Like `submit` but moves out N owned outputs in one go. Order of the
    /// returned vec matches `outs`. Imports are not allowed (caller already
    /// owns them).
    pub async fn submit_many(self, outs: &[BatchBuf<'wsp>]) -> Result<Vec<WsBuf<B>>, B::Error> {
        for h in outs {
            debug_assert_eq!(h.scope_id, self.scope_id);
        }
        let fence = self.accel_end_fence();
        let enc = self
            .encoder
            .into_inner()
            .expect("BatchScope encoder already taken");
        let mut guards = self.guards.into_inner();
        let mut result = Vec::with_capacity(outs.len());
        for h in outs {
            let idx = guards
                .iter()
                .position(|g| g.id() == h.buf.id)
                .expect("submit_many output BatchBuf was not allocated by this scope");
            result.push(guards.swap_remove(idx));
        }
        self.backend.submit(enc).await?;
        await_fence(fence).await;
        Ok(result)
    }

    /// Deferred variant of [`Self::submit_many`]: queue the encoder, hand the
    /// requested `outs` back as owned `WsBuf`s, and return a completion future
    /// that holds the remaining guards alive until GPU completion. Lets a
    /// caller chain multiple scopes within one logical batch while carrying
    /// specific outputs across the cut — the carry `WsBuf`s outlive the scope
    /// they were allocated in and can be `import`ed into a follow-on scope.
    ///
    /// Same hazard as `submit_deferred`: imported (caller-owned) buffers that
    /// dispatches in this scope reference must outlive the returned future.
    pub fn submit_many_deferred(
        self,
        outs: &[BatchBuf<'wsp>],
    ) -> (
        Vec<WsBuf<B>>,
        impl core::future::Future<Output = Result<(), B::Error>> + use<'wsp, B>,
    ) {
        for h in outs {
            debug_assert_eq!(h.scope_id, self.scope_id);
        }
        let fence = self.accel_end_fence();
        let enc = self
            .encoder
            .into_inner()
            .expect("BatchScope encoder already taken");
        let mut guards = self.guards.into_inner();
        let mut result = Vec::with_capacity(outs.len());
        for h in outs {
            let idx = guards
                .iter()
                .position(|g| g.id() == h.buf.id)
                .expect("submit_many_deferred output BatchBuf was not allocated by this scope");
            result.push(guards.swap_remove(idx));
        }
        let fut = self.backend.submit(enc);
        let completion = async move {
            let _g = guards;
            let r = fut.await;
            await_fence(fence).await;
            r
        };
        (result, completion)
    }

    /// Submit without preserving any output. All guards drop after GPU
    /// completion. Use when the scope's effect is a side-effect on an
    /// imported (caller-owned) destination buffer.
    pub async fn submit_void(self) -> Result<(), B::Error> {
        let fence = self.accel_end_fence();
        let enc = self
            .encoder
            .into_inner()
            .expect("BatchScope encoder already taken");
        self.backend.submit(enc).await?;
        await_fence(fence).await;
        Ok(())
    }

    /// Like `submit_void`, but returns the completion future synchronously
    /// without awaiting it. The caller drives the await on its own schedule
    /// (typically: keep a depth-K ring of in-flight submits to overlap CPU
    /// encoding of block N+1 with GPU execution of block N).
    ///
    /// Critical contract: `backend.submit` already calls `queue.submit`
    /// eagerly in its synchronous prelude, so the GPU work is in-flight as
    /// soon as this function returns. The returned future awaits the
    /// completion fence + error-scope drain. The scope's guards are moved
    /// into the future's frame so pool reuse is suppressed until completion.
    ///
    /// Hazard the caller must respect: any caller-owned `WsBuf` that the
    /// dispatches in this scope still reference (i.e. imported via
    /// `scope.import`) must also be held alive until the returned future
    /// resolves. The scope only tracks buffers it allocated itself.
    pub fn submit_deferred(self) -> impl core::future::Future<Output = Result<(), B::Error>> {
        let fence = self.accel_end_fence();
        let enc = self
            .encoder
            .into_inner()
            .expect("BatchScope encoder already taken");
        let guards = self.guards.into_inner();
        // backend.submit's synchronous prelude calls queue.submit; the
        // returned future just awaits completion + error scopes.
        let fut = self.backend.submit(enc);
        async move {
            let _g = guards;
            let r = fut.await;
            await_fence(fence).await;
            r
        }
    }
}

// Per-op dispatch methods on BatchScope. Thin forwarders to the free
// `dispatch_*` functions in `crate::ops`. The scope methods are the only
// way for model code to drive a dispatch — they assert scope_id match on
// every BatchBuf, build the `Bufs` struct from resolved BufRefs, and
// borrow the encoder for the call. No naked BufRef ever escapes scope-
// managed code; the dispatch helpers retain their original signature for
// raw-buffer use (unit tests).
//
// Convention: arg order on each scope method mirrors the matching `Bufs`
// struct field order, with workgroup-shape u32s trailing.
impl<'wsp, B: Backend> BatchScope<'wsp, B> {
    #[allow(clippy::too_many_arguments)]
    pub fn matmul<O: crate::ops::MatmulOp>(
        &self,
        pipeline: &B::Pipeline,
        op: &O,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        let dims = self.resolve(dims);
        let out = self.resolve(out);
        if let Some(desc) = self.backend.pipeline_gemm(pipeline)
            && self.try_accel_gemm(
                &desc,
                &a,
                &b,
                Some(&dims),
                &out,
                m,
                n,
                0,
                Default::default(),
            )?
        {
            return Ok(());
        }
        let bufs = crate::ops::MatmulBufs {
            a: &a,
            b: &b,
            dims: &dims,
            out: &out,
        };
        crate::ops::dispatch_matmul::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            op,
            &bufs,
            m,
            n,
        )
    }

    /// Dispatch the cooperative-matrix (tensor-core) matmul: `out[M,N] =
    /// a[M,K] @ b`, with `a` f16 row-major, `b` f16 (layout per `cfg.b_col_major`),
    /// `dims` the `(m,n,k,_)` uniform. See `ops::matmul_coopmat`.
    pub fn coopmat(
        &self,
        pipeline: &B::Pipeline,
        cfg: &crate::ops::matmul_coopmat::CoopmatMatmulConfig,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        m: u32,
        n: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        let out = self.resolve(out);
        let dims = self.resolve(dims);
        if self.try_accel_gemm(
            &cfg.gemm_desc(),
            &a,
            &b,
            Some(&dims),
            &out,
            m,
            n,
            0,
            Default::default(),
        )? {
            return Ok(());
        }
        let bufs = crate::ops::matmul_coopmat::CoopmatBufs {
            a: &a,
            b: &b,
            out: &out,
            dims: &dims,
        };
        crate::ops::matmul_coopmat::dispatch_coopmat(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            cfg,
            &bufs,
            m,
            n,
        )
    }

    /// Dispatch a quant-weight dequant pass: read Q4_K/Q5_K/Q6_K/Q8_0/Q4_0
    /// blocks from `b_quant` and write a dense bf16-packed `[N, K]` tensor
    /// into `b_dense`. Caller-provided `dims` uniform is `(n, k, _, _)`.
    /// Used by the DiT layer forward to materialize weights once per matmul
    /// site, eliminating the 4x in-matmul re-dequant of the same B columns.
    pub fn dequant(
        &self,
        pipeline: &B::Pipeline,
        scheme: crate::ops::DequantScheme,
        b_quant: BatchBuf<'wsp>,
        b_dense: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        n: u32,
        k: u32,
    ) -> Result<(), B::Error> {
        let b_quant = self.resolve(b_quant);
        let b_dense = self.resolve(b_dense);
        let dims = self.resolve(dims);
        let bufs = crate::ops::DequantBufs {
            b_quant: &b_quant,
            b_dense: &b_dense,
            dims: &dims,
        };
        crate::ops::dispatch_dequant(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            scheme,
            &bufs,
            n,
            k,
        )
    }

    /// Dispatch the activation int8 quantizer: read `[M, K]` f16 acts and
    /// write `[M, K]` packed int8 + `[M, K/32]` f32 scales. Caller-provided
    /// `dims` uniform is `(m, k, _, _)`. Pairs with [`Self::matmul_i8`].
    pub fn act_quant(
        &self,
        pipeline: &B::Pipeline,
        a: BatchBuf<'wsp>,
        out_i8: BatchBuf<'wsp>,
        out_params: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        m: u32,
        k: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let out_i8 = self.resolve(out_i8);
        let out_params = self.resolve(out_params);
        let dims = self.resolve(dims);
        let bufs = crate::ops::act_quant::ActQuantBufs {
            a: &a,
            out_i8: &out_i8,
            out_params: &out_params,
            dims: &dims,
        };
        crate::ops::act_quant::dispatch_act_quant(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            m,
            k,
        )
    }

    /// Dispatch the I8 dequant pass: read Q-block weights and write
    /// `[N, K]` packed int8 + `[N, K/32]` f32 scales + `[N, K/32]` f32 qsums.
    /// Pairs with [`Self::matmul_i8`].
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_i8(
        &self,
        pipeline: &B::Pipeline,
        scheme: crate::quant::QuantKind,
        b_quant: BatchBuf<'wsp>,
        b_i8: BatchBuf<'wsp>,
        b_scale: BatchBuf<'wsp>,
        b_qsum: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        n: u32,
        k: u32,
    ) -> Result<(), B::Error> {
        let b_quant = self.resolve(b_quant);
        let b_i8 = self.resolve(b_i8);
        let b_scale = self.resolve(b_scale);
        let b_qsum = self.resolve(b_qsum);
        let dims = self.resolve(dims);
        let bufs = crate::ops::dequant_i8::DequantI8Bufs {
            b_quant: &b_quant,
            b_i8: &b_i8,
            b_scale: &b_scale,
            b_qsum: &b_qsum,
            dims: &dims,
        };
        crate::ops::dequant_i8::dispatch_dequant_i8(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            scheme,
            &bufs,
            n,
            k,
        )
    }

    /// DP4A matmul. A and B are `[M, K]` / `[N, K]` packed int8 (4 per u32)
    /// with per-(row, K/32) f32 scale buffers; output is `[M, N]` paired
    /// `vec2<f16>`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_i8(
        &self,
        pipeline: &B::Pipeline,
        cfg: &crate::ops::matmul_i8::MatMulI8Config,
        a: BatchBuf<'wsp>,
        a_params: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        b_scale: BatchBuf<'wsp>,
        b_qsum: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        dbg_out: BatchBuf<'wsp>,
        dbg: BatchBuf<'wsp>,
        m: u32,
        n: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let a_params = self.resolve(a_params);
        let b = self.resolve(b);
        let b_scale = self.resolve(b_scale);
        let b_qsum = self.resolve(b_qsum);
        let out = self.resolve(out);
        let dims = self.resolve(dims);
        let dbg_out = self.resolve(dbg_out);
        let dbg = self.resolve(dbg);
        let bufs = crate::ops::matmul_i8::MatMulI8Bufs {
            a: &a,
            a_params: &a_params,
            b: &b,
            b_scale: &b_scale,
            b_qsum: &b_qsum,
            out: &out,
            dims: &dims,
            dbg_out: &dbg_out,
            dbg: &dbg,
        };
        crate::ops::matmul_i8::dispatch_matmul_i8(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            cfg,
            &bufs,
            m,
            n,
        )
    }

    /// Dispatch the bf16-block-sum pass: `b_sum[n, t] = Σ_{k in block t}
    /// b[n, k]`. Output is f32 `[N, K/32]`. Pairs with [`Self::matmul_i8_bf16`]
    /// as the asymmetric correction-term factor.
    pub fn bf16_block_sum(
        &self,
        pipeline: &B::Pipeline,
        b: BatchBuf<'wsp>,
        b_sum: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        n: u32,
        k: u32,
    ) -> Result<(), B::Error> {
        let b = self.resolve(b);
        let b_sum = self.resolve(b_sum);
        let dims = self.resolve(dims);
        let bufs = crate::ops::bf16_block_sum::Bf16BlockSumBufs {
            b: &b,
            b_sum: &b_sum,
            dims: &dims,
        };
        crate::ops::bf16_block_sum::dispatch_bf16_block_sum(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n,
            k,
        )
    }

    /// Mixed-precision matmul: A is paired packed-i8 (data, per-K=32 f32
    /// scale); B is dense bf16 weights stored K-major as `array<u32>` (2
    /// bf16 elements per word). Output is `[M, N]` paired `vec2<f16>`.
    /// Used by I8-acts × bf16-weight sites (DiT refiners).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_i8_bf16(
        &self,
        pipeline: &B::Pipeline,
        cfg: &crate::ops::matmul_i8_bf16::MatMulI8Bf16Config,
        a: BatchBuf<'wsp>,
        a_params: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        b_sum: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        dims: BatchBuf<'wsp>,
        m: u32,
        n: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let a_params = self.resolve(a_params);
        let b = self.resolve(b);
        let b_sum = self.resolve(b_sum);
        let out = self.resolve(out);
        let dims = self.resolve(dims);
        let bufs = crate::ops::matmul_i8_bf16::MatMulI8Bf16Bufs {
            a: &a,
            a_params: &a_params,
            b: &b,
            b_sum: &b_sum,
            out: &out,
            dims: &dims,
        };
        crate::ops::matmul_i8_bf16::dispatch_matmul_i8_bf16(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            cfg,
            &bufs,
            m,
            n,
        )
    }

    /// `rows` is the dispatch's Q-row count (chunk size); the uniform carries
    /// the chunk's global `row0`. Buffers are bound whole.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_i8(
        &self,
        pipeline: &B::Pipeline,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        mask: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        b: u32,
        rows: u32,
        h_q: u32,
        d: u32,
    ) -> Result<(), B::Error> {
        let q = self.resolve(q);
        let k = self.resolve(k);
        let v = self.resolve(v);
        let mask = self.resolve(mask);
        let out = self.resolve(out);
        let uniform = self.resolve(uniform);
        let bufs = crate::ops::sdpa_i8::SdpaI8Bufs {
            q: &q,
            k: &k,
            v: &v,
            mask: &mask,
            out: &out,
            uniform: &uniform,
        };
        crate::ops::sdpa_i8::dispatch_sdpa_i8(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            b,
            rows,
            h_q,
            d,
        )
    }

    /// CL/R-parameterized subgroup sdpa. `cl` and `r` must match the values
    /// the bound `pipeline` was built with (they set BR = WG/CL*R for the
    /// workgroup grid).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_sg(
        &self,
        pipeline: &B::Pipeline,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        mask: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        cl: u32,
        r: u32,
        b: u32,
        s_q: u32,
        h_q: u32,
        head_dim: u32,
    ) -> Result<(), B::Error> {
        let q = self.resolve(q);
        let k = self.resolve(k);
        let v = self.resolve(v);
        let mask = self.resolve(mask);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        if self.try_accel_sdpa(&q, &k, &v, &mask, &uniform, &out, head_dim)? {
            return Ok(());
        }
        let bufs = crate::ops::SdpaBufs {
            q: &q,
            k: &k,
            v: &v,
            mask: &mask,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_sdpa_f16_sg(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            cl,
            r,
            b,
            s_q,
            h_q,
        )
    }

    /// Run an `sdpa_sg` call on the backend's [`crate::backend::Accelerator`]
    /// when one is installed, every buffer is accelerator-addressable, and it
    /// accepts the call. The work encoded so far is flushed and drained first
    /// (the accelerator reads its results from VRAM); on return the output is
    /// complete, so later encoded work sees it. `false` = run the wgpu op.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_sdpa(
        &self,
        q: &crate::backend::BufRef,
        k: &crate::backend::BufRef,
        v: &crate::backend::BufRef,
        mask: &crate::backend::BufRef,
        uniform: &crate::backend::BufRef,
        out: &crate::backend::BufRef,
        head_dim: u32,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        if !acc.accepts_sdpa_f16(uniform.len, head_dim) {
            return Ok(false);
        }
        let addr = |b: &crate::backend::BufRef| self.backend.device_address(b);
        let (Some(q), Some(k), Some(v), Some(mask), Some(out), Some(uniform)) = (
            addr(q),
            addr(k),
            addr(v),
            addr(mask),
            addr(out),
            addr(uniform),
        ) else {
            return Ok(false);
        };
        let t0 = crate::trace::Instant::now();
        // Always drained: its uniform is a queue write, even when deferred.
        self.flush()?;
        self.backend.wait_idle();
        self.deferred.wgpu_dirty.set(false);
        self.deferred.backend_work.set(false);
        if self.deferred.mixed.get() {
            self.deferred.accel_pending.set(true);
        }
        let addrs = crate::backend::SdpaAddrs {
            q,
            k,
            v,
            mask,
            out,
            uniform,
        };
        let t1 = crate::trace::Instant::now();
        let res = acc.sdpa_f16(&addrs);
        tracing::debug!(
            target: crate::trace::DIAG,
            op = "sdpa",
            drain_us = (t1 - t0).as_micros() as u64,
            run_us = t1.elapsed().as_micros() as u64,
            "accel call",
        );
        match res {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator sdpa failed; wgpu op");
                Ok(false)
            }
        }
    }

    /// [`crate::ops::window_attn`] on the accelerator (f16 acts). In a
    /// deferred scope it is enqueued in stream order like the other deferred
    /// ops; otherwise drained first and waited for. `false` = run the wgpu
    /// kernel.
    pub fn try_window_attn(
        &self,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        u: &crate::ops::window_attn::WindowAttnUniform,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(q), Some(k), Some(v), Some(out)) = (addr(q), addr(k), addr(v), addr(out)) else {
            return Ok(false);
        };
        let t0 = crate::trace::Instant::now();
        self.accel_drain()?;
        let t1 = crate::trace::Instant::now();
        let res = acc
            .window_attn_f16(u, &crate::backend::WindowAttnAddrs { q, k, v, out })
            .and_then(|done| {
                if done {
                    self.accel_settle(acc)?;
                }
                Ok(done)
            });
        tracing::debug!(
            target: crate::trace::DIAG,
            op = "window_attn",
            drain_us = (t1 - t0).as_micros() as u64,
            run_us = t1.elapsed().as_micros() as u64,
            "accel call",
        );
        match res {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator window attention failed; wgpu op");
                Ok(false)
            }
        }
    }

    /// `out[M,N] = a[M,K] @ b` with `pipeline`'s dense-matmul contract on the
    /// accelerator, `k` from the host (no uniform). Deferred-aware like
    /// [`Self::try_gemm_nvfp4`]. `false` = not covered: run the backend op.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm(
        &self,
        pipeline: &B::Pipeline,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<bool, B::Error> {
        let Some(desc) = self.backend.pipeline_gemm(pipeline) else {
            return Ok(false);
        };
        self.try_gemm_desc(&desc, a, b, out, m, n, k)
    }

    /// [`Self::try_gemm`] under an explicit contract, for a site whose wgpu
    /// pipeline carries none (a quant site that dequantizes into its own dense
    /// workspace first).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_desc(
        &self,
        desc: &crate::ops::GemmDesc,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<bool, B::Error> {
        let (a, b, out) = (self.resolve(a), self.resolve(b), self.resolve(out));
        self.try_accel_gemm(desc, &a, &b, None, &out, m, n, k, Default::default())
    }

    /// [`Self::try_gemm`] with a fused epilogue (see
    /// [`crate::backend::GemmEpilogue`]): `out = residual + gate * (acc +
    /// bias)`, each part optional, saving the separate elementwise passes.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_fused(
        &self,
        pipeline: &B::Pipeline,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        epi: GemmEpi<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(desc) = self.backend.pipeline_gemm(pipeline) else {
            return Ok(false);
        };
        self.try_gemm_desc_fused(&desc, a, b, out, m, n, k, epi)
    }

    /// [`Self::try_gemm_fused`] under an explicit accelerator contract (a
    /// quant site's dequantized image, which no compiled pipeline describes).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_desc_fused(
        &self,
        desc: &crate::ops::GemmDesc,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        epi: GemmEpi<'wsp>,
    ) -> Result<bool, B::Error> {
        let addr = |b: Option<BatchBuf<'wsp>>| match b {
            Some(b) => self.backend.device_address(&self.resolve(b)),
            None => Some(0),
        };
        let (Some(bias), Some(residual), Some(gate)) =
            (addr(epi.bias), addr(epi.residual), addr(epi.gate))
        else {
            return Ok(false);
        };
        let (a, b, out) = (self.resolve(a), self.resolve(b), self.resolve(out));
        let epilogue = crate::backend::GemmEpilogue {
            bias,
            residual,
            gate,
        };
        self.try_accel_gemm(desc, &a, &b, None, &out, m, n, k, epilogue)
    }

    /// Whether [`Self::try_gemm`] would take this shape (cheap, host-side).
    /// `pipeline`'s accelerator GEMM contract, for up-front shape checks.
    pub fn pipeline_gemm(&self, pipeline: &B::Pipeline) -> Option<crate::ops::GemmDesc> {
        self.backend.pipeline_gemm(pipeline)
    }

    pub fn accepts_gemm(&self, pipeline: &B::Pipeline, m: u32, n: u32) -> bool {
        match (
            self.backend.accelerator(),
            self.backend.pipeline_gemm(pipeline),
        ) {
            (Some(acc), Some(desc)) => acc.accepts_gemm(&desc, m, n),
            _ => false,
        }
    }

    /// One-image 2D convolution on the accelerator (see
    /// [`crate::backend::Conv2dAddrs`]). `false` = not covered: run the
    /// backend op. Deferred-aware.
    pub fn try_conv2d(
        &self,
        shape: &crate::backend::Conv2dShape,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(x), Some(w), Some(bias), Some(out)) = (addr(x), addr(w), addr(bias), addr(out))
        else {
            return Ok(false);
        };
        self.accel_drain()?;
        let addrs = crate::backend::Conv2dAddrs {
            x,
            w,
            bias,
            out,
            shape: *shape,
        };
        match acc
            .conv2d(&addrs)
            .and_then(|ran| self.accel_settle(acc).map(|()| ran))
        {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator conv2d failed; wgpu op");
                Ok(false)
            }
        }
    }

    /// f32-act 1D (transposed) convolution on the accelerator (see
    /// [`crate::backend::Conv1dAddrs`]). `false` = not covered: run the
    /// backend op. Deferred-aware.
    pub fn try_conv1d(
        &self,
        shape: &crate::backend::Conv1dShape,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(x), Some(w), Some(bias), Some(out)) = (addr(x), addr(w), addr(bias), addr(out))
        else {
            return Ok(false);
        };
        self.accel_drain()?;
        let addrs = crate::backend::Conv1dAddrs {
            x,
            w,
            bias,
            out,
            shape: *shape,
        };
        match acc
            .conv1d(&addrs)
            .and_then(|ran| self.accel_settle(acc).map(|()| ran))
        {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator conv1d failed; wgpu op");
                Ok(false)
            }
        }
    }

    /// f16-act 3D convolution on the accelerator (see
    /// [`crate::backend::Conv3dAddrs`]). `false` = not covered: run the
    /// backend op. Deferred-aware.
    pub fn try_conv3d_f16(
        &self,
        shape: &crate::backend::Conv3dShape,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(x), Some(w), Some(bias), Some(out)) = (addr(x), addr(w), addr(bias), addr(out))
        else {
            return Ok(false);
        };
        self.accel_drain()?;
        let addrs = crate::backend::Conv3dAddrs {
            x,
            w,
            bias,
            out,
            shape: *shape,
        };
        match acc
            .conv3d_f16(&addrs)
            .and_then(|ran| self.accel_settle(acc).map(|()| ran))
        {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator conv3d failed; wgpu op");
                Ok(false)
            }
        }
    }

    /// Block-sparse tile attention with caller-built key lists on the
    /// accelerator (see [`crate::backend::TileAttnShape`]). Deferred-aware.
    #[allow(clippy::too_many_arguments)]
    pub fn try_tile_attention(
        &self,
        shape: &crate::backend::TileAttnShape,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        geometry: BatchBuf<'wsp>,
        lists: BatchBuf<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        if !acc.accepts_tile_attention(shape.head_dim) {
            return Ok(false);
        }
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(q), Some(k), Some(v), Some(out), Some(geometry), Some(lists)) = (
            addr(q),
            addr(k),
            addr(v),
            addr(out),
            addr(geometry),
            addr(lists),
        ) else {
            return Ok(false);
        };
        self.accel_drain()?;
        let addrs = crate::backend::TileAttnAddrs {
            q,
            k,
            v,
            out,
            geometry,
            lists,
        };
        match acc
            .tile_attention(shape, &addrs)
            .and_then(|ran| self.accel_settle(acc).map(|()| ran))
        {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator tile attention failed");
                Ok(false)
            }
        }
    }

    /// Enter deferred mode: drain the GPU once (so every input produced or
    /// uploaded through the backend is complete), then let accelerator ops
    /// ([`Self::try_gemm_nvfp4`], [`Self::try_vsa`], [`Self::accel_elementwise`])
    /// enqueue back to back with no per-op drain or sync. The caller must not
    /// encode backend work that reads their outputs before [`Self::accel_end`]
    /// (submit ends deferred mode itself). `false` = no accelerator.
    pub fn accel_begin(&self) -> Result<bool, B::Error> {
        if self.backend.accelerator().is_none() {
            return Ok(false);
        }
        self.flush()?;
        self.backend.wait_idle();
        self.deferred.on.set(true);
        self.deferred.backend_work.set(false);
        Ok(true)
    }

    /// Deferred mode where backend work may interleave with the
    /// accelerator's freely: a backend encode after accelerator work waits
    /// for it, and an accelerator op after backend work (or a queue write)
    /// flushes and drains first, so each engine switch costs one wait and
    /// runs of same-engine ops none. Idempotent. `false` = no accelerator.
    pub fn accel_begin_mixed(&self) -> bool {
        if self.backend.accelerator().is_none() {
            return false;
        }
        if !self.deferred.mixed.replace(true) {
            self.deferred.on.set(true);
            self.deferred.wgpu_dirty.set(true);
        }
        true
    }

    /// Leave deferred mode, waiting for everything the accelerator enqueued.
    /// A failed wait is a lost device: there is no backend path to fall back
    /// to for work already enqueued.
    pub fn accel_end(&self) {
        self.deferred.mixed.set(false);
        self.deferred.accel_pending.set(false);
        if self.deferred.on.replace(false) {
            self.accel_wait();
        }
    }

    /// [`Self::accel_end`] for a submit: when no backend work is left to run
    /// at submit (it could touch what the accelerator still reads), a fence
    /// to await with the backend's completion instead of a blocking wait, so
    /// other futures progress while the accelerator runs. The scope's guards
    /// must outlive it. `None` = nothing pending, or waited here.
    fn accel_end_fence(&self) -> Option<AccelFence> {
        if self.deferred.on.get()
            && !self.deferred.backend_work.get()
            && let Some(acc) = self.backend.accelerator()
        {
            match acc.fence() {
                Ok(Some(f)) => {
                    self.deferred.mixed.set(false);
                    self.deferred.accel_pending.set(false);
                    self.deferred.on.set(false);
                    return Some(f);
                }
                Ok(None) => {}
                Err(e) => panic!("accelerator fence failed: {e}"),
            }
        }
        self.accel_end();
        None
    }

    fn accel_wait(&self) {
        if let Some(acc) = self.backend.accelerator()
            && let Err(e) = acc.sync()
        {
            panic!("accelerator sync failed: {e}");
        }
    }

    /// Before an accelerator op: outside deferred mode (or in mixed mode
    /// after backend work), submit what is encoded and wait for it, so the
    /// accelerator reads complete inputs.
    fn accel_drain(&self) -> Result<(), B::Error> {
        let on = self.deferred.on.get();
        if !on || (self.deferred.mixed.get() && self.deferred.wgpu_dirty.replace(false)) {
            self.flush()?;
            self.backend.wait_idle();
            self.deferred.backend_work.set(false);
        }
        if self.deferred.mixed.get() {
            self.deferred.accel_pending.set(true);
        }
        Ok(())
    }

    /// Mixed mode, before a backend encode or queue write (which lands at
    /// the next submit): wait for enqueued accelerator work, and make the
    /// next accelerator op flush first.
    fn note_backend_work(&self) {
        self.deferred.backend_work.set(true);
        if self.deferred.mixed.get() {
            if self.deferred.accel_pending.replace(false) {
                self.accel_wait();
            }
            self.deferred.wgpu_dirty.set(true);
        }
    }

    /// Outside deferred mode an accelerator op completes before returning.
    fn accel_settle(&self, acc: &dyn crate::backend::Accelerator) -> Result<(), String> {
        if self.deferred.on.get() {
            Ok(())
        } else {
            acc.sync()
        }
    }

    /// The backend's accelerator, for up-front `accepts_*` checks.
    pub fn accelerator(&self) -> Option<&dyn crate::backend::Accelerator> {
        self.backend.accelerator()
    }

    pub fn is_deferred(&self) -> bool {
        self.deferred.on.get()
    }

    /// Device address of `b` for an [`crate::backend::ElementwiseOp`].
    pub fn accel_addr(&self, b: BatchBuf<'wsp>) -> Option<u64> {
        self.backend.device_address(&self.resolve(b))
    }

    /// Enqueue `op` (deferred mode only). `false` = declined; work already
    /// enqueued stays valid.
    pub fn accel_elementwise(&self, op: &crate::backend::ElementwiseOp) -> bool {
        debug_assert!(
            self.deferred.on.get(),
            "accel_elementwise outside deferred mode"
        );
        let Some(acc) = self.backend.accelerator() else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match acc.elementwise(op) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator elementwise failed");
                false
            }
        }
    }

    /// Enqueue a copy of `len` bytes `src -> dst` on the accelerator's stream
    /// (deferred mode only), ordered after earlier backend work in mixed
    /// mode. `false` = declined (not device-addressable, or no accelerator).
    pub fn accel_copy(&self, dst: BatchBuf<'wsp>, src: BatchBuf<'wsp>, len: u64) -> bool {
        debug_assert!(self.deferred.on.get(), "accel_copy outside deferred mode");
        let (Some(acc), Some(d), Some(s)) = (
            self.backend.accelerator(),
            self.accel_addr(dst),
            self.accel_addr(src),
        ) else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match acc.copy(d, s, len) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator copy failed");
                false
            }
        }
    }

    /// Enqueue an LLM kernel (deferred mode only). `false` = declined; work
    /// already enqueued stays valid.
    pub fn accel_llm(&self, op: &crate::ops::llm::LlmOp) -> bool {
        debug_assert!(self.deferred.on.get(), "accel_llm outside deferred mode");
        let Some(acc) = self.backend.accelerator() else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match acc.llm(op) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator llm op failed");
                false
            }
        }
    }

    /// Enqueue [`crate::backend::DenseAttention`] (deferred mode only).
    /// `false` = declined; work already enqueued stays valid.
    pub fn accel_dense_attention(&self, a: &crate::backend::DenseAttention) -> bool {
        debug_assert!(
            self.deferred.on.get(),
            "accel_dense_attention outside deferred mode"
        );
        let Some(acc) = self.backend.accelerator() else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match acc.dense_attention_f16(a) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator dense attention failed");
                false
            }
        }
    }

    /// Enqueue [`crate::backend::Accelerator::gemm_q8`] (deferred mode only).
    /// `false` = declined; work already enqueued stays valid.
    pub fn accel_gemm_q8(&self, a: &crate::backend::GemmQ8Addrs, m: u32, n: u32, k: u32) -> bool {
        self.accel_deferred_call("gemm_q8", |acc| acc.gemm_q8(a, m, n, k))
    }

    /// Enqueue [`crate::backend::Accelerator::quant_rows_q8`] (deferred mode
    /// only). `false` = declined.
    pub fn accel_quant_rows_q8(
        &self,
        format: crate::backend::Q8,
        x: u64,
        q: u64,
        scale: u64,
        rows: u32,
        k: u32,
    ) -> bool {
        self.accel_deferred_call("quant_rows_q8", |acc| {
            acc.quant_rows_q8(format, x, q, scale, rows, k)
        })
    }

    /// Drain dirty backend work, then run `call` on the accelerator (deferred
    /// mode only). A failure logs and declines.
    fn accel_deferred_call(
        &self,
        what: &str,
        call: impl FnOnce(&dyn crate::backend::Accelerator) -> Result<bool, String>,
    ) -> bool {
        debug_assert!(self.deferred.on.get(), "{what} outside deferred mode");
        let Some(acc) = self.backend.accelerator() else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match call(acc) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, op = what, "accelerator op failed");
                false
            }
        }
    }

    /// At least `bytes` of NVFP4 GEMM scratch, the same buffer for every call
    /// in the scope once it is big enough: accelerator work runs in order on
    /// one stream (each GEMM quantizes into it, then reads it, before the
    /// next starts), so a block of many row-chunk GEMMs holds one scratch
    /// instead of one per call until the scope submits.
    fn gemm_scratch(&self, bytes: u64) -> Result<BatchBuf<'wsp>, B::Error> {
        // The scope's guards own the allocation; the slot keeps its view.
        let mut slot = self.gemm_scratch.borrow_mut();
        if let Some(s) = *slot
            && s.len >= bytes
        {
            return Ok(self.import_copy(s));
        }
        let s = self.alloc(bytes)?;
        *slot = Some(self.resolve(s));
        Ok(s)
    }

    /// Enqueue one part of a VSA forward (deferred mode only; the caller
    /// owns the scratch across parts). `false` = declined.
    pub fn accel_vsa_part(
        &self,
        shape: &crate::backend::VsaShape,
        part: crate::backend::VsaPart,
        addrs: &crate::backend::VsaAddrs,
    ) -> bool {
        debug_assert!(
            self.deferred.on.get(),
            "accel_vsa_part outside deferred mode"
        );
        let Some(acc) = self.backend.accelerator() else {
            return false;
        };
        if let Err(e) = self.accel_drain() {
            tracing::warn!(target: crate::trace::ADAPTER, error = ?e, "flush before an accelerator op failed");
            return false;
        }
        match acc.vsa_part(shape, part, addrs) {
            Ok(ran) => ran,
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator vsa part failed");
                false
            }
        }
    }

    /// `out[M,N] = a[M,K] @ W^T` for an NVFP4 composite `w` on the backend's
    /// [`crate::backend::Accelerator`] (native W4A4, no dequant pass), with a
    /// scope-owned scratch for the quantized activations. Same flush/drain
    /// ordering as [`Self::try_accel_sdpa`]. `false` = no accelerator, a
    /// declined shape, or a buffer it cannot address: the caller dequantizes.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        format: crate::backend::Nvfp4Format,
    ) -> Result<bool, B::Error> {
        self.try_gemm_nvfp4_lora(a, w, out, m, n, k, None, format)
    }

    /// [`Self::try_gemm_nvfp4`] plus a low-rank term in the epilogue: `out
    /// += mid @ bt` for `lora = (mid [m, rank], bt [rank, n], rank)` with
    /// [`crate::backend::nvfp4_fuses_lora_rank`] (a runtime adapter's
    /// second GEMM and its add, with no `[m, n]` pass of their own).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4_lora(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
    ) -> Result<bool, B::Error> {
        self.try_gemm_nvfp4_rows(a, w, out, m, n, k, lora, format, None)
    }

    /// [`Self::try_gemm_nvfp4_lora`] over weight rows `rows` of the composite
    /// (see [`crate::backend::GemmNvfp4Addrs::rows`]): `out` is `[m, n]` of
    /// just those output columns.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4_rows(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
        rows: Option<crate::backend::Nvfp4Rows>,
    ) -> Result<bool, B::Error> {
        self.gemm_nvfp4_call(
            a,
            w,
            out,
            m,
            n,
            k,
            lora,
            format,
            rows,
            None,
            Nvfp4Epi::Store,
        )
    }

    /// [`Self::try_gemm_nvfp4_lora`] with the gated residual of
    /// [`crate::backend::Nvfp4GateAdd`] in its epilogue: `out = residual +
    /// a[seg] * product`, bit-identical to the GEMM then
    /// [`crate::backend::ElementwiseOp::GateAdd`]. `residual` must not alias
    /// `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4_gate_add(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
        residual: BatchBuf<'wsp>,
        seg: crate::backend::RowSegments,
    ) -> Result<bool, B::Error> {
        let epi = Nvfp4Epi::GateAdd(residual, seg);
        self.gemm_nvfp4_call(a, w, out, m, n, k, lora, format, None, None, epi)
    }

    /// [`Self::try_gemm_nvfp4_lora`] over a `[gate; value]` composite of `2n`
    /// rows, storing its SwiGLU `out[m, n]` (see
    /// [`crate::backend::Nvfp4Epilogue::SwiGlu`]); `lora`'s `bt` is `[rank,
    /// 2n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4_swiglu(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
    ) -> Result<bool, B::Error> {
        self.gemm_nvfp4_call(
            a,
            w,
            out,
            m,
            n,
            k,
            lora,
            format,
            None,
            None,
            Nvfp4Epi::SwiGlu,
        )
    }

    /// The NVFP4 GEMM of [`Self::try_gemm_nvfp4_rows`] with an optional bf16
    /// `bias` per composite row (see [`crate::backend::GemmNvfp4Addrs::bias`])
    /// and any epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_nvfp4_epi(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
        rows: Option<crate::backend::Nvfp4Rows>,
        bias: Option<BatchBuf<'wsp>>,
        epi: Nvfp4Epi<'wsp>,
    ) -> Result<bool, B::Error> {
        self.gemm_nvfp4_call(a, w, out, m, n, k, lora, format, rows, bias, epi)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_nvfp4_call(
        &self,
        a: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        m: u32,
        n: u32,
        k: u32,
        lora: Option<(BatchBuf<'wsp>, BatchBuf<'wsp>, u32)>,
        format: crate::backend::Nvfp4Format,
        rows: Option<crate::backend::Nvfp4Rows>,
        bias: Option<BatchBuf<'wsp>>,
        epilogue: Nvfp4Epi<'wsp>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let Some(scratch_bytes) = acc.accepts_gemm_nvfp4(m, n, k) else {
            return Ok(false);
        };
        let scratch = self.gemm_scratch(scratch_bytes)?;
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let (Some(a), Some(w), Some(out), Some(scratch)) =
            (addr(a), addr(w), addr(out), addr(scratch))
        else {
            return Ok(false);
        };
        let lora = match lora {
            None => crate::backend::Nvfp4Lora::default(),
            Some((mid, bt, rank)) => {
                let (Some(mid), Some(bt)) = (addr(mid), addr(bt)) else {
                    return Ok(false);
                };
                crate::backend::Nvfp4Lora { mid, bt, rank }
            }
        };
        let bias = match bias {
            None => 0,
            Some(b) => {
                let Some(b) = addr(b) else {
                    return Ok(false);
                };
                b
            }
        };
        let epilogue = match epilogue {
            Nvfp4Epi::Store => crate::backend::Nvfp4Epilogue::Store,
            Nvfp4Epi::GateAdd(residual, seg) => {
                let Some(residual) = addr(residual) else {
                    return Ok(false);
                };
                crate::backend::Nvfp4Epilogue::GateAdd(crate::backend::Nvfp4GateAdd {
                    residual,
                    seg,
                })
            }
            Nvfp4Epi::SwiGlu => crate::backend::Nvfp4Epilogue::SwiGlu,
            Nvfp4Epi::QkNormRope(q) => crate::backend::Nvfp4Epilogue::QkNormRope(q),
        };
        let t0 = crate::trace::Instant::now();
        self.accel_drain()?;
        let t1 = crate::trace::Instant::now();
        let res = acc.gemm_nvfp4(&crate::backend::GemmNvfp4Addrs {
            a,
            w,
            out,
            scratch,
            m,
            n,
            k,
            lora,
            format,
            rows,
            bias,
            epilogue,
        });
        let res = res.and_then(|ran| self.accel_settle(acc).map(|()| ran));
        tracing::debug!(
            target: crate::trace::DIAG,
            op = "gemm_nvfp4",
            m,
            n,
            drain_us = (t1 - t0).as_micros() as u64,
            run_us = t1.elapsed().as_micros() as u64,
            "accel call",
        );
        match res {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator nvfp4 gemm failed; dequant path");
                Ok(false)
            }
        }
    }

    /// Tile-sparse attention with the gated compression branch on the
    /// backend's [`crate::backend::Accelerator`] (see
    /// [`crate::backend::VsaShape`]), with a scope-owned scratch. `reuse` =
    /// caller memory that is dead for the duration of the call (stream order
    /// makes earlier writes land before, later reads happen after): the INT8
    /// path's quantized Q/K go there when it is large enough, instead of a
    /// fresh allocation. Same flush/drain ordering as
    /// [`Self::try_accel_sdpa`]. `false` = no accelerator, a declined shape,
    /// or an unaddressable buffer: the caller runs dense attention.
    #[allow(clippy::too_many_arguments)]
    pub fn try_vsa(
        &self,
        shape: &crate::backend::VsaShape,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        gate: Option<BatchBuf<'wsp>>,
        out: BatchBuf<'wsp>,
        geometry: BatchBuf<'wsp>,
        reuse: Option<BatchBuf<'wsp>>,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        let Some(need) = acc.accepts_vsa(shape) else {
            return Ok(false);
        };
        let scratch = self.alloc(need.scratch)?;
        let qk_i8 = match reuse {
            _ if need.qk_i8 == 0 => None,
            Some(r) if r.len() >= need.qk_i8 => Some(r),
            _ => Some(self.alloc(need.qk_i8)?),
        };
        let addr = |b: BatchBuf<'wsp>| self.backend.device_address(&self.resolve(b));
        let opt_addr = |b: Option<BatchBuf<'wsp>>| b.map_or(Some(0), addr);
        let (
            Some(q),
            Some(k),
            Some(v),
            Some(gate),
            Some(out),
            Some(geometry),
            Some(scratch),
            Some(qk_i8),
        ) = (
            addr(q),
            addr(k),
            addr(v),
            opt_addr(gate),
            addr(out),
            addr(geometry),
            addr(scratch),
            opt_addr(qk_i8),
        )
        else {
            return Ok(false);
        };
        let t0 = crate::trace::Instant::now();
        self.accel_drain()?;
        let t1 = crate::trace::Instant::now();
        let res = acc.vsa(
            shape,
            &crate::backend::VsaAddrs {
                q,
                k,
                v,
                gate,
                out,
                geometry,
                scratch,
                qk_i8,
            },
        );
        let res = res.and_then(|ran| self.accel_settle(acc).map(|()| ran));
        tracing::debug!(
            target: crate::trace::DIAG,
            op = "vsa",
            drain_us = (t1 - t0).as_micros() as u64,
            run_us = t1.elapsed().as_micros() as u64,
            "accel call",
        );
        match res {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator vsa failed; dense attention");
                Ok(false)
            }
        }
    }

    /// Run a dense matmul with contract `desc` on the backend's
    /// [`crate::backend::Accelerator`] when every buffer is
    /// accelerator-addressable and it accepts the shape. Same flush/drain
    /// ordering as [`Self::try_accel_sdpa`]. `false` = run the wgpu op.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_gemm(
        &self,
        desc: &crate::ops::GemmDesc,
        a: &crate::backend::BufRef,
        b: &crate::backend::BufRef,
        dims: Option<&crate::backend::BufRef>,
        out: &crate::backend::BufRef,
        m: u32,
        n: u32,
        k: u32,
        epilogue: crate::backend::GemmEpilogue,
    ) -> Result<bool, B::Error> {
        let Some(acc) = self.backend.accelerator() else {
            return Ok(false);
        };
        if !acc.accepts_gemm(desc, m, n) {
            return Ok(false);
        }
        let addr = |b: &crate::backend::BufRef| self.backend.device_address(b);
        let dims = match dims {
            Some(d) => addr(d),
            None => Some(0),
        };
        let (Some(a), Some(b), Some(out), Some(dims)) = (addr(a), addr(b), addr(out), dims) else {
            return Ok(false);
        };
        let t0 = crate::trace::Instant::now();
        self.accel_drain()?;
        let addrs = crate::backend::GemmAddrs {
            a,
            b,
            out,
            dims,
            m,
            n,
            k,
            epilogue,
            checked: !self.deferred.on.get(),
        };
        let t1 = crate::trace::Instant::now();
        let res = acc
            .gemm(desc, &addrs)
            .and_then(|ran| self.accel_settle(acc).map(|()| ran));
        tracing::debug!(
            target: crate::trace::DIAG,
            op = "gemm",
            m,
            n,
            drain_us = (t1 - t0).as_micros() as u64,
            run_us = t1.elapsed().as_micros() as u64,
            "accel call",
        );
        match res {
            Ok(done) => Ok(done),
            Err(e) => {
                tracing::warn!(target: crate::trace::ADAPTER, error = %e, "accelerator gemm failed; wgpu op");
                Ok(false)
            }
        }
    }

    pub fn rmsnorm<O: crate::ops::RmsNormOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_rows: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::RmsNormBufs {
            x: &x,
            w: &w,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_rmsnorm::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_rows,
        )
    }

    pub fn layernorm<O: crate::ops::LayerNormOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_rows: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::LayerNormBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_layernorm::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn group_norm<O: crate::ops::GroupNormOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_rows: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::GroupNormBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_group_norm::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_rows,
        )
    }

    pub fn bcast_add<O: crate::ops::BcastAddOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let s = self.resolve(s);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::BcastAddBufs {
            x: &x,
            s: &s,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_bcast_add::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    pub fn bcast_affine<O: crate::ops::BcastAffineOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let s = self.resolve(s);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::BcastAffineBufs {
            x: &x,
            s: &s,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_bcast_affine::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bcast_fma<O: crate::ops::BcastFmaOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        y: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let s = self.resolve(s);
        let y = self.resolve(y);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::BcastFmaBufs {
            x: &x,
            s: &s,
            y: &y,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_bcast_fma::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bcast_modulate<O: crate::ops::BcastModulateOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        t: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let s = self.resolve(s);
        let t = self.resolve(t);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::BcastModulateBufs {
            x: &x,
            s: &s,
            t: &t,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_bcast_modulate::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope<O: crate::ops::RopeOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        freqs: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        rows: u32,
        heads: u32,
        pairs: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let freqs = self.resolve(freqs);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::RopeBufs {
            x: &x,
            freqs: &freqs,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_rope::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            rows,
            heads,
            pairs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sdpa<O: crate::ops::SdpaOp>(
        &self,
        pipeline: &B::Pipeline,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        mask: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        b: u32,
        s_q: u32,
        h_q: u32,
    ) -> Result<(), B::Error> {
        let q = self.resolve(q);
        let k = self.resolve(k);
        let v = self.resolve(v);
        let mask = self.resolve(mask);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::SdpaBufs {
            q: &q,
            k: &k,
            v: &v,
            mask: &mask,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_sdpa::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            b,
            s_q,
            h_q,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d<O: crate::ops::Conv2dOp>(
        &self,
        pipeline: &B::Pipeline,
        op: &O,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        cout: u32,
        m_spatial: u32,
        batch: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::Conv2dBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_conv2d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            op,
            &bufs,
            cout,
            m_spatial,
            batch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv3d<O: crate::ops::Conv3dOp>(
        &self,
        pipeline: &B::Pipeline,
        op: &O,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        cout: u32,
        m_spatial: u32,
        batch: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::Conv3dBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_conv3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            op,
            &bufs,
            cout,
            m_spatial,
            batch,
        )
    }

    pub fn rmsnorm3d<O: crate::ops::RmsNorm3dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_pos: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::RmsNorm3dBufs {
            x: &x,
            w: &w,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_rmsnorm3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_pos,
        )
    }

    pub fn pixel_norm3d<O: crate::ops::PixelNorm3dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_pos: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::PixelNorm3dBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_pixel_norm3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_pos,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d<O: crate::ops::Conv1dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::Conv1dBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_conv1d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d<O: crate::ops::ConvTranspose1dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::ConvTranspose1dBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_conv_transpose1d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    pub fn scale<O: crate::ops::ScaleOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::ScaleBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_scale::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n,
        )
    }

    pub fn leaky_relu<O: crate::ops::LeakyReluOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::LeakyReluBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_leaky_relu::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n,
        )
    }

    pub fn replicate_pad1d<O: crate::ops::ReplicatePad1dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::ReplicatePad1dBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_replicate_pad1d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    pub fn snake_beta<O: crate::ops::SnakeBetaOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        alpha: BatchBuf<'wsp>,
        beta: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let alpha = self.resolve(alpha);
        let beta = self.resolve(beta);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::SnakeBetaBufs {
            x: &x,
            alpha: &alpha,
            beta: &beta,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_snake_beta::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n,
        )
    }

    pub fn depth_to_space3d<O: crate::ops::DepthToSpace3dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::DepthToSpace3dBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_depth_to_space3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    pub fn concat_time<O: crate::ops::ConcatTimeOp>(
        &self,
        pipeline: &B::Pipeline,
        a: BatchBuf<'wsp>,
        b: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::ConcatTimeBufs {
            a: &a,
            b: &b,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_concat_time::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    pub fn transpose12<O: crate::ops::Transpose12Op>(
        &self,
        pipeline: &B::Pipeline,
        input: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        total: u32,
    ) -> Result<(), B::Error> {
        let input = self.resolve(input);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::Transpose12Bufs {
            input: &input,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_transpose12::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            total,
        )
    }

    pub fn scatter_pad_rows<O: crate::ops::ScatterPadRowsOp>(
        &self,
        pipeline: &B::Pipeline,
        pad: BatchBuf<'wsp>,
        mask: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        dst: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let pad = self.resolve(pad);
        let mask = self.resolve(mask);
        let uniform = self.resolve(uniform);
        let dst = self.resolve(dst);
        let bufs = crate::ops::ScatterPadRowsBufs {
            pad: &pad,
            mask: &mask,
            uniform: &uniform,
            dst: &dst,
        };
        crate::ops::dispatch_scatter_pad_rows::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    /// Expand a compact relative-position bias `table [num_buckets, H]` +
    /// `bucket_map [S,S]` (u32) into a dense per-head SDPA mask `[H,S,S]`.
    /// `n` is the output element count (f32 acts) or word count (`H*S*S/2`,
    /// packed acts).
    pub fn relpos_bias<O: crate::ops::RelposBiasOp>(
        &self,
        pipeline: &B::Pipeline,
        table: BatchBuf<'wsp>,
        bucket_map: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n: u32,
    ) -> Result<(), B::Error> {
        let table = self.resolve(table);
        let bucket_map = self.resolve(bucket_map);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::RelposBiasBufs {
            table: &table,
            bucket_map: &bucket_map,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_relpos_bias::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_split<O: crate::ops::QkvSplitOp>(
        &self,
        pipeline: &B::Pipeline,
        input: BatchBuf<'wsp>,
        q: BatchBuf<'wsp>,
        k: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        n_words: u32,
    ) -> Result<(), B::Error> {
        let input = self.resolve(input);
        let q = self.resolve(q);
        let k = self.resolve(k);
        let v = self.resolve(v);
        let uniform = self.resolve(uniform);
        let bufs = crate::ops::QkvSplitBufs {
            input: &input,
            q: &q,
            k: &k,
            v: &v,
            uniform: &uniform,
        };
        crate::ops::dispatch_qkv_split::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_words,
        )
    }

    /// SwiGLU over a fused `[gate; value]` projection. `n_elems` is the OUTPUT
    /// element count (`rows * h`), half the input's.
    pub fn silu_mul_fused<O: crate::ops::SiluMulFusedOp>(
        &self,
        pipeline: &B::Pipeline,
        input: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let input = self.resolve(input);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::SiluMulFusedBufs {
            input: &input,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::silu_mul_fused::dispatch_silu_mul_fused::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    pub fn upsample2d_nearest<O: crate::ops::Upsample2dNearestOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::Upsample2dNearestBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_upsample2d_nearest::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out_elems,
        )
    }

    pub fn dupup3d<O: crate::ops::DupUp3dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::DupUp3dBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_dupup3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out_elems,
        )
    }

    pub fn avgdown3d<O: crate::ops::AvgDown3dOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::AvgDown3dBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_avgdown3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out_elems,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hunyuan_upsample3d<O: crate::ops::HunyuanUpsample3dOp>(
        &self,
        pipeline: &B::Pipeline,
        h: BatchBuf<'wsp>,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_out_elems: u32,
    ) -> Result<(), B::Error> {
        let h = self.resolve(h);
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::HunyuanUpsample3dBufs {
            h: &h,
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_hunyuan_upsample3d::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out_elems,
        )
    }

    /// `memcat` (MemBlock cat-with-prev-frame): `x [T,C,H,W]` -> `[T,2C,H,W]`
    /// with the causal one-frame shift fused (see `ops::memcat`). `n_out` is the
    /// output element count (`T*2C*H*W`).
    pub fn memcat<O: crate::ops::MemCatOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        prev: BatchBuf<'wsp>,
        n_out: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let prev = self.resolve(prev);
        let bufs = crate::ops::MemCatBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
            prev: &prev,
        };
        crate::ops::dispatch_memcat::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_out,
        )
    }

    /// Raw dispatch: `bufs` bind to slots `0..n` in order, explicit grid. For
    /// kernels whose launch shape is not a function of one output's size
    /// (`ops::window_attn`, `ops::hadamard`).
    pub fn dispatch(
        &self,
        pipeline: &B::Pipeline,
        bufs: &[BatchBuf<'wsp>],
        workgroups: [u32; 3],
    ) -> Result<(), B::Error> {
        let refs: Vec<BufRef> = bufs.iter().map(|&b| self.resolve(b)).collect();
        let bindings: Vec<Binding> = refs
            .iter()
            .enumerate()
            .map(|(i, r)| r.binding(i as u32))
            .collect();
        self.backend
            .dispatch(&mut self.encoder_mut(), pipeline, &bindings, workgroups)
    }

    /// Generic elementwise op dispatch (AddF32, MulF32, SiluF32, TanhF32).
    pub fn dispatch_op<O: crate::ops::Op>(
        &self,
        pipeline: &B::Pipeline,
        inputs: &[BatchBuf<'wsp>],
        output: BatchBuf<'wsp>,
    ) -> Result<(), B::Error> {
        for h in inputs {
            debug_assert_eq!(h.scope_id, self.scope_id);
        }
        let input_refs: Vec<BufRef> = inputs.iter().map(|h| h.buf).collect();
        let output_ref = self.resolve(output);
        crate::ops::dispatch_op::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &input_refs,
            output_ref,
        )
    }

    /// Per-head grouped linear (MobileWan ReHyAt q/k embed). `n_out` is the
    /// output element count `rows * H * Npg`. See [`crate::ops::GroupedMatmulF32`].
    #[allow(clippy::too_many_arguments)]
    /// Tiled per-head grouped matmul. `rows`/`h`/`npg` drive the launch grid and
    /// must match the uniform's fields (`kpg` rides in the uniform). See
    /// [`crate::ops::GroupedMatmulF32`].
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_matmul(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        w: BatchBuf<'wsp>,
        bias: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        rows: u32,
        h: u32,
        npg: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let w = self.resolve(w);
        let bias = self.resolve(bias);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::GroupedMatmulBufs {
            x: &x,
            w: &w,
            bias: &bias,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_grouped_matmul(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            rows,
            h,
            npg,
        )
    }

    /// Polynomial feature expansion. `n_elems` is the element count
    /// `rows * H * P`. See [`crate::ops::PolyExpandF32`].
    pub fn poly_expand<O: crate::ops::PolyExpandOp>(
        &self,
        pipeline: &B::Pipeline,
        x: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_elems: u32,
    ) -> Result<(), B::Error> {
        let x = self.resolve(x);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::PolyExpandBufs {
            x: &x,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_poly_expand::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_elems,
        )
    }

    /// Fused local-windowed softmax + linear-recurrent read. `n_threads` is
    /// `ct * H`. See [`crate::ops::RehyatAttnF32`].
    #[allow(clippy::too_many_arguments)]
    pub fn rehyat_attn<O: crate::ops::RehyatAttnOp>(
        &self,
        pipeline: &B::Pipeline,
        q: BatchBuf<'wsp>,
        kwin: BatchBuf<'wsp>,
        vwin: BatchBuf<'wsp>,
        phiq: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        z: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        out: BatchBuf<'wsp>,
        n_threads: u32,
    ) -> Result<(), B::Error> {
        let q = self.resolve(q);
        let kwin = self.resolve(kwin);
        let vwin = self.resolve(vwin);
        let phiq = self.resolve(phiq);
        let s = self.resolve(s);
        let z = self.resolve(z);
        let uniform = self.resolve(uniform);
        let out = self.resolve(out);
        let bufs = crate::ops::RehyatAttnBufs {
            q: &q,
            kwin: &kwin,
            vwin: &vwin,
            phiq: &phiq,
            s: &s,
            z: &z,
            uniform: &uniform,
            out: &out,
        };
        crate::ops::dispatch_rehyat_attn::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_threads,
        )
    }

    /// Recurrent-state accumulate (`S`/`z` in-place `+=`). `n_threads` is
    /// `H * P`. See [`crate::ops::RehyatStateUpdateF32`].
    #[allow(clippy::too_many_arguments)]
    pub fn rehyat_state_update<O: crate::ops::RehyatStateUpdateOp>(
        &self,
        pipeline: &B::Pipeline,
        phik: BatchBuf<'wsp>,
        v: BatchBuf<'wsp>,
        s: BatchBuf<'wsp>,
        z: BatchBuf<'wsp>,
        uniform: BatchBuf<'wsp>,
        n_threads: u32,
    ) -> Result<(), B::Error> {
        let phik = self.resolve(phik);
        let v = self.resolve(v);
        let s = self.resolve(s);
        let z = self.resolve(z);
        let uniform = self.resolve(uniform);
        let bufs = crate::ops::RehyatStateUpdateBufs {
            phik: &phik,
            v: &v,
            s: &s,
            z: &z,
            uniform: &uniform,
        };
        crate::ops::dispatch_rehyat_state_update::<O, _>(
            self.backend,
            &mut self.encoder_mut(),
            pipeline,
            &bufs,
            n_threads,
        )
    }

    /// Encode a buffer-to-buffer copy inside this scope's encoder.
    /// Write raw bytes into any scope-visible buffer (honors the view's
    /// offset). Executes before the scope's encoder at submit (queue write
    /// ordering), so it acts as a pre-fill for buffers the dispatches write.
    pub fn write_bytes(
        &self,
        dst: BatchBuf<'wsp>,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), B::Error> {
        let r = self.resolve(dst);
        self.note_backend_work();
        self.backend.write_buffer(r.id, r.offset + offset, bytes)
    }

    pub fn copy_buffer_to_buffer(
        &self,
        src: BatchBuf<'wsp>,
        src_offset: u64,
        dst: BatchBuf<'wsp>,
        dst_offset: u64,
        len: u64,
    ) -> Result<(), B::Error> {
        let src = self.resolve(src);
        let dst = self.resolve(dst);
        self.backend.copy_buffer_to_buffer(
            &mut self.encoder_mut(),
            src.id,
            src_offset + src.offset,
            dst.id,
            dst_offset + dst.offset,
            len,
        )
    }
}

/// Diag-only specialization: forward `WgpuBackend::read_buffer_via_encoder`
/// through the scope's encoder so VAE diag helpers can stage readbacks inside
/// the same submit as compute (avoids the multi-submit driver wedge).
impl<'wsp> BatchScope<'wsp, crate::backend::WgpuBackend> {
    pub fn read_buffer_via_encoder(
        &self,
        buf: BatchBuf<'wsp>,
        offset: u64,
        len: u64,
    ) -> Result<
        impl std::future::Future<Output = Result<Vec<u8>, crate::backend::WgpuError>> + use<>,
        crate::backend::WgpuError,
    > {
        let r = self.resolve(buf);
        self.backend
            .read_buffer_via_encoder(&mut self.encoder_mut(), r.id, offset + r.offset, len)
    }
}

/// Dynamic per-phase scope packer for VRAM-budget-driven submission.
///
/// Holds at most one open [`BatchScope`] plus a live-bytes counter against a
/// user-supplied `budget_bytes`. Callers drive a sequence of phases; the
/// packer decides per phase whether to keep dispatching into the same scope
/// (cheap, no extra submit) or cut and open a fresh one (frees prior-phase
/// workspace once the in-flight submit completes).
///
/// At small input sizes where every phase fits within the budget under one
/// scope, the packer collapses to a single submit per block — zero overhead
/// vs. the pre-packer shape.
///
/// Lifetime model: carry buffers across cuts are owned by the packer in
/// `carry_holds: Vec<WsBuf>`. The matching `BufRef`s are imported into the
/// new scope via [`BatchScope::import_copy`], which skips the `&'wsp BufRef`
/// tether — the packer's hold-bag is the runtime guarantee that those
/// `WsBuf`s outlive any scope they're imported into. On each cut, the prior
/// cut's carry is folded into the just-submitted scope's completion future
/// so it can release back to the pool as soon as GPU is done.
///
/// Caller flow:
/// ```ignore
/// let mut packer = ScopePacker::new(workspace, budget);
/// // Phase 1
/// let p1_peak = ...;
/// let scope1 = packer.scope_for_phase(p1_peak);
/// let q = scope1.alloc(...)?;
/// // ...dispatches into scope1...
/// // Cut between phases (or keep going in same scope if budget allows).
/// let [q_in_p2] = packer.advance([q], peak_p2).await?;
/// let scope2 = packer.scope();
/// // ...dispatches into scope2, q_in_p2 is a valid BatchBuf here...
/// packer.finish().await?;
/// ```
type ScopeSubmitFuture<'wsp, B> = core::pin::Pin<
    Box<dyn core::future::Future<Output = Result<(), <B as Backend>::Error>> + 'wsp>,
>;

pub struct ScopePacker<'wsp, B: Backend> {
    workspace: &'wsp Workspace<B>,
    budget_bytes: u64,
    current: Option<BatchScope<'wsp, B>>,
    current_live: u64,
    pending: Vec<ScopeSubmitFuture<'wsp, B>>,
    carry_holds: Vec<WsBuf<B>>,
    /// Every scope runs in [`BatchScope::accel_begin_mixed`] mode.
    accel_mixed: bool,
}

impl<'wsp, B: Backend> ScopePacker<'wsp, B>
where
    B::Error: 'wsp,
    B: 'wsp,
{
    /// Max submits left in flight (queued but not yet awaited) before a `cut`
    /// blocks to drain the oldest. Bounds peak VRAM to ~this many phases of
    /// workspace: each cut scope's guards stay live until its completion future
    /// is awaited, so without this bound a long-lived packer (e.g. the whole
    /// VAE frame decode) pins every phase's scratch at once and OOMs at native
    /// res. 2 keeps one submit overlapping GPU exec with the next phase's encode
    /// while still recycling buffers back to the pool every cut.
    const MAX_INFLIGHT: usize = 2;

    /// New packer with a single open scope and no live workspace charged.
    pub fn new(workspace: &'wsp Workspace<B>, budget_bytes: u64) -> Self {
        Self {
            workspace,
            budget_bytes,
            current: Some(workspace.batch()),
            current_live: 0,
            pending: Vec::new(),
            carry_holds: Vec::new(),
            accel_mixed: false,
        }
    }

    /// Run this and every later scope in [`BatchScope::accel_begin_mixed`]
    /// mode. `false` = no accelerator.
    pub fn accel_mixed(&mut self) -> bool {
        self.accel_mixed = self.scope().accel_begin_mixed();
        self.accel_mixed
    }

    /// Current open scope. Panics if a cut consumed it without opening the
    /// next (internal use after `cut`).
    pub fn scope(&self) -> &BatchScope<'wsp, B> {
        self.current
            .as_ref()
            .expect("ScopePacker: no open scope (cut without re-open?)")
    }

    /// Phase entry: caller declares the next phase's estimated peak
    /// workspace. If charging this peak onto the current scope would push
    /// live bytes above the budget AND the current scope already has
    /// workspace charged to it, returns true (caller should cut by calling
    /// [`Self::advance`]). Otherwise returns false and the caller dispatches
    /// into the existing scope.
    ///
    /// Pure query — does not mutate the packer's live counter. Pair with
    /// [`Self::charge`] once the caller commits to dispatching.
    pub fn would_overflow(&self, peak_bytes: u64) -> bool {
        self.current_live > 0 && self.current_live + peak_bytes > self.budget_bytes
    }

    /// Charge `peak_bytes` against the current scope's live counter. Call
    /// after a phase decides to dispatch into the current scope (i.e. no
    /// cut was needed).
    pub fn charge(&mut self, peak_bytes: u64) {
        self.current_live += peak_bytes;
    }

    /// Cut the current scope: queue its submit (deferred), hand back carry
    /// `BatchBuf`s in the freshly opened next scope, and charge `peak_bytes`
    /// against the new scope's live counter.
    ///
    /// `carry_in` are outputs from the current scope to thread into the new
    /// scope. The packer extracts the matching `WsBuf`s from the submitted
    /// scope, moves them into its hold-bag, and imports their `BufRef`s into
    /// the new scope as the returned `BatchBuf`s (same order as `carry_in`).
    ///
    /// The prior cut's carry (now stale w.r.t. fresh scopes) folds into the
    /// just-submitted scope's completion future so it releases to pool when
    /// GPU finishes consuming it.
    pub async fn cut(
        &mut self,
        carry_in: &[BatchBuf<'wsp>],
        peak_bytes: u64,
    ) -> Result<Vec<BatchBuf<'wsp>>, B::Error> {
        let scope = self
            .current
            .take()
            .expect("ScopePacker::cut: no open scope");
        scope.accel_end();
        let BatchScope {
            workspace: _,
            backend,
            encoder,
            guards,
            spare: _,
            scope_id: _,
            deferred: _,
            gemm_scratch: _,
            _life: _,
        } = scope;
        let enc = encoder
            .into_inner()
            .expect("BatchScope encoder already taken");
        let mut guards = guards.into_inner();
        let mut prior_carry = core::mem::take(&mut self.carry_holds);
        let mut new_carry: Vec<WsBuf<B>> = Vec::with_capacity(carry_in.len());
        // Fused-pair carries (alloc_pair) yield two carry_in BatchBufs that
        // share one WsBuf id (data + scale sub-views over the same allocation).
        // Move the guard exactly once per unique id; the aliased sub-view
        // stays valid because new_carry holds the WsBuf for the new scope.
        for h in carry_in {
            let id = h.buf.id;
            if new_carry.iter().any(|w| w.id() == id) {
                continue;
            }
            if let Some(idx) = guards.iter().position(|g| g.id() == id) {
                new_carry.push(guards.swap_remove(idx));
            } else if let Some(idx) = prior_carry.iter().position(|g| g.id() == id) {
                new_carry.push(prior_carry.swap_remove(idx));
            } else {
                panic!(
                    "ScopePacker::cut: carry BatchBuf id={:?} not found in current scope guards or prior carry",
                    id
                );
            }
        }
        let fut = backend.submit(enc);
        let completion = async move {
            let _g = guards;
            let _p = prior_carry;
            fut.await
        };
        self.pending.push(Box::pin(completion));
        self.carry_holds = new_carry;
        // Backpressure: drain the oldest in-flight submits until at most
        // MAX_INFLIGHT remain. Awaiting a completion future drops its scope's
        // guards (and folded prior carry) back to the pool, so the next scope's
        // allocs reuse those buffers instead of growing VRAM. `carry_holds` is
        // already moved above, so the live carry survives the await.
        while self.pending.len() > Self::MAX_INFLIGHT {
            self.pending.remove(0).await?;
        }
        self.current = Some(self.workspace.batch());
        self.current_live = peak_bytes;
        let new_scope = self.current.as_ref().unwrap();
        if self.accel_mixed {
            new_scope.accel_begin_mixed();
        }
        // Re-mint one BatchBuf per carry_in entry, preserving each input's
        // exact (id, offset, len) sub-view so fused pairs come back as the
        // same two views the caller passed in.
        Ok(carry_in
            .iter()
            .map(|h| new_scope.import_copy(h.buf))
            .collect())
    }

    /// Decide-and-cut helper. If `would_overflow(peak_bytes)` then `cut(...)`
    /// else pass `carry_in` through (still valid in the current scope) and
    /// `charge(peak_bytes)`. Returns the BatchBufs to use in the next phase.
    pub async fn advance(
        &mut self,
        carry_in: &[BatchBuf<'wsp>],
        peak_bytes: u64,
    ) -> Result<Vec<BatchBuf<'wsp>>, B::Error> {
        if self.would_overflow(peak_bytes) {
            self.cut(carry_in, peak_bytes).await
        } else {
            self.charge(peak_bytes);
            Ok(carry_in.to_vec())
        }
    }

    /// Submit the final scope and return a future that resolves when every
    /// queued submit (including this one) completes. The packer is consumed.
    ///
    /// `outs` survives the final scope as owned `WsBuf`s (same as
    /// `BatchScope::submit_many_deferred`); the rest of the final scope's
    /// guards drop on GPU completion. Hold-bag (carry from the prior cut)
    /// folds into the final completion future.
    pub fn finish(
        mut self,
        outs: &[BatchBuf<'wsp>],
    ) -> (
        Vec<WsBuf<B>>,
        impl core::future::Future<Output = Result<(), B::Error>> + 'wsp,
    ) {
        let scope = self.current.take().expect("ScopePacker::finish: no scope");
        let (out_wsbufs, fut) = scope.submit_many_deferred(outs);
        let prior_carry = self.carry_holds;
        let pending = self.pending;
        let final_fut = async move {
            let _hold = prior_carry;
            for f in pending {
                f.await?;
            }
            fut.await
        };
        (out_wsbufs, final_fut)
    }

    /// Submit-void variant of [`Self::finish`] — no output buffers survive.
    pub fn finish_void(
        mut self,
    ) -> impl core::future::Future<Output = Result<(), B::Error>> + 'wsp {
        let scope = self.current.take().expect("ScopePacker::finish: no scope");
        let fut = scope.submit_deferred();
        let prior_carry = self.carry_holds;
        let pending = self.pending;
        async move {
            let _hold = prior_carry;
            for f in pending {
                f.await?;
            }
            fut.await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct MockBackend {
        next: AtomicU64,
        allocated: Mutex<std::collections::HashSet<GpuBufferId>>,
        mem: Arc<crate::mem::MemAccount>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                next: AtomicU64::new(1),
                allocated: Default::default(),
                mem: crate::mem::MemAccount::new(),
            }
        }
        fn live(&self) -> usize {
            self.allocated.lock().unwrap().len()
        }
    }

    impl Backend for MockBackend {
        type Error = ();
        type CommandEncoder = ();
        type Pipeline = ();
        type StagedWrite = Vec<u8>;
        fn stage_write(&self, _: GpuBufferId, _: u64, len: u64) -> Result<Vec<u8>, ()> {
            Ok(vec![0; len as usize])
        }
        fn allocate(&self, _bytes: u64) -> Result<GpuBufferId, ()> {
            let id = GpuBufferId(self.next.fetch_add(1, Ordering::Relaxed));
            self.allocated.lock().unwrap().insert(id);
            Ok(id)
        }
        fn budget_oom_error(&self, _bytes: u64) {}
        fn free(&self, id: GpuBufferId) {
            self.allocated.lock().unwrap().remove(&id);
        }
        fn mem_account(&self) -> &Arc<crate::mem::MemAccount> {
            &self.mem
        }
        fn write_buffer(&self, _: GpuBufferId, _: u64, _: &[u8]) -> Result<(), ()> {
            Ok(())
        }
        fn create_command_encoder(&self) {}
        fn dispatch(
            &self,
            _: &mut (),
            _: &(),
            _: &[crate::backend::Binding],
            _: [u32; 3],
        ) -> Result<(), ()> {
            Ok(())
        }
        fn copy_buffer_to_buffer(
            &self,
            _: &mut (),
            _: GpuBufferId,
            _: u64,
            _: GpuBufferId,
            _: u64,
            _: u64,
        ) -> Result<(), ()> {
            Ok(())
        }
        async fn submit(&self, _: ()) -> Result<(), ()> {
            Ok(())
        }
        fn flush_encoder(&self, _: ()) -> Result<(), ()> {
            Ok(())
        }
        async fn create_pipeline(
            &self,
            _: &str,
            _: &str,
            _: &str,
            _: &[crate::backend::BindingLayout],
        ) -> Result<(), ()> {
            Ok(())
        }
        async fn read_buffer(&self, _: GpuBufferId, _: u64, _: u64) -> Result<Vec<u8>, ()> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn each_concurrent_alloc_distinct_buffer() {
        let b = Arc::new(MockBackend::new());
        let ws = Workspace::new(b.clone(), MemArbiter::unlimited());
        let r1 = ws.alloc(100).unwrap();
        let r2 = ws.alloc(100).unwrap();
        assert_ne!(r1.id(), r2.id());
        assert_eq!(r1.len(), 100);
        assert_eq!(r1.as_buf_ref().offset, 0);
    }

    #[test]
    fn drop_recycles_same_class() {
        let b = Arc::new(MockBackend::new());
        let ws = Workspace::new(b.clone(), MemArbiter::unlimited());
        let (id1, id2) = {
            let r1 = ws.alloc(100).unwrap();
            let r2 = ws.alloc(100).unwrap();
            (r1.id(), r2.id())
        };
        // Both guards dropped; the two physical buffers stayed alive in the pool.
        assert_eq!(b.live(), 2);
        let r3 = ws.alloc(100).unwrap();
        let r4 = ws.alloc(100).unwrap();
        assert!(r3.id() == id1 || r3.id() == id2);
        assert!(r4.id() == id1 || r4.id() == id2);
        assert_eq!(b.live(), 2); // no new allocate
    }

    #[test]
    fn distinct_classes_dont_share() {
        let b = Arc::new(MockBackend::new());
        let ws = Workspace::new(b.clone(), MemArbiter::unlimited());
        {
            let _r1 = ws.alloc(100).unwrap(); // class 256
            let _r2 = ws.alloc(4096).unwrap(); // class 4096
        }
        let r3 = ws.alloc(80).unwrap(); // class 256 -> reuse
        let _r4 = ws.alloc(4096).unwrap(); // class 4096 -> reuse
        assert_eq!(b.live(), 2);
        assert_eq!(r3.len(), 80);
        let _r5 = ws.alloc(300).unwrap(); // class 512 -> fresh
        assert_eq!(b.live(), 3);
    }

    #[test]
    fn workspace_drop_frees_pool() {
        let b = Arc::new(MockBackend::new());
        {
            let ws = Workspace::new(b.clone(), MemArbiter::unlimited());
            let r1 = ws.alloc(100).unwrap();
            let r2 = ws.alloc(100).unwrap();
            assert_eq!(b.live(), 2);
            drop(r1);
            drop(r2);
            // Guards drop, OwnedBuffers go into the pool's free-list.
            assert_eq!(b.live(), 2);
            assert_eq!(ws.free_count(), 2);
        }
        // Workspace dropped -> Inner dropped -> OwnedBuffers in free-list drop -> backend.free
        assert_eq!(b.live(), 0);
    }

    #[test]
    fn guard_outliving_workspace_still_frees() {
        let b = Arc::new(MockBackend::new());
        let guard;
        {
            let ws = Workspace::new(b.clone(), MemArbiter::unlimited());
            guard = ws.alloc(100).unwrap();
            assert_eq!(b.live(), 1);
        }
        // Workspace gone; guard still holds the OwnedBuffer.
        assert_eq!(b.live(), 1);
        drop(guard);
        // Weak-upgrade fails; OwnedBuffer drops directly, freeing.
        assert_eq!(b.live(), 0);
    }
}
