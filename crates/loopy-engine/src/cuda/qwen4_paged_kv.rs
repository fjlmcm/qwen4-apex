//! Paged QSA KV Cache Pool (`FP16` / `FP8_64` / `NF4_64`), compact `16`-token `k_raw` ring,
//! `FP16` paged `k_pool`, CoW reference-counted page allocator, and GDN/PLE Prefix Snapshot Cache
//! for Qwen4-35B-A3B (`qwen4-apex`).
//!
//! Memory per token across Qwen4's 10 QSA layers (`n_kv=2, head_dim=256, idx_hd=128, kpool=4`):
//!   - Legacy contiguous FP16 + FP32 k_raw + FP32 k_pool: `26.25 KiB/tok` (`26.25 GiB` @ 1M -> OOM 32G)
//!   - Paged `FP16` (`--kv-bits 16`) + 16-tok ring + FP16 k_pool: `20.625 KiB/tok` (`-21.4%`)
//!   - Paged `FP8_64` (`--kv-bits 8`) + 16-tok ring + FP16 k_pool: `10.94 KiB/tok` (`-58.3%`)
//!   - Paged `NF4_64` (`--kv-bits 4`) + 16-tok ring + FP16 k_pool: `5.94 KiB/tok` (`-77.4%`, fits **1M** in ~28.5 GiB on 32G RTX 5090!)

use std::collections::VecDeque;
use std::sync::Arc;

use loopy_core::Qwen4Config;
use loopy_cuda::qwen4_apex::{
    self as q4a, Q4A_KPOOL_PER_PAGE, Q4A_KRAW_RING_CAP, Q4A_KV_FMT_FP16, Q4A_KV_FMT_FP8_64,
    Q4A_KV_FMT_NF4_64, Q4A_PAGE_TOKENS,
};
use loopy_cuda::{CudaBuffer, CudaDevice, CudaStream, PinnedHostBuffer};

use crate::error::{EngineError, Result};

/// Quantization format for paged QSA K/V pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Qwen4KvBits {
    Fp16 = 16,
    Fp8 = 8,
    Nf4 = 4,
}

impl Qwen4KvBits {
    pub fn from_u8(bits: u8) -> Result<Self> {
        match bits {
            16 => Ok(Self::Fp16),
            8 => Ok(Self::Fp8),
            4 => Ok(Self::Nf4),
            other => Err(EngineError::InvalidArgument(format!(
                "unsupported Qwen4 --kv-bits {other} (expected 4, 8, or 16)"
            ))),
        }
    }

    /// Resolves Qwen4 KV format from explicit option, `LOOPY_QWEN4_KV_BITS`, or smart VRAM auto-pick.
    pub fn resolve(opt: Option<u8>, total_vram_bytes: usize, max_ctx: usize) -> Result<Self> {
        if let Some(b) = opt {
            return Self::from_u8(b);
        }
        if let Ok(raw) = std::env::var("LOOPY_QWEN4_KV_BITS") {
            if let Ok(b) = raw.trim().parse::<u8>() {
                return Self::from_u8(b);
            }
        }
        // Smart default: NF4_64 when requesting >= 512K context on <= 36 GiB GPUs (fits full 1M on 32G 5090!),
        // otherwise FP8_64 (58.3% smaller than FP16, 100% outlier-proof per-64 FP16 scales!).
        if max_ctx >= 524_288 && total_vram_bytes <= 38 * (1usize << 30) {
            Ok(Self::Nf4)
        } else {
            Ok(Self::Fp8)
        }
    }

    #[inline]
    pub const fn ffi_fmt(self) -> u32 {
        match self {
            Self::Fp16 => Q4A_KV_FMT_FP16,
            Self::Fp8 => Q4A_KV_FMT_FP8_64,
            Self::Nf4 => Q4A_KV_FMT_NF4_64,
        }
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8_64",
            Self::Nf4 => "nf4_64",
        }
    }

    /// Bytes per single 256-token physical page for ONE QSA layer (K + V + scales + FP16 k_pool).
    pub fn page_bytes_per_layer(
        self,
        n_kv_heads: usize,
        head_dim: usize,
        idx_head_dim: usize,
        has_indexer: bool,
    ) -> usize {
        let k_data = self.kv_data_page_bytes(n_kv_heads, head_dim);
        let k_sc = self.kv_scale_page_bytes(n_kv_heads, head_dim);
        let kpool = if has_indexer {
            Q4A_KPOOL_PER_PAGE * idx_head_dim * 2
        } else {
            0
        };
        2 * (k_data + k_sc) + kpool
    }

    #[inline]
    pub fn kv_data_page_bytes(self, n_kv_heads: usize, head_dim: usize) -> usize {
        let elems = Q4A_PAGE_TOKENS * n_kv_heads * head_dim;
        match self {
            Self::Fp16 => elems * 2,
            Self::Fp8 => elems,
            Self::Nf4 => elems / 2,
        }
    }

    #[inline]
    pub fn kv_scale_page_bytes(self, n_kv_heads: usize, head_dim: usize) -> usize {
        match self {
            Self::Fp16 => 0,
            Self::Fp8 | Self::Nf4 => Q4A_PAGE_TOKENS * n_kv_heads * (head_dim / 64) * 2,
        }
    }
}

/// Device buffers for one QSA layer inside the shared paged KV pool.
pub struct Qwen4PagedLayerBuffers {
    pub k_data: Arc<CudaBuffer>,
    pub k_scales: Option<Arc<CudaBuffer>>,
    pub v_data: Arc<CudaBuffer>,
    pub v_scales: Option<Arc<CudaBuffer>>,
    /// Compact 16-token circular ring `[max_slots, 16, idx_head_dim]` FP32 (80 KiB/slot across 10 layers!).
    pub k_raw_ring: Option<Arc<CudaBuffer>>,
    /// Paged FP16 pooled indexer keys `[total_pages, 64, idx_head_dim]` FP16 (16 KiB/page/layer).
    pub k_pool_pages: Option<Arc<CudaBuffer>>,
    pub compress_ratio: usize,
    pub kv_data_page_bytes: usize,
    pub kv_scale_page_bytes: usize,
    pub kpool_page_bytes: usize,
}

impl Qwen4PagedLayerBuffers {
    fn alloc(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        compress_ratio: usize,
        kv_bits: Qwen4KvBits,
        total_pages: usize,
        max_slots: usize,
    ) -> Result<Self> {
        let total_pages = total_pages.max(1);
        let kv_data_page_bytes = kv_bits.kv_data_page_bytes(cfg.n_kv_heads, cfg.head_dim);
        let kv_scale_page_bytes = kv_bits.kv_scale_page_bytes(cfg.n_kv_heads, cfg.head_dim);
        let k_data = device.alloc_zeroed(
            (total_pages * kv_data_page_bytes).max(16),
            Some("q4a_kv_k_data"),
        )?;
        let v_data = device.alloc_zeroed(
            (total_pages * kv_data_page_bytes).max(16),
            Some("q4a_kv_v_data"),
        )?;
        let (k_scales, v_scales) = if kv_scale_page_bytes > 0 {
            (
                Some(device.alloc_zeroed(
                    (total_pages * kv_scale_page_bytes).max(16),
                    Some("q4a_kv_k_scales"),
                )?),
                Some(device.alloc_zeroed(
                    (total_pages * kv_scale_page_bytes).max(16),
                    Some("q4a_kv_v_scales"),
                )?),
            )
        } else {
            (None, None)
        };

        let (k_raw_ring, k_pool_pages, kpool_page_bytes) = if compress_ratio > 0 {
            let ring_bytes = max_slots * Q4A_KRAW_RING_CAP * cfg.indexer_head_dim * 4;
            let kpool_pb = Q4A_KPOOL_PER_PAGE * cfg.indexer_head_dim * 2;
            (
                Some(device.alloc_zeroed(ring_bytes.max(16), Some("q4a_idx_kraw_ring"))?),
                Some(device.alloc_zeroed(
                    (total_pages * kpool_pb).max(16),
                    Some("q4a_idx_kpool_f16"),
                )?),
                kpool_pb,
            )
        } else {
            (None, None, 0)
        };

        Ok(Self {
            k_data,
            k_scales,
            v_data,
            v_scales,
            k_raw_ring,
            k_pool_pages,
            compress_ratio,
            kv_data_page_bytes,
            kv_scale_page_bytes,
            kpool_page_bytes,
        })
    }

    #[inline]
    pub fn k_scales_ptr(&self) -> u64 {
        self.k_scales.as_ref().map_or(0, |b| b.dev_ptr())
    }

    #[inline]
    pub fn v_scales_ptr(&self) -> u64 {
        self.v_scales.as_ref().map_or(0, |b| b.dev_ptr())
    }

    pub fn copy_page_d2d(
        &self,
        stream: &CudaStream,
        dst_page: u32,
        src_page: u32,
    ) -> Result<()> {
        let dp = dst_page as u64;
        let sp = src_page as u64;
        q4a::copy_qsa_page(
            stream,
            self.k_data.dev_ptr(),
            dp,
            sp,
            self.kv_data_page_bytes as u64,
        )?;
        q4a::copy_qsa_page(
            stream,
            self.v_data.dev_ptr(),
            dp,
            sp,
            self.kv_data_page_bytes as u64,
        )?;
        if let Some(ks) = &self.k_scales {
            q4a::copy_qsa_page(stream, ks.dev_ptr(), dp, sp, self.kv_scale_page_bytes as u64)?;
        }
        if let Some(vs) = &self.v_scales {
            q4a::copy_qsa_page(stream, vs.dev_ptr(), dp, sp, self.kv_scale_page_bytes as u64)?;
        }
        if let Some(kp) = &self.k_pool_pages {
            q4a::copy_qsa_page(stream, kp.dev_ptr(), dp, sp, self.kpool_page_bytes as u64)?;
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.k_data.len()
            + self.v_data.len()
            + self.k_scales.as_ref().map_or(0, |b| b.len())
            + self.v_scales.as_ref().map_or(0, |b| b.len())
            + self.k_raw_ring.as_ref().map_or(0, |b| b.len())
            + self.k_pool_pages.as_ref().map_or(0, |b| b.len())
    }
}

/// Shared CoW-paged QSA KV pool across all trunk QSA layers + optional Layer-40 MTP QSA layer.
pub struct Qwen4PagedQsaPool {
    pub layers: Vec<Option<Qwen4PagedLayerBuffers>>,
    pub mtp_layer: Option<Qwen4PagedLayerBuffers>,
    pub kv_bits: Qwen4KvBits,
    pub total_pages: usize,
    pub max_slots: usize,
    pub max_pages_per_slot: usize,
    refcounts: Vec<u32>,
    free_pages: Vec<u32>,
    slot_pages: Vec<Vec<u32>>,
    slot_dirty: Vec<bool>,
    page_table_dev: Arc<CudaBuffer>,
    host_page_table: PinnedHostBuffer,
}

impl Qwen4PagedQsaPool {
    /// Allocates a unified paged QSA KV pool.
    ///
    /// When `mega_pool` is true (or `LOOPY_QWEN4_MEGA_POOL=1`), expands `total_pages` to consume
    /// all remaining GPU VRAM minus `reserve_bytes` headroom (up to 12M+ NF4 tokens on 96G PRO 6000!).
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        max_slots: usize,
        max_ctx: usize,
        kv_bits: Qwen4KvBits,
        mega_pool: bool,
        min_pages: usize,
        reserve_bytes: usize,
    ) -> Result<Self> {
        Self::alloc_with_mtp(
            device,
            cfg,
            max_slots,
            max_ctx,
            kv_bits,
            mega_pool,
            min_pages,
            reserve_bytes,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_with_mtp(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        max_slots: usize,
        max_ctx: usize,
        kv_bits: Qwen4KvBits,
        mega_pool: bool,
        min_pages: usize,
        reserve_bytes: usize,
        with_mtp: bool,
    ) -> Result<Self> {
        let max_slots = max_slots.max(1);
        let max_ctx = max_ctx.max(Q4A_PAGE_TOKENS);
        let max_pages_per_slot = max_ctx.div_ceil(Q4A_PAGE_TOKENS);

        let mtp_lcfg = if with_mtp && cfg.has_mtp() {
            cfg.layers.get(cfg.n_trunk_layers).filter(|l| !l.is_recurrent)
        } else {
            None
        };
        let n_qsa = cfg
            .layers
            .iter()
            .take(cfg.n_trunk_layers)
            .filter(|l| !l.is_recurrent)
            .count()
            + usize::from(mtp_lcfg.is_some());
        let has_idx = cfg
            .layers
            .iter()
            .take(cfg.n_trunk_layers)
            .any(|l| !l.is_recurrent && l.compress_ratio > 0);
        let bytes_per_page = n_qsa.max(1)
            * kv_bits.page_bytes_per_layer(cfg.n_kv_heads, cfg.head_dim, cfg.indexer_head_dim, has_idx);

        let total_vram = device.info().total_global_mem_bytes;
        let real_free_vram = loopy_cuda::inkling2_prefill::mem_info()
            .map(|(free_b, _)| free_b as usize)
            .unwrap_or_else(|_| total_vram.saturating_sub(device.allocated_bytes() as usize));
        let avail_vram = real_free_vram.saturating_sub(reserve_bytes);
        let max_fit_pages = (avail_vram / bytes_per_page.max(1)).max(1);

        let req_pages = min_pages.max(max_pages_per_slot);
        let total_pages = if mega_pool {
            max_fit_pages.max(1)
        } else {
            req_pages.min(max_fit_pages).max(1)
        };

        let mut layers = Vec::with_capacity(cfg.n_trunk_layers);
        for lcfg in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if lcfg.is_recurrent {
                layers.push(None);
            } else {
                layers.push(Some(Qwen4PagedLayerBuffers::alloc(
                    device,
                    cfg,
                    lcfg.compress_ratio,
                    kv_bits,
                    total_pages,
                    max_slots,
                )?));
            }
        }

        let mtp_layer = if let Some(mcfg) = mtp_lcfg {
            Some(Qwen4PagedLayerBuffers::alloc(
                device,
                cfg,
                mcfg.compress_ratio,
                kv_bits,
                total_pages,
                max_slots,
            )?)
        } else {
            None
        };

        let pt_elems = (max_slots * max_pages_per_slot).max(16);
        let page_table_dev = device.alloc_zeroed(pt_elems * 4, Some("q4a_page_table"))?;
        let host_page_table = PinnedHostBuffer::alloc(pt_elems * 4)?;
        let free_pages: Vec<u32> = (0..total_pages as u32).rev().collect();

        Ok(Self {
            layers,
            mtp_layer,
            kv_bits,
            total_pages,
            max_slots,
            max_pages_per_slot,
            refcounts: vec![0u32; total_pages],
            free_pages,
            slot_pages: vec![Vec::new(); max_slots],
            slot_dirty: vec![false; max_slots],
            page_table_dev,
            host_page_table,
        })
    }

    #[inline]
    pub fn page_table_ptr(&self) -> u64 {
        self.page_table_dev.dev_ptr()
    }

    #[inline]
    pub fn physical_kv_tokens(&self) -> usize {
        self.total_pages * Q4A_PAGE_TOKENS
    }

    #[inline]
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    #[inline]
    pub fn slot_page_ids(&self, slot: usize) -> &[u32] {
        &self.slot_pages[slot]
    }

    pub fn vram_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(Qwen4PagedLayerBuffers::vram_bytes)
            .sum::<usize>()
            + self.mtp_layer.as_ref().map_or(0, Qwen4PagedLayerBuffers::vram_bytes)
            + self.page_table_dev.len()
    }

    fn alloc_page(&mut self) -> Result<u32> {
        let pg = self.free_pages.pop().ok_or_else(|| {
            EngineError::InvalidArgument(format!(
                "Qwen4 paged KV pool exhausted (total_pages={}, physical_tokens={})",
                self.total_pages,
                self.physical_kv_tokens()
            ))
        })?;
        self.refcounts[pg as usize] = 1;
        Ok(pg)
    }

    pub fn inc_ref(&mut self, page: u32) {
        self.refcounts[page as usize] += 1;
    }

    pub fn dec_ref(&mut self, page: u32) {
        let rc = &mut self.refcounts[page as usize];
        debug_assert!(*rc > 0);
        *rc -= 1;
        if *rc == 0 {
            self.free_pages.push(page);
        }
    }

    /// Releases all physical pages currently bound to `slot`.
    pub fn release_slot(&mut self, slot: usize) {
        let pages = std::mem::take(&mut self.slot_pages[slot]);
        for pg in pages {
            self.dec_ref(pg);
        }
        self.slot_dirty[slot] = true;
    }

    /// Trims any tail physical pages of `slot` strictly beyond `new_len` tokens.
    pub fn trim_slot_to_len(&mut self, slot: usize, new_len: usize) {
        let keep_pages = new_len.div_ceil(Q4A_PAGE_TOKENS);
        while self.slot_pages[slot].len() > keep_pages {
            if let Some(pg) = self.slot_pages[slot].pop() {
                self.dec_ref(pg);
                self.slot_dirty[slot] = true;
            }
        }
    }

    /// Binds CoW-shared prefix pages `[0..pages.len()]` to an empty `slot`.
    pub fn bind_shared_pages(&mut self, slot: usize, pages: &[u32]) {
        self.release_slot(slot);
        self.slot_pages[slot].reserve(pages.len());
        for &pg in pages {
            self.inc_ref(pg);
            self.slot_pages[slot].push(pg);
        }
        self.slot_dirty[slot] = true;
    }

    /// Ensures `slot` owns writable pages covering `[0..needed_tokens)` (performing CoW copy if
    /// writing into a shared partial page at `write_start_pos`).
    pub fn ensure_slot_writable(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        write_start_pos: usize,
        needed_tokens: usize,
    ) -> Result<()> {
        let need_pages = needed_tokens.div_ceil(Q4A_PAGE_TOKENS);
        if need_pages > self.max_pages_per_slot {
            return Err(EngineError::InvalidArgument(format!(
                "sequence length {needed_tokens} exceeds max_ctx ({})",
                self.max_pages_per_slot * Q4A_PAGE_TOKENS
            )));
        }

        // If write_start_pos lands inside an existing shared page (refcount > 1), CoW-split it!
        let write_pg_idx = write_start_pos / Q4A_PAGE_TOKENS;
        if write_pg_idx < self.slot_pages[slot].len() {
            let old_pg = self.slot_pages[slot][write_pg_idx];
            if self.refcounts[old_pg as usize] > 1 {
                let new_pg = self.alloc_page()?;
                for layer in self.layers.iter().flatten() {
                    layer.copy_page_d2d(stream, new_pg, old_pg)?;
                }
                if let Some(ml) = &self.mtp_layer {
                    ml.copy_page_d2d(stream, new_pg, old_pg)?;
                }
                self.dec_ref(old_pg);
                self.slot_pages[slot][write_pg_idx] = new_pg;
                self.slot_dirty[slot] = true;
            }
        }

        // Allocate fresh exclusive pages for any new logical pages.
        while self.slot_pages[slot].len() < need_pages {
            let pg = self.alloc_page()?;
            self.slot_pages[slot].push(pg);
            self.slot_dirty[slot] = true;
        }
        Ok(())
    }

    /// Uploads any modified slot page tables asynchronously to device memory.
    pub fn sync_page_table_async(&mut self, stream: &CudaStream) -> Result<()> {
        let mut any_dirty = false;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_page_table.raw_mut_ptr() as *mut u32,
                self.max_slots * self.max_pages_per_slot,
            )
        };
        for slot in 0..self.max_slots {
            if !self.slot_dirty[slot] {
                continue;
            }
            any_dirty = true;
            let row = &mut dst[slot * self.max_pages_per_slot..(slot + 1) * self.max_pages_per_slot];
            let pages = &self.slot_pages[slot];
            row[..pages.len()].copy_from_slice(pages);
            self.slot_dirty[slot] = false;
        }
        if any_dirty {
            self.page_table_dev.upload_from_pinned_async(
                stream,
                &self.host_page_table,
                self.max_slots * self.max_pages_per_slot * 4,
            )?;
        }
        Ok(())
    }
}

/// Snapshot of a cached Qwen4 prefix (CoW QSA page IDs + compact 16-tok k_raw tail + GDN/PLE state).
/// Supports BOTH pure-text and multimodal content-hashed prefixes (`tokens` holds virtual content-hash
/// keys for collision-free matching; `real_tokens` holds actual PLE-mapped token IDs; `mrope_delta`
/// preserves exact 3D Interleaved M-RoPE offset for all post-vision tokens).
pub struct Qwen4PrefixSnapshot {
    pub tokens: Vec<u32>,
    pub real_tokens: Vec<u32>,
    pub mrope_delta: i32,
    pub qsa_pages: Vec<u32>,
    /// Compact 16-tok k_raw ring tail for each QSA layer (only 80 KiB total!).
    pub k_raw_rings: Vec<Vec<u8>>,
    /// 30 GDN layers conv_state + ssm_state (stored in host RAM; 63 MiB FP32 or 33 MiB BF16).
    pub gdn_convs: Vec<Vec<u8>>,
    pub gdn_ssms: Vec<Vec<u8>>,
    /// 1 PLE layer conv_state (~128 KiB).
    pub ple_convs: Vec<Vec<u8>>,
}

/// LRU Prefix Cache for Qwen4-35B-A3B: matches exact system-prompt / multi-turn prefixes,
/// sharing 10-layer QSA pages via CoW (0 bytes copied!) and restoring 30-layer GDN state in <1.5 ms!
pub struct Qwen4PrefixCache {
    max_entries: usize,
    entries: VecDeque<Qwen4PrefixSnapshot>,
    pub hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
}

impl Qwen4PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: VecDeque::with_capacity(max_entries),
            hits: 0,
            misses: 0,
            saved_prefill_tokens: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0
    }

    /// Finds the longest cached exact prefix strictly shorter than `prompt` (leaving >= 1 token).
    pub fn find_longest_match(&mut self, prompt: &[u32]) -> Option<usize> {
        self.find_longest_match_up_to(prompt, prompt.len())
    }

    pub fn find_longest_match_up_to(
        &mut self,
        prompt: &[u32],
        max_prefix_len: usize,
    ) -> Option<usize> {
        if self.max_entries == 0 || prompt.len() < 32 {
            return None;
        }
        let mut best_idx = None;
        let mut best_len = 0usize;
        for (i, entry) in self.entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n <= max_prefix_len && n < prompt.len() && n > best_len && prompt[..n] == entry.tokens[..] {
                best_len = n;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            // Move to back (MRU).
            if let Some(item) = self.entries.remove(idx) {
                self.entries.push_back(item);
                return Some(self.entries.len() - 1);
            }
        }
        None
    }

    pub fn get(&self, idx: usize) -> Option<&Qwen4PrefixSnapshot> {
        self.entries.get(idx)
    }

    pub fn has_exact(&self, prefix: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == prefix)
    }

    /// Inserts a snapshot, incrementing QSA page refcounts and evicting LRU if at capacity.
    pub fn insert(&mut self, pool: &mut Qwen4PagedQsaPool, snap: Qwen4PrefixSnapshot) {
        if self.max_entries == 0 {
            return;
        }
        if self.has_exact(&snap.tokens) {
            return;
        }
        while self.entries.len() >= self.max_entries {
            if let Some(old) = self.entries.pop_front() {
                for pg in old.qsa_pages {
                    pool.dec_ref(pg);
                }
            }
        }
        for &pg in &snap.qsa_pages {
            pool.inc_ref(pg);
        }
        self.entries.push_back(snap);
    }

    pub fn clear(&mut self, pool: &mut Qwen4PagedQsaPool) {
        while let Some(old) = self.entries.pop_front() {
            for pg in old.qsa_pages {
                pool.dec_ref(pg);
            }
        }
    }
}
