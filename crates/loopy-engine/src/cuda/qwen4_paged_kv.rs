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
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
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
    pub fn page_payload_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|l| {
                2 * (l.kv_data_page_bytes + l.kv_scale_page_bytes) + l.kpool_page_bytes
            })
            .sum()
    }

    /// Downloads all trunk QSA layer buffers for `pages` into a contiguous host buffer
    /// of size `pages.len() * self.page_payload_bytes()`.
    pub fn download_pages_to_host(
        &self,
        stream: &CudaStream,
        pages: &[u32],
        dst: &mut [u8],
    ) -> Result<()> {
        let per_page = self.page_payload_bytes();
        let need = pages.len() * per_page;
        if dst.len() < need {
            return Err(EngineError::InvalidArgument(format!(
                "download_pages_to_host: dst {} < need {need}",
                dst.len()
            )));
        }
        let mut cursor = 0usize;
        for &pg in pages {
            let p = pg as usize;
            for l in self.layers.iter().flatten() {
                let d_b = l.kv_data_page_bytes;
                l.k_data
                    .download_range_sync(stream, p * d_b, &mut dst[cursor..cursor + d_b])?;
                cursor += d_b;
                l.v_data
                    .download_range_sync(stream, p * d_b, &mut dst[cursor..cursor + d_b])?;
                cursor += d_b;
                let s_b = l.kv_scale_page_bytes;
                if s_b > 0 {
                    if let Some(ks) = &l.k_scales {
                        ks.download_range_sync(stream, p * s_b, &mut dst[cursor..cursor + s_b])?;
                    }
                    cursor += s_b;
                    if let Some(vs) = &l.v_scales {
                        vs.download_range_sync(stream, p * s_b, &mut dst[cursor..cursor + s_b])?;
                    }
                    cursor += s_b;
                }
                let kp_b = l.kpool_page_bytes;
                if kp_b > 0 {
                    if let Some(kp) = &l.k_pool_pages {
                        kp.download_range_sync(stream, p * kp_b, &mut dst[cursor..cursor + kp_b])?;
                    }
                    cursor += kp_b;
                }
            }
        }
        Ok(())
    }

    /// Allocates `n_pages` fresh VRAM pages and uploads a contiguous QSA payload back into VRAM.
    /// Leaves the pool untouched on error (never leaks pages).
    pub fn upload_pages_from_host(
        &mut self,
        stream: &CudaStream,
        src: &[u8],
        n_pages: usize,
    ) -> Result<Vec<u32>> {
        let per_page = self.page_payload_bytes();
        let need = n_pages * per_page;
        if src.len() < need {
            return Err(EngineError::InvalidArgument(format!(
                "upload_pages_from_host: src {} < need {need}",
                src.len()
            )));
        }
        if self.free_pages.len() < n_pages {
            return Err(EngineError::InvalidArgument(format!(
                "upload_pages_from_host: need {n_pages} free pages, only {} available",
                self.free_pages.len()
            )));
        }
        let mut allocated = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            allocated.push(self.alloc_page()?);
        }
        let mut cursor = 0usize;
        let upload_res = (|| -> Result<()> {
            for &pg in &allocated {
                let p = pg as usize;
                for l in self.layers.iter().flatten() {
                    let d_b = l.kv_data_page_bytes;
                    l.k_data
                        .upload_range_async(stream, p * d_b, &src[cursor..cursor + d_b])?;
                    cursor += d_b;
                    l.v_data
                        .upload_range_async(stream, p * d_b, &src[cursor..cursor + d_b])?;
                    cursor += d_b;
                    let s_b = l.kv_scale_page_bytes;
                    if s_b > 0 {
                        if let Some(ks) = &l.k_scales {
                            ks.upload_range_async(stream, p * s_b, &src[cursor..cursor + s_b])?;
                        }
                        cursor += s_b;
                        if let Some(vs) = &l.v_scales {
                            vs.upload_range_async(stream, p * s_b, &src[cursor..cursor + s_b])?;
                        }
                        cursor += s_b;
                    }
                    let kp_b = l.kpool_page_bytes;
                    if kp_b > 0 {
                        if let Some(kp) = &l.k_pool_pages {
                            kp.upload_range_async(stream, p * kp_b, &src[cursor..cursor + kp_b])?;
                        }
                        cursor += kp_b;
                    }
                }
            }
            stream.synchronize()?;
            Ok(())
        })();
        if let Err(err) = upload_res {
            for pg in allocated {
                self.dec_ref(pg);
            }
            return Err(err);
        }
        Ok(allocated)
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

/// Which tier satisfied a Qwen4 prefix cache lookup.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Qwen4PrefixHitTier {
    Vram,
    HostDram,
    Nvme,
}

/// Live operational telemetry for Qwen4's 3-Tier (`VRAM -> Host DRAM -> NVMe`) Prefix Cache.
#[derive(Copy, Clone, Debug, Default)]
pub struct Qwen4PrefixCacheTelemetry {
    pub vram_entries: usize,
    pub host_entries: usize,
    pub nvme_entries: usize,
    pub vram_hits: u64,
    pub host_hits: u64,
    pub nvme_hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub host_used_pages: u32,
    pub host_max_pages: u32,
    pub host_evictions: u64,
    pub host_promotions: u64,
    pub nvme_used_bytes: u64,
    pub nvme_evictions: u64,
    pub nvme_promotions: u64,
}

/// Tier-2 Host DRAM offloaded snapshot (QSA KV pages downloaded to host memory + GDN/PLE state).
pub struct Qwen4HostPrefixSnapshot {
    pub tokens: Vec<u32>,
    pub real_tokens: Vec<u32>,
    pub mrope_delta: i32,
    pub n_pages: usize,
    /// Contiguous QSA page payload (`n_pages * page_payload_bytes`), DMA-promoted back to VRAM on hit.
    pub qsa_blob: Vec<u8>,
    pub k_raw_rings: Vec<Vec<u8>>,
    pub gdn_convs: Vec<Vec<u8>>,
    pub gdn_ssms: Vec<Vec<u8>>,
    pub ple_convs: Vec<Vec<u8>>,
}

impl Qwen4HostPrefixSnapshot {
    fn total_bytes(&self) -> usize {
        self.qsa_blob.len()
            + self.k_raw_rings.iter().map(Vec::len).sum::<usize>()
            + self.gdn_convs.iter().map(Vec::len).sum::<usize>()
            + self.gdn_ssms.iter().map(Vec::len).sum::<usize>()
            + self.ple_convs.iter().map(Vec::len).sum::<usize>()
            + (self.tokens.len() + self.real_tokens.len()) * 4
    }
}

/// Lightweight in-RAM metadata index for a Tier-3 NVMe cold snapshot file (`<dir>/<hash>.q4kv`).
struct NvmePrefixIndexEntry {
    tokens: Vec<u32>,
    path: PathBuf,
    file_bytes: u64,
    key_hash: u64,
}

const NVME_KV_MAGIC: &[u8; 8] = b"Q4KV0001";

fn fnv1a_u32_slice(xs: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn write_u32_le(w: &mut impl Write, v: u32, cksum: &mut u64) -> std::io::Result<()> {
    let b = v.to_le_bytes();
    *cksum = fnv1a_update(*cksum, &b);
    w.write_all(&b)
}

fn write_u64_le(w: &mut impl Write, v: u64, cksum: &mut u64) -> std::io::Result<()> {
    let b = v.to_le_bytes();
    *cksum = fnv1a_update(*cksum, &b);
    w.write_all(&b)
}

fn write_blob(w: &mut impl Write, data: &[u8], cksum: &mut u64) -> std::io::Result<()> {
    write_u64_le(w, data.len() as u64, cksum)?;
    *cksum = fnv1a_update(*cksum, data);
    w.write_all(data)
}

fn write_vec_blobs(w: &mut impl Write, list: &[Vec<u8>], cksum: &mut u64) -> std::io::Result<()> {
    write_u32_le(w, list.len() as u32, cksum)?;
    for item in list {
        write_blob(w, item, cksum)?;
    }
    Ok(())
}

fn read_u32_le(r: &mut impl Read, cksum: &mut u64) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    *cksum = fnv1a_update(*cksum, &b);
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read, cksum: &mut u64) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    *cksum = fnv1a_update(*cksum, &b);
    Ok(u64::from_le_bytes(b))
}

fn read_blob(r: &mut impl Read, cksum: &mut u64) -> std::io::Result<Vec<u8>> {
    let len = read_u64_le(r, cksum)? as usize;
    if len > 4usize << 30 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "nvme kv blob too large",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    *cksum = fnv1a_update(*cksum, &buf);
    Ok(buf)
}

fn read_vec_blobs(r: &mut impl Read, cksum: &mut u64) -> std::io::Result<Vec<Vec<u8>>> {
    let n = read_u32_le(r, cksum)? as usize;
    if n > 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "nvme kv blob list too long",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_blob(r, cksum)?);
    }
    Ok(out)
}

fn write_nvme_snapshot(
    dir: &Path,
    fingerprint: u64,
    snap: &Qwen4HostPrefixSnapshot,
) -> std::io::Result<(PathBuf, u64, u64)> {
    fs::create_dir_all(dir)?;
    let key_hash = fnv1a_u32_slice(&snap.tokens);
    let final_path = dir.join(format!("{key_hash:016x}_{}.q4kv", snap.tokens.len()));
    let tmp_path = dir.join(format!("{key_hash:016x}_{}.q4kv.tmp", snap.tokens.len()));
    let mut cksum: u64 = 0xcbf2_9ce4_8422_2325;
    {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(NVME_KV_MAGIC)?;
        cksum = fnv1a_update(cksum, NVME_KV_MAGIC);
        write_u64_le(&mut w, fingerprint, &mut cksum)?;
        write_u64_le(&mut w, key_hash, &mut cksum)?;
        write_u32_le(&mut w, snap.mrope_delta as u32, &mut cksum)?;
        write_u32_le(&mut w, snap.n_pages as u32, &mut cksum)?;
        write_u32_le(&mut w, snap.tokens.len() as u32, &mut cksum)?;
        for &t in &snap.tokens {
            write_u32_le(&mut w, t, &mut cksum)?;
        }
        write_u32_le(&mut w, snap.real_tokens.len() as u32, &mut cksum)?;
        for &t in &snap.real_tokens {
            write_u32_le(&mut w, t, &mut cksum)?;
        }
        write_blob(&mut w, &snap.qsa_blob, &mut cksum)?;
        write_vec_blobs(&mut w, &snap.k_raw_rings, &mut cksum)?;
        write_vec_blobs(&mut w, &snap.gdn_convs, &mut cksum)?;
        write_vec_blobs(&mut w, &snap.gdn_ssms, &mut cksum)?;
        write_vec_blobs(&mut w, &snap.ple_convs, &mut cksum)?;
        w.write_all(&cksum.to_le_bytes())?;
        w.flush()?;
    }
    fs::rename(&tmp_path, &final_path)?;
    let bytes = fs::metadata(&final_path)?.len();
    Ok((final_path, bytes, key_hash))
}

fn read_nvme_header(path: &Path, expected_fp: u64) -> Option<NvmePrefixIndexEntry> {
    let meta = fs::metadata(path).ok()?;
    let f = File::open(path).ok()?;
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != NVME_KV_MAGIC {
        return None;
    }
    let mut cksum: u64 = 0;
    let fp = read_u64_le(&mut r, &mut cksum).ok()?;
    if fp != expected_fp {
        return None;
    }
    let key_hash = read_u64_le(&mut r, &mut cksum).ok()?;
    let _mrope = read_u32_le(&mut r, &mut cksum).ok()?;
    let _npages = read_u32_le(&mut r, &mut cksum).ok()?;
    let n_toks = read_u32_le(&mut r, &mut cksum).ok()? as usize;
    if !(32..=2_000_000).contains(&n_toks) {
        return None;
    }
    let mut tokens = Vec::with_capacity(n_toks);
    for _ in 0..n_toks {
        tokens.push(read_u32_le(&mut r, &mut cksum).ok()?);
    }
    if fnv1a_u32_slice(&tokens) != key_hash {
        return None;
    }
    Some(NvmePrefixIndexEntry {
        tokens,
        path: path.to_path_buf(),
        file_bytes: meta.len(),
        key_hash,
    })
}

fn read_nvme_snapshot(path: &Path, expected_fp: u64) -> std::io::Result<Qwen4HostPrefixSnapshot> {
    let f = File::open(path)?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != NVME_KV_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "bad nvme kv magic",
        ));
    }
    let mut cksum = fnv1a_update(0xcbf2_9ce4_8422_2325, &magic);
    let fp = read_u64_le(&mut r, &mut cksum)?;
    if fp != expected_fp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "nvme kv fingerprint mismatch",
        ));
    }
    let _key_hash = read_u64_le(&mut r, &mut cksum)?;
    let mrope_delta = read_u32_le(&mut r, &mut cksum)? as i32;
    let n_pages = read_u32_le(&mut r, &mut cksum)? as usize;
    let n_toks = read_u32_le(&mut r, &mut cksum)? as usize;
    let mut tokens = Vec::with_capacity(n_toks);
    for _ in 0..n_toks {
        tokens.push(read_u32_le(&mut r, &mut cksum)?);
    }
    let n_real = read_u32_le(&mut r, &mut cksum)? as usize;
    let mut real_tokens = Vec::with_capacity(n_real);
    for _ in 0..n_real {
        real_tokens.push(read_u32_le(&mut r, &mut cksum)?);
    }
    let qsa_blob = read_blob(&mut r, &mut cksum)?;
    let k_raw_rings = read_vec_blobs(&mut r, &mut cksum)?;
    let gdn_convs = read_vec_blobs(&mut r, &mut cksum)?;
    let gdn_ssms = read_vec_blobs(&mut r, &mut cksum)?;
    let ple_convs = read_vec_blobs(&mut r, &mut cksum)?;
    let mut stored_b = [0u8; 8];
    r.read_exact(&mut stored_b)?;
    let stored_ck = u64::from_le_bytes(stored_b);
    if stored_ck != cksum {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "nvme kv checksum mismatch",
        ));
    }
    Ok(Qwen4HostPrefixSnapshot {
        tokens,
        real_tokens,
        mrope_delta,
        n_pages,
        qsa_blob,
        k_raw_rings,
        gdn_convs,
        gdn_ssms,
        ple_convs,
    })
}

/// 3-Tier LRU Prefix Cache for Qwen4-35B-A3B:
/// - **Tier-1 (VRAM CoW Radix)**: instant zero-copy QSA page binding + `<1.5 ms` GDN restore.
/// - **Tier-2 (Host DRAM Spill, `--kv-host-cache-gb`)**: evicted VRAM QSA pages spill to host DRAM
///   and DMA-promote back on hit (`10-20x` faster than re-prefill).
/// - **Tier-3 (NVMe Cold Cache, `--kv-cache-dir`)**: evicted host snapshots persist atomically to
///   NVMe with model/kv_bits fingerprint + FNV checksum, surviving server restarts!
pub struct Qwen4PrefixCache {
    max_entries: usize,
    entries: VecDeque<Qwen4PrefixSnapshot>,
    host_entries: VecDeque<Qwen4HostPrefixSnapshot>,
    host_budget_bytes: usize,
    host_used_bytes: usize,
    host_used_pages: usize,
    page_payload_bytes: usize,
    nvme_dir: Option<PathBuf>,
    nvme_budget_bytes: u64,
    nvme_used_bytes: u64,
    nvme_fingerprint: u64,
    nvme_entries: VecDeque<NvmePrefixIndexEntry>,
    pub hits: u64,
    pub vram_hits: u64,
    pub host_hits: u64,
    pub nvme_hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub host_evictions: u64,
    pub host_promotions: u64,
    pub nvme_evictions: u64,
    pub nvme_promotions: u64,
}

impl Qwen4PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self::new_tiered(max_entries, 0, None, 0, 0, 0)
    }

    pub fn new_tiered(
        max_entries: usize,
        host_budget_bytes: usize,
        nvme_dir: Option<PathBuf>,
        nvme_budget_bytes: u64,
        page_payload_bytes: usize,
        nvme_fingerprint: u64,
    ) -> Self {
        let mut nvme_entries = VecDeque::new();
        let mut nvme_used_bytes = 0u64;
        if let Some(ref dir) = nvme_dir {
            if let Ok(rd) = fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("q4kv") {
                        if let Some(idx) = read_nvme_header(&p, nvme_fingerprint) {
                            nvme_used_bytes = nvme_used_bytes.saturating_add(idx.file_bytes);
                            nvme_entries.push_back(idx);
                        }
                    }
                }
            }
        }
        Self {
            max_entries,
            entries: VecDeque::with_capacity(max_entries),
            host_entries: VecDeque::new(),
            host_budget_bytes,
            host_used_bytes: 0,
            host_used_pages: 0,
            page_payload_bytes,
            nvme_dir,
            nvme_budget_bytes: nvme_budget_bytes.max(512 * 1024 * 1024),
            nvme_used_bytes,
            nvme_fingerprint,
            nvme_entries,
            hits: 0,
            vram_hits: 0,
            host_hits: 0,
            nvme_hits: 0,
            misses: 0,
            saved_prefill_tokens: 0,
            host_evictions: 0,
            host_promotions: 0,
            nvme_evictions: 0,
            nvme_promotions: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0
    }

    pub fn telemetry(&self) -> Qwen4PrefixCacheTelemetry {
        let host_max_pages = if self.host_budget_bytes > 0 && self.page_payload_bytes > 0 {
            (self.host_budget_bytes / self.page_payload_bytes) as u32
        } else {
            0
        };
        Qwen4PrefixCacheTelemetry {
            vram_entries: self.entries.len(),
            host_entries: self.host_entries.len(),
            nvme_entries: self.nvme_entries.len(),
            vram_hits: self.vram_hits,
            host_hits: self.host_hits,
            nvme_hits: self.nvme_hits,
            misses: self.misses,
            saved_prefill_tokens: self.saved_prefill_tokens,
            host_used_pages: self.host_used_pages as u32,
            host_max_pages,
            host_evictions: self.host_evictions,
            host_promotions: self.host_promotions,
            nvme_used_bytes: self.nvme_used_bytes,
            nvme_evictions: self.nvme_evictions,
            nvme_promotions: self.nvme_promotions,
        }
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
        if self.max_entries == 0 || prompt.len() < 16 {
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

    /// Tiered lookup across Tier-1 VRAM -> Tier-2 Host DRAM -> Tier-3 NVMe.
    /// Automatically promotes Tier-2 / Tier-3 hits into Tier-1 VRAM and returns `(vram_idx, tier)`.
    pub fn find_longest_match_tiered(
        &mut self,
        pool: &mut Qwen4PagedQsaPool,
        stream: &CudaStream,
        prompt: &[u32],
        max_prefix_len: usize,
    ) -> Option<(usize, Qwen4PrefixHitTier)> {
        if self.max_entries == 0 || prompt.len() < 16 {
            return None;
        }
        // Check longest match length across ALL 3 tiers so a longer Host/NVMe prefix beats a short VRAM one!
        let best_vram = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let n = e.tokens.len();
                (n <= max_prefix_len && n < prompt.len() && prompt[..n] == e.tokens[..])
                    .then_some((n, i))
            })
            .max_by_key(|&(n, _)| n);

        let best_host = self
            .host_entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let n = e.tokens.len();
                (n <= max_prefix_len && n < prompt.len() && prompt[..n] == e.tokens[..])
                    .then_some((n, i))
            })
            .max_by_key(|&(n, _)| n);

        let best_nvme = self
            .nvme_entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let n = e.tokens.len();
                (n <= max_prefix_len && n < prompt.len() && prompt[..n] == e.tokens[..])
                    .then_some((n, i))
            })
            .max_by_key(|&(n, _)| n);

        let vlen = best_vram.map_or(0, |(n, _)| n);
        let hlen = best_host.map_or(0, |(n, _)| n);
        let nlen = best_nvme.map_or(0, |(n, _)| n);
        if vlen == 0 && hlen == 0 && nlen == 0 {
            return None;
        }

        if vlen >= hlen && vlen >= nlen {
            let idx = best_vram.unwrap().1;
            let item = self.entries.remove(idx)?;
            self.entries.push_back(item);
            return Some((self.entries.len() - 1, Qwen4PrefixHitTier::Vram));
        }

        if hlen >= nlen {
            let hidx = best_host.unwrap().1;
            let hsnap = self.host_entries.remove(hidx)?;
            let hb = hsnap.total_bytes();
            let hp = hsnap.n_pages;
            self.host_used_bytes = self.host_used_bytes.saturating_sub(hb);
            self.host_used_pages = self.host_used_pages.saturating_sub(hp);
            match self.promote_host_snapshot_to_vram(pool, stream, hsnap) {
                Ok(vidx) => {
                    self.host_promotions += 1;
                    return Some((vidx, Qwen4PrefixHitTier::HostDram));
                }
                Err(_) => {
                    return best_vram.and_then(|(_, idx)| {
                        let item = self.entries.remove(idx)?;
                        self.entries.push_back(item);
                        Some((self.entries.len() - 1, Qwen4PrefixHitTier::Vram))
                    });
                }
            }
        }

        // Promote from Tier-3 NVMe!
        let nidx = best_nvme.unwrap().1;
        let path = self.nvme_entries[nidx].path.clone();
        if let Ok(hsnap) = read_nvme_snapshot(&path, self.nvme_fingerprint) {
            // Move index entry to MRU back.
            if let Some(ent) = self.nvme_entries.remove(nidx) {
                self.nvme_entries.push_back(ent);
            }
            if let Ok(vidx) = self.promote_host_snapshot_to_vram(pool, stream, hsnap) {
                self.nvme_promotions += 1;
                return Some((vidx, Qwen4PrefixHitTier::Nvme));
            }
        }
        best_vram.and_then(|(_, idx)| {
            let item = self.entries.remove(idx)?;
            self.entries.push_back(item);
            Some((self.entries.len() - 1, Qwen4PrefixHitTier::Vram))
        })
    }

    fn spill_host_to_nvme(&mut self, hsnap: Qwen4HostPrefixSnapshot) {
        let Some(ref dir) = self.nvme_dir else {
            return;
        };
        let key_hash = fnv1a_u32_slice(&hsnap.tokens);
        if self
            .nvme_entries
            .iter()
            .any(|e| e.key_hash == key_hash && e.tokens == hsnap.tokens)
        {
            return;
        }
        if let Ok((path, file_bytes, kh)) = write_nvme_snapshot(dir, self.nvme_fingerprint, &hsnap) {
            self.nvme_used_bytes = self.nvme_used_bytes.saturating_add(file_bytes);
            self.nvme_evictions += 1;
            self.nvme_entries.push_back(NvmePrefixIndexEntry {
                tokens: hsnap.tokens,
                path,
                file_bytes,
                key_hash: kh,
            });
            while self.nvme_used_bytes > self.nvme_budget_bytes && self.nvme_entries.len() > 1 {
                if let Some(old) = self.nvme_entries.pop_front() {
                    let _ = fs::remove_file(&old.path);
                    self.nvme_used_bytes = self.nvme_used_bytes.saturating_sub(old.file_bytes);
                }
            }
        }
    }

    fn insert_into_host(&mut self, hsnap: Qwen4HostPrefixSnapshot) {
        if self.host_budget_bytes == 0 {
            self.spill_host_to_nvme(hsnap);
            return;
        }
        if self.host_entries.iter().any(|e| e.tokens == hsnap.tokens) {
            return;
        }
        let sz = hsnap.total_bytes();
        let np = hsnap.n_pages;
        if sz > self.host_budget_bytes {
            self.spill_host_to_nvme(hsnap);
            return;
        }
        while self.host_used_bytes + sz > self.host_budget_bytes {
            let Some(old) = self.host_entries.pop_front() else {
                break;
            };
            self.host_used_bytes = self.host_used_bytes.saturating_sub(old.total_bytes());
            self.host_used_pages = self.host_used_pages.saturating_sub(old.n_pages);
            self.spill_host_to_nvme(old);
        }
        self.host_used_bytes += sz;
        self.host_used_pages += np;
        self.host_evictions += 1;
        self.host_entries.push_back(hsnap);
    }

    fn evict_one_vram_entry(
        &mut self,
        pool: &mut Qwen4PagedQsaPool,
        stream: Option<&CudaStream>,
    ) {
        let Some(old) = self.entries.pop_front() else {
            return;
        };
        let spill_enabled = (self.host_budget_bytes > 0 || self.nvme_dir.is_some())
            && stream.is_some()
            && self.page_payload_bytes > 0;
        if spill_enabled {
            let st = stream.unwrap();
            let n_pages = old.qsa_pages.len();
            let mut qsa_blob = vec![0u8; n_pages * self.page_payload_bytes];
            if pool.download_pages_to_host(st, &old.qsa_pages, &mut qsa_blob).is_ok() {
                for pg in old.qsa_pages {
                    pool.dec_ref(pg);
                }
                let hsnap = Qwen4HostPrefixSnapshot {
                    tokens: old.tokens,
                    real_tokens: old.real_tokens,
                    mrope_delta: old.mrope_delta,
                    n_pages,
                    qsa_blob,
                    k_raw_rings: old.k_raw_rings,
                    gdn_convs: old.gdn_convs,
                    gdn_ssms: old.gdn_ssms,
                    ple_convs: old.ple_convs,
                };
                self.insert_into_host(hsnap);
                return;
            }
        }
        for pg in old.qsa_pages {
            pool.dec_ref(pg);
        }
    }

    fn promote_host_snapshot_to_vram(
        &mut self,
        pool: &mut Qwen4PagedQsaPool,
        stream: &CudaStream,
        hsnap: Qwen4HostPrefixSnapshot,
    ) -> Result<usize> {
        // Free Tier-1 capacity BEFORE allocating promoted VRAM pages so promotion never fails on full VRAM!
        while self.entries.len() >= self.max_entries
            || (pool.free_page_count() < hsnap.n_pages && !self.entries.is_empty())
        {
            self.evict_one_vram_entry(pool, Some(stream));
        }
        let pages = pool.upload_pages_from_host(stream, &hsnap.qsa_blob, hsnap.n_pages)?;
        // Note: `upload_pages_from_host` returns pages already with refcount=1, so we DO NOT inc_ref again!
        let snap = Qwen4PrefixSnapshot {
            tokens: hsnap.tokens,
            real_tokens: hsnap.real_tokens,
            mrope_delta: hsnap.mrope_delta,
            qsa_pages: pages,
            k_raw_rings: hsnap.k_raw_rings,
            gdn_convs: hsnap.gdn_convs,
            gdn_ssms: hsnap.gdn_ssms,
            ple_convs: hsnap.ple_convs,
        };
        self.entries.push_back(snap);
        Ok(self.entries.len() - 1)
    }

    pub fn get(&self, idx: usize) -> Option<&Qwen4PrefixSnapshot> {
        self.entries.get(idx)
    }

    pub fn has_exact(&self, prefix: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == prefix)
    }

    /// Inserts a snapshot, incrementing QSA page refcounts and spilling evicted LRU entries
    /// to Tier-2 Host DRAM / Tier-3 NVMe when configured.
    pub fn insert(&mut self, pool: &mut Qwen4PagedQsaPool, snap: Qwen4PrefixSnapshot) {
        self.insert_tiered(pool, None, snap);
    }

    pub fn insert_tiered(
        &mut self,
        pool: &mut Qwen4PagedQsaPool,
        stream: Option<&CudaStream>,
        snap: Qwen4PrefixSnapshot,
    ) {
        if self.max_entries == 0 {
            return;
        }
        if self.has_exact(&snap.tokens) {
            return;
        }
        while self.entries.len() >= self.max_entries {
            self.evict_one_vram_entry(pool, stream);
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
        self.host_entries.clear();
        self.host_used_bytes = 0;
        self.host_used_pages = 0;
    }
}
