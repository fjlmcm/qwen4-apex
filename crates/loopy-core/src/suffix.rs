const EMPTY_HEAD: u32 = u32::MAX;
const NUM_BUCKETS: usize = 65_536;
const MAX_PROBES: usize = 16;

#[derive(Copy, Clone, Debug)]
pub struct SuffixDrafterConfig {
    pub max_draft_len: usize,
    pub min_match_len: usize,
    pub max_match_len: usize,
    pub max_history: usize,
}

impl Default for SuffixDrafterConfig {
    fn default() -> Self {
        Self {
            max_draft_len: 5,
            min_match_len: 2,
            max_match_len: 4,
            max_history: 16_384,
        }
    }
}

/// Zero-allocation prompt/output n-gram suffix drafter with adaptive acceptance cutoff.
pub struct SuffixDrafter {
    cfg: SuffixDrafterConfig,
    history: Vec<u32>,
    /// Linked list heads per hash bucket (`NUM_BUCKETS`), storing index into `history`.
    buckets: Vec<u32>,
    /// Previous occurrence index per position in `history` for each n-gram order (`2..=max_match_len`).
    /// Flat layout: `prev[order_idx * max_history + pos]`.
    prev: Vec<u32>,
    n_orders: usize,
    ema_accept: f32,
    consec_zero_accepts: u32,
    cooldown_steps: u32,
    current_limit: usize,
}

impl SuffixDrafter {
    pub fn new(cfg: SuffixDrafterConfig) -> Self {
        let min_n = cfg.min_match_len.max(1);
        let max_n = cfg.max_match_len.max(min_n);
        let n_orders = max_n - min_n + 1;
        let cfg = SuffixDrafterConfig {
            min_match_len: min_n,
            max_match_len: max_n,
            ..cfg
        };
        Self {
            cfg,
            history: Vec::with_capacity(cfg.max_history),
            buckets: vec![EMPTY_HEAD; NUM_BUCKETS],
            prev: vec![EMPTY_HEAD; n_orders * cfg.max_history],
            n_orders,
            ema_accept: 0.5,
            consec_zero_accepts: 0,
            cooldown_steps: 0,
            current_limit: cfg.max_draft_len,
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.buckets.fill(EMPTY_HEAD);
        self.ema_accept = 0.5;
        self.consec_zero_accepts = 0;
        self.cooldown_steps = 0;
        self.current_limit = self.cfg.max_draft_len;
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn current_draft_limit(&self) -> usize {
        self.current_limit
    }

    pub fn ema_acceptance(&self) -> f32 {
        self.ema_accept
    }

    /// Rolls back the history cursor (used when speculative tokens were pushed optimistically).
    /// Note: does not re-index overwritten bucket links; preferred usage is pushing only accepted tokens.
    pub fn truncate_history(&mut self, len: usize) {
        if len < self.history.len() {
            self.history.truncate(len);
        }
    }

    #[inline]
    fn hash_ngram(slice: &[u32], order_idx: usize) -> usize {
        let mut h: u64 = 0x517C_C1B7_2722_0A95 ^ (order_idx as u64);
        for &tok in slice {
            h ^= tok as u64;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 27;
        }
        (h as usize) & (NUM_BUCKETS - 1)
    }

    /// Pushes one accepted token into history without allocating on the heap.
    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        let pos = self.history.len();
        if pos >= self.cfg.max_history {
            return;
        }
        self.history.push(tok);
        let new_len = pos + 1;

        for order_idx in 0..self.n_orders {
            let n = self.cfg.min_match_len + order_idx;
            if new_len >= n {
                let b = Self::hash_ngram(&self.history[new_len - n..new_len], order_idx);
                let prev_slot = order_idx * self.cfg.max_history + pos;
                self.prev[prev_slot] = self.buckets[b];
                self.buckets[b] = pos as u32;
            }
        }
    }

    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push_token(t);
        }
    }

    /// Returns true if a high-confidence (`>= 3`-gram or longest configured) suffix match exists.
    pub fn has_high_confidence_match(&self) -> bool {
        if self.cooldown_steps > 0 || self.current_limit == 0 {
            return false;
        }
        let min_high = self.cfg.min_match_len.max(3).min(self.cfg.max_match_len);
        self.find_match_end(min_high, self.cfg.max_match_len).is_some()
    }

    fn find_match_end(&self, min_n: usize, max_n: usize) -> Option<usize> {
        let len = self.history.len();
        if len <= min_n {
            return None;
        }
        for n in (min_n..=max_n).rev() {
            if len <= n {
                continue;
            }
            let order_idx = n - self.cfg.min_match_len;
            let suffix = &self.history[len - n..len];
            let bucket = Self::hash_ngram(suffix, order_idx);
            let mut cur = self.buckets[bucket];
            let mut probes = 0usize;

            while cur != EMPTY_HEAD && probes < MAX_PROBES {
                probes += 1;
                let end_pos = cur as usize;
                // Must be strictly earlier than the current end so >= 1 continuation token exists.
                if end_pos + 1 < len && end_pos + 1 >= n {
                    let cand_start = end_pos + 1 - n;
                    if &self.history[cand_start..=end_pos] == suffix {
                        return Some(end_pos);
                    }
                }
                cur = self.prev[order_idx * self.cfg.max_history + end_pos];
            }
        }
        None
    }

    /// Proposes up to `out.len().min(current_draft_limit())` continuation tokens with zero allocations.
    pub fn propose(&mut self, out: &mut [u32]) -> usize {
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            return 0;
        }
        let cap = self.current_limit.min(out.len());
        if cap == 0 {
            return 0;
        }
        let Some(end_pos) = self.find_match_end(self.cfg.min_match_len, self.cfg.max_match_len)
        else {
            return 0;
        };
        let len = self.history.len();
        let avail = (len - 1) - end_pos;
        let count = avail.min(cap);
        out[..count].copy_from_slice(&self.history[end_pos + 1..end_pos + 1 + count]);
        count
    }

    /// Updates adaptive draft cutoff from the result of verifying `drafted` proposed tokens.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted as f32) / (drafted as f32);
        self.ema_accept = 0.75 * self.ema_accept + 0.25 * rate;

        if accepted == 0 {
            self.consec_zero_accepts += 1;
            if self.consec_zero_accepts >= 4 {
                self.current_limit = (self.current_limit / 2).max(1);
                if self.ema_accept < 0.12 && self.consec_zero_accepts >= 6 {
                    // Brief probe cooldown on pure prose before re-testing matches.
                    self.cooldown_steps = 4;
                }
            }
        } else {
            self.consec_zero_accepts = 0;
            self.cooldown_steps = 0;
            if accepted >= 2 || self.ema_accept >= 0.45 {
                self.current_limit = (self.current_limit + 1).min(self.cfg.max_draft_len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// O(1) Incremental Online Suffix Automaton (`SamLookup`) + Periodic Series
// Extrapolator (`propose_series`) + LMS Cost Arbitrator + Unbiased Trimming
// ---------------------------------------------------------------------------

const SAM_NONE: u32 = u32::MAX;
const SAM_EMPTY_KEY: u64 = u64::MAX;

#[derive(Copy, Clone, Debug)]
struct SamState {
    len: u32,
    link: u32,
    last_end_pos: u32,
    prev_end_pos: u32,
    adj_head: u32,
}

#[derive(Copy, Clone, Debug)]
struct SamAdj {
    tok: u32,
    target: u32,
    next: u32,
}

#[derive(Copy, Clone, Debug)]
struct SamHashEntry {
    key: u64,
    adj_idx: u32,
}

/// Incremental `O(1)` amortized online Suffix Automaton over token IDs (`u32`),
/// paired with a backward periodic arithmetic delta extrapolator (`propose_series`).
///
/// Finding the longest exact suffix of `history` that previously appeared with at
/// least one continuation token runs in strict `O(1)` time by reading `link(last)`:
/// in any Suffix Automaton for `W = w_0..w_pos`, `s = link(last)` is the exact
/// equivalence class of the longest suffix of `W` with `|endpos(s)| >= 2`.
pub struct SamLookup {
    max_history: usize,
    history: Vec<u32>,
    states: Vec<SamState>,
    adj: Vec<SamAdj>,
    table: Vec<SamHashEntry>,
    table_mask: usize,
    last_state: u32,
    cached_match_len: usize,
    cached_match_end: usize,
}

impl SamLookup {
    pub fn new(max_history: usize) -> Self {
        let cap = max_history.max(64);
        // At most 2*N states and 3*N transitions for N tokens; keep open-addressed load < 0.38.
        let max_states = 2 * cap + 2;
        let max_edges = 3 * cap + 4;
        let table_len = (max_edges * 3).next_power_of_two().max(256);
        let mut s = Self {
            max_history: cap,
            history: Vec::with_capacity(cap),
            states: Vec::with_capacity(max_states),
            adj: Vec::with_capacity(max_edges),
            table: vec![
                SamHashEntry {
                    key: SAM_EMPTY_KEY,
                    adj_idx: SAM_NONE,
                };
                table_len
            ],
            table_mask: table_len - 1,
            last_state: 0,
            cached_match_len: 0,
            cached_match_end: 0,
        };
        s.init_root();
        s
    }

    #[inline]
    fn init_root(&mut self) {
        self.states.clear();
        self.adj.clear();
        self.states.push(SamState {
            len: 0,
            link: SAM_NONE,
            last_end_pos: SAM_NONE,
            prev_end_pos: SAM_NONE,
            adj_head: SAM_NONE,
        });
        self.last_state = 0;
        self.cached_match_len = 0;
        self.cached_match_end = 0;
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.table.fill(SamHashEntry {
            key: SAM_EMPTY_KEY,
            adj_idx: SAM_NONE,
        });
        self.init_root();
    }

    #[inline]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    #[inline]
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    #[inline]
    fn edge_key(state: u32, tok: u32) -> u64 {
        ((state as u64) << 32) | (tok as u64)
    }

    #[inline]
    fn hash_key(key: u64, mask: usize) -> usize {
        let mut h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        (h as usize) & mask
    }

    #[inline]
    fn find_adj(&self, state: u32, tok: u32) -> u32 {
        let key = Self::edge_key(state, tok);
        let mut slot = Self::hash_key(key, self.table_mask);
        loop {
            let entry = self.table[slot];
            if entry.key == key {
                return entry.adj_idx;
            }
            if entry.key == SAM_EMPTY_KEY {
                return SAM_NONE;
            }
            slot = (slot + 1) & self.table_mask;
        }
    }

    #[inline]
    fn get_edge(&self, state: u32, tok: u32) -> u32 {
        let ai = self.find_adj(state, tok);
        if ai == SAM_NONE {
            SAM_NONE
        } else {
            self.adj[ai as usize].target
        }
    }

    #[inline]
    fn set_edge(&mut self, state: u32, tok: u32, target: u32) {
        let key = Self::edge_key(state, tok);
        let mut slot = Self::hash_key(key, self.table_mask);
        loop {
            let entry = self.table[slot];
            if entry.key == key {
                self.adj[entry.adj_idx as usize].target = target;
                return;
            }
            if entry.key == SAM_EMPTY_KEY {
                let adj_idx = self.adj.len() as u32;
                let head = self.states[state as usize].adj_head;
                self.adj.push(SamAdj {
                    tok,
                    target,
                    next: head,
                });
                self.states[state as usize].adj_head = adj_idx;
                self.table[slot] = SamHashEntry { key, adj_idx };
                return;
            }
            slot = (slot + 1) & self.table_mask;
        }
    }

    fn compact_half_window(&mut self) {
        let keep = (self.max_history / 2).max(32).min(self.history.len());
        let start = self.history.len() - keep;
        self.history.copy_within(start.., 0);
        self.history.truncate(keep);
        self.table.fill(SamHashEntry {
            key: SAM_EMPTY_KEY,
            adj_idx: SAM_NONE,
        });
        self.init_root();
        for pos in 0..keep {
            let tok = self.history[pos];
            self.extend_automaton_at(tok, pos as u32);
        }
    }

    fn extend_automaton_at(&mut self, tok: u32, pos: u32) {
        let cur = self.states.len() as u32;
        let last = self.last_state;
        let cur_len = self.states[last as usize].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            last_end_pos: pos,
            prev_end_pos: SAM_NONE,
            adj_head: SAM_NONE,
        });

        let mut p = last;
        while p != SAM_NONE && self.get_edge(p, tok) == SAM_NONE {
            self.set_edge(p, tok, cur);
            p = self.states[p as usize].link;
        }

        if p == SAM_NONE {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.get_edge(p, tok);
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let q_state = self.states[q as usize];
                self.states.push(SamState {
                    len: self.states[p as usize].len + 1,
                    link: q_state.link,
                    last_end_pos: q_state.last_end_pos,
                    prev_end_pos: q_state.prev_end_pos,
                    adj_head: SAM_NONE,
                });
                // Clone outgoing transitions of `q` in O(out_degree(q)) amortized O(1).
                let mut e = q_state.adj_head;
                while e != SAM_NONE {
                    let edge = self.adj[e as usize];
                    self.set_edge(clone, edge.tok, edge.target);
                    e = edge.next;
                }
                while p != SAM_NONE && self.get_edge(p, tok) == q {
                    self.set_edge(p, tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }

        self.last_state = cur;
        let link = self.states[cur as usize].link;
        if link != 0 && link != SAM_NONE {
            let st = &self.states[link as usize];
            let mlen = st.len as usize;
            let mend = if st.last_end_pos < pos {
                st.last_end_pos
            } else {
                st.prev_end_pos
            };
            if mlen > 0 && mend != SAM_NONE && (mend as usize) < (pos as usize) {
                self.cached_match_len = mlen;
                self.cached_match_end = mend as usize;
            } else {
                self.cached_match_len = 0;
                self.cached_match_end = 0;
            }
            // Refresh `last_end_pos` along the top few suffix links so repeated hits track
            // the most recent occurrence in O(1) bounded work.
            let mut u = link;
            let mut hops = 0u32;
            while u != 0 && u != SAM_NONE && hops < 6 {
                let u_st = &mut self.states[u as usize];
                if u_st.last_end_pos < pos {
                    u_st.prev_end_pos = u_st.last_end_pos;
                    u_st.last_end_pos = pos;
                }
                u = u_st.link;
                hops += 1;
            }
        } else {
            self.cached_match_len = 0;
            self.cached_match_end = 0;
        }
    }

    /// Appends one committed token to the online Suffix Automaton in `O(1)` amortized time.
    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        if self.history.len() >= self.max_history
            || self.states.len() + 3 >= self.states.capacity()
            || self.adj.len() * 2 >= self.table.len()
        {
            self.compact_half_window();
        }
        let pos = self.history.len() as u32;
        self.history.push(tok);
        self.extend_automaton_at(tok, pos);
    }

    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    /// `O(1)` query returning `(longest_match_len, earlier_end_pos)` for the current suffix.
    #[inline]
    pub fn longest_match(&self) -> Option<(usize, usize)> {
        if self.cached_match_len > 0 && self.cached_match_end + 1 < self.history.len() {
            Some((self.cached_match_len, self.cached_match_end))
        } else {
            None
        }
    }

    /// Copies up to `max_draft.min(out.len())` continuation tokens following the `O(1)` SAM match
    /// when `match_len >= min_match_len`. If the continuation reaches the current tail (periodic
    /// loop), wraps seamlessly across the matched period.
    /// Returns `Some((n_drafted, match_len))`.
    pub fn propose_copy(
        &self,
        min_match_len: usize,
        max_draft: usize,
        out: &mut [u32],
    ) -> Option<(usize, usize)> {
        let cap = max_draft.min(out.len());
        if cap == 0 {
            return None;
        }
        let (match_len, end_pos) = self.longest_match()?;
        if match_len < min_match_len {
            return None;
        }
        let len = self.history.len();
        let copy_start = end_pos + 1;
        if copy_start >= len {
            return None;
        }
        let period = len - copy_start;
        for (i, slot) in out.iter_mut().take(cap).enumerate() {
            *slot = self.history[copy_start + (i % period)];
        }
        Some((cap, match_len))
    }

    /// Backward periodic arithmetic series extrapolator (`propose_series`).
    /// Detects repeating structural records of period `P in min_period..=max_period` at the tail
    /// of `history` where each offset `r in 0..P` satisfies a constant second-order difference
    /// `tok[i] - tok[i - P] == tok[i - P] - tok[i - 2*P]` with `|delta| <= max_abs_delta`
    /// (at least half the record anchored with `delta == 0`, at least one slot advancing with
    /// `delta != 0`) and extrapolates up to `out.len()` future tokens.
    /// Returns `Some((n_drafted, period))`.
    pub fn propose_series(
        &self,
        min_period: usize,
        max_period: usize,
        max_abs_delta: i64,
        vocab_limit: u32,
        out: &mut [u32],
    ) -> Option<(usize, usize)> {
        if out.is_empty() || vocab_limit == 0 {
            return None;
        }
        let n = self.history.len();
        let min_p = min_period.max(2);
        let max_p = max_period.min(64).min(n / 3);
        if min_p > max_p {
            return None;
        }

        let mut deltas = [0i64; 64];
        for p in min_p..=max_p {
            if n < 3 * p {
                continue;
            }
            let mut zero_slots = 0usize;
            let mut nonzero_slots = 0usize;
            let mut ok = true;
            for r in 0..p {
                let i2 = n - p + r;
                let i1 = n - 2 * p + r;
                let i0 = n - 3 * p + r;
                let t2 = self.history[i2] as i64;
                let t1 = self.history[i1] as i64;
                let t0 = self.history[i0] as i64;
                let d1 = t2 - t1;
                let d0 = t1 - t0;
                if d1 != d0 || d1.abs() > max_abs_delta {
                    ok = false;
                    break;
                }
                if d1 == 0 {
                    zero_slots += 1;
                } else {
                    nonzero_slots += 1;
                }
                deltas[r] = d1;
            }
            if !ok || nonzero_slots == 0 || zero_slots * 2 < p {
                continue;
            }

            let mut count = 0usize;
            for (i, slot) in out.iter_mut().enumerate() {
                let r = i % p;
                let step = (i / p) as i64 + 1;
                let base = self.history[n - p + r] as i64;
                let next_val = base + step * deltas[r];
                if next_val < 0 || next_val >= vocab_limit as i64 {
                    break;
                }
                *slot = next_val as u32;
                count += 1;
            }
            if count > 0 {
                return Some((count, p));
            }
        }
        None
    }
}

/// Adaptive copy-burst window controller and online EWMA `E[tok]/ms` cost arbitrator
/// balancing wide `SamLookup` / `propose_series` copy bursts (`T = 16..64`) against DFlash2.
#[derive(Clone, Debug)]
pub struct LmsBurstController {
    min_burst_window: usize,
    max_burst_window: usize,
    burst_cap: usize,
    ewma_copy_accept: f32,
    ewma_verify_ms: [f32; 5],
    ewma_dflash_draft_ms: f32,
    ewma_dflash_accept_toks: f32,
    consec_zero_bursts: u32,
    cooldown_steps: u32,
}

impl Default for LmsBurstController {
    fn default() -> Self {
        Self::new(16, 64)
    }
}

impl LmsBurstController {
    pub fn new(min_burst_window: usize, max_burst_window: usize) -> Self {
        let min_w = min_burst_window.clamp(8, 64);
        let max_w = max_burst_window.clamp(min_w, 64);
        Self {
            min_burst_window: min_w,
            max_burst_window: max_w,
            burst_cap: min_w,
            ewma_copy_accept: 0.72,
            // Buckets: [T<=8, T<=16, T<=32, T<=48, T<=64]
            ewma_verify_ms: [6.0, 7.2, 9.6, 12.0, 14.5],
            ewma_dflash_draft_ms: 0.85,
            ewma_dflash_accept_toks: 4.0,
            consec_zero_bursts: 0,
            cooldown_steps: 0,
        }
    }

    pub fn reset(&mut self) {
        self.burst_cap = self.min_burst_window;
        self.ewma_copy_accept = 0.72;
        self.consec_zero_bursts = 0;
        self.cooldown_steps = 0;
    }

    #[inline]
    pub fn burst_cap(&self) -> usize {
        self.burst_cap
    }

    #[inline]
    pub fn ewma_copy_accept(&self) -> f32 {
        self.ewma_copy_accept
    }

    #[inline]
    fn bucket_for_window(win: usize) -> usize {
        match win {
            0..=8 => 0,
            9..=16 => 1,
            17..=32 => 2,
            33..=48 => 3,
            _ => 4,
        }
    }

    /// Records a DFlash2 draft + verify round so the arbitrator tracks live GPU timings.
    pub fn record_dflash_outcome(
        &mut self,
        draft_ms: f32,
        verify_window: usize,
        verify_ms: f32,
        accepted_drafts: usize,
    ) {
        if draft_ms > 0.01 && draft_ms.is_finite() {
            self.ewma_dflash_draft_ms = 0.85 * self.ewma_dflash_draft_ms + 0.15 * draft_ms;
        }
        if verify_ms > 0.05 && verify_ms.is_finite() {
            let b = Self::bucket_for_window(verify_window);
            self.ewma_verify_ms[b] = 0.85 * self.ewma_verify_ms[b] + 0.15 * verify_ms;
        }
        self.ewma_dflash_accept_toks =
            0.85 * self.ewma_dflash_accept_toks + 0.15 * (accepted_drafts as f32);
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
        }
    }

    /// Records a `SamLookup` / `propose_series` copy-burst verify outcome:
    /// doubles `burst_cap` (up to `max_burst_window = 64`) when acceptance `>= 75%`,
    /// halves `burst_cap` when acceptance `< 50%`.
    pub fn record_burst_outcome(&mut self, drafted: usize, accepted: usize, verify_ms: f32) {
        if drafted == 0 {
            return;
        }
        let verify_win = drafted + 1;
        if verify_ms > 0.05 && verify_ms.is_finite() {
            let b = Self::bucket_for_window(verify_win);
            self.ewma_verify_ms[b] = 0.80 * self.ewma_verify_ms[b] + 0.20 * verify_ms;
        }
        let rate = (accepted as f32) / (drafted as f32);
        self.ewma_copy_accept = 0.70 * self.ewma_copy_accept + 0.30 * rate;

        if accepted == 0 {
            self.consec_zero_bursts += 1;
            self.burst_cap = (self.burst_cap / 2).max(self.min_burst_window);
            if self.consec_zero_bursts >= 2 {
                self.cooldown_steps = 3;
            }
            return;
        }

        self.consec_zero_bursts = 0;
        self.cooldown_steps = 0;
        if rate >= 0.75 {
            self.burst_cap = (self.burst_cap * 2).min(self.max_burst_window);
        } else if rate < 0.50 {
            self.burst_cap = (self.burst_cap / 2).max(self.min_burst_window);
        }
    }

    /// Chooses the optimal copy-burst draft count `k_draft` (`T - 1`, so verify window `T <= 64`)
    /// when a suffix match of length `match_len >= 4` (or periodic series) is available, or
    /// returns `0` if DFlash2 has higher expected `E[tok]/ms`.
    pub fn choose_burst_draft_len(&self, match_len: usize, max_allowed_draft: usize) -> usize {
        if self.cooldown_steps > 0 || match_len < 4 || max_allowed_draft == 0 {
            return 0;
        }
        let cap_win = self.burst_cap.min(max_allowed_draft + 1);
        if cap_win < 2 {
            return 0;
        }

        // Bimodal block-copy survival model: verbatim suffix/series repeats exhibit strong
        // regime correlation (probability `alpha` of staying inside the verbatim block across
        // `w` tokens, plus `1 - alpha` short-prefix geometric fallback), unlike i.i.d. token drafts.
        let match_specificity: f32 = if match_len >= 16 {
            0.92
        } else if match_len >= 8 {
            0.80
        } else {
            0.60
        };
        let alpha = (0.75 * self.ewma_copy_accept + 0.25 * match_specificity)
            .clamp(0.05, 0.96)
            * if match_len < 6 { 0.75 } else { 1.0 };
        let p_tail: f32 = 0.55;

        let candidates = [16usize, 32, 48, 64, cap_win];
        let mut best_win = 0usize;
        let mut best_rate = 0.0f32;
        for &cand in &candidates {
            let w = cand.min(cap_win);
            if w < 2 {
                continue;
            }
            let tail_tok = (1.0 - p_tail.powi(w as i32)) / (1.0 - p_tail);
            let e_tok = alpha * (w as f32) + (1.0 - alpha) * tail_tok;
            let t_ms = self.ewma_verify_ms[Self::bucket_for_window(w)].max(0.1);
            let rate = e_tok / t_ms;
            if rate > best_rate || (rate == best_rate && w < best_win) {
                best_rate = rate;
                best_win = w;
            }
        }
        if best_win < 2 {
            return 0;
        }

        let dflash_e_tok = (1.0 + self.ewma_dflash_accept_toks).max(1.0);
        let dflash_ms = (self.ewma_dflash_draft_ms + self.ewma_verify_ms[0]).max(0.1);
        let dflash_rate = dflash_e_tok / dflash_ms;

        // Zero-draft-cost copy bursts win whenever their expected E[tok]/ms beats (or ties)
        // DFlash2, or when a strong >= 8-token exact suffix match is active.
        if match_len >= 8 || best_rate >= dflash_rate * 0.95 {
            best_win - 1
        } else {
            0
        }
    }
}

/// Computes unbiased collision-probability survival scores for `T > 0` speculative draft trimming:
/// `out_scores[j] = (\prod_{i < j} q_i(d_i)) * \sum_x q_j(x)^2`.
///
/// Crucial property: `out_scores[j]` depends ONLY on *earlier* sampled tokens `d_{<j}` and on the
/// deterministic Rényi-2 collision probability `\sum_x q_j(x)^2` of slot `j`'s proposal
/// distribution BEFORE drawing `d_j ~ q_j`. Conditioning on `out_scores[j] >= tau` therefore
/// introduces **zero bias** into `P(d_j = x | keep j) = q_j(x)`.
pub fn compute_unbiased_collision_scores(
    q_chosen: &[f32],
    col_probs: &[f32],
    out_scores: &mut [f32],
) -> usize {
    let n = q_chosen.len().min(col_probs.len()).min(out_scores.len());
    let mut cum_q = 1.0f32;
    for j in 0..n {
        out_scores[j] = cum_q * col_probs[j].clamp(0.0, 1.0);
        cum_q *= q_chosen[j].clamp(0.0, 1.0);
    }
    n
}

/// Trims uncertain tail draft slots at `T > 0` using precomputed unbiased collision scores
/// `scores[j] = (\prod_{i < j} q_i(d_i)) * \sum_x q_j(x)^2`.
/// Always keeps at least `1` draft token when `max_k >= 1` so speculative decoding stays active.
#[inline]
pub fn trim_draft_len_unbiased_collision(scores: &[f32], max_k: usize, tau: f32) -> usize {
    let cap = scores.len().min(max_k);
    if cap <= 1 || tau <= 0.0 {
        return cap;
    }
    let mut k = 1usize;
    while k < cap {
        if scores[k] < tau {
            break;
        }
        k += 1;
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_longest_suffix_len(hist: &[u32]) -> usize {
        let n = hist.len();
        if n < 2 {
            return 0;
        }
        for len in (1..n).rev() {
            let needle = &hist[n - len..n];
            for end in (len - 1)..(n - 1) {
                if &hist[end + 1 - len..=end] == needle {
                    return len;
                }
            }
        }
        0
    }

    #[test]
    fn sam_lookup_matches_bruteforce_longest_suffix_and_compaction() {
        let mut sam = SamLookup::new(128);
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut seq = Vec::with_capacity(220);
        // Mix structured repeats and pseudo-random tokens across compaction boundary (> 128).
        for step in 0..220 {
            let tok = if step % 29 >= 15 {
                (100 + (step % 7)) as u32
            } else {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 58) as u32) % 6
            };
            seq.push(tok);
            sam.push_token(tok);

            let expected_len = brute_force_longest_suffix_len(sam.history());
            match sam.longest_match() {
                Some((mlen, end_pos)) => {
                    assert_eq!(mlen, expected_len, "step {step}: SAM len != brute-force");
                    let h = sam.history();
                    let n = h.len();
                    assert!(end_pos + 1 < n);
                    assert_eq!(
                        &h[end_pos + 1 - mlen..=end_pos],
                        &h[n - mlen..n],
                        "step {step}: SAM witness slice mismatch"
                    );
                }
                None => assert_eq!(expected_len, 0, "step {step}: missed non-zero match"),
            }
        }

        // Verify wide copy burst extraction (> 16 tokens).
        sam.reset();
        let block: Vec<u32> = (10..50).collect(); // 40 tokens
        sam.push_slice(&block);
        sam.push_token(999);
        sam.push_slice(&block[..6]); // 6-token prefix of `block`
        let mut proposed = [0u32; 32];
        let (cnt, mlen) = sam.propose_copy(4, 32, &mut proposed).expect("copy burst");
        assert_eq!(mlen, 6);
        assert_eq!(cnt, 32);
        assert_eq!(&proposed[..32], &block[6..38]);
    }

    #[test]
    fn propose_series_extrapolates_multi_period_arithmetic_records() {
        let mut sam = SamLookup::new(512);
        // Simulate repeating record: `[LINE_TAG(500), line_num, COLON(501), BODY(502), NL(10)]`
        // for line_num = 101, 102, 103, then partial `[500]`? First test aligned 3 periods:
        for line_no in [101u32, 102, 103] {
            sam.push_slice(&[500, line_no, 501, 502, 10]);
        }
        let mut out = [0u32; 15];
        let (cnt, period) = sam
            .propose_series(2, 16, 16, 248_320, &mut out)
            .expect("should detect period-5 arithmetic progression");
        assert_eq!(period, 5);
        assert_eq!(cnt, 15);
        assert_eq!(
            out,
            [
                500, 104, 501, 502, 10, // +1 period
                500, 105, 501, 502, 10, // +2 periods
                500, 106, 501, 502, 10, // +3 periods
            ]
        );
    }

    #[test]
    fn lms_burst_controller_doubles_and_halves_adaptively() {
        let mut ctrl = LmsBurstController::new(16, 64);
        assert_eq!(ctrl.burst_cap(), 16);

        // >= 75% acceptance doubles 16 -> 32 -> 64.
        ctrl.record_burst_outcome(15, 13, 7.0);
        assert_eq!(ctrl.burst_cap(), 32);
        ctrl.record_burst_outcome(31, 28, 9.0);
        assert_eq!(ctrl.burst_cap(), 64);

        // Choosing burst draft len on a strong 12-token match proposes up to 63 drafts.
        let k = ctrl.choose_burst_draft_len(12, 63);
        assert!(k >= 15 && k <= 63, "unexpected burst k={k}");

        // < 50% acceptance halves 64 -> 32 -> 16.
        ctrl.record_burst_outcome(63, 10, 14.0);
        assert_eq!(ctrl.burst_cap(), 32);
        ctrl.record_burst_outcome(31, 4, 10.0);
        assert_eq!(ctrl.burst_cap(), 16);
    }

    #[test]
    fn unbiased_collision_trimming_preserves_exact_target_distribution() {
        // Exact analytical proof over a 2-step, 3-token vocabulary `{0, 1, 2}`:
        // Compare exact marginal + joint target distribution `p0(x0) * p1(x1 | x0)` against:
        //   (A) Leviathan/Chen rejection sampling + Unbiased Collision Trimming
        //   (B) Naive biased trimming on realized `q1(d1) >= tau`
        let p0 = [0.55f64, 0.30, 0.15];
        let q0 = [0.20f64, 0.50, 0.30];
        let p1_given = [
            [0.10f64, 0.70, 0.20],
            [0.60f64, 0.25, 0.15],
            [0.33f64, 0.33, 0.34],
        ];
        // Make q1 depend on d0 such that d0=0 has peaked q1 (high collision prob = 0.68),
        // while d0=2 has flat q1 (low collision prob = 0.34).
        let q1_given = [
            [0.80f64, 0.15, 0.05], // col_prob = 0.64 + 0.0225 + 0.0025 = 0.665
            [0.50f64, 0.35, 0.15], // col_prob = 0.25 + 0.1225 + 0.0225 = 0.395
            [0.40f64, 0.35, 0.25], // col_prob = 0.16 + 0.1225 + 0.0625 = 0.345
        ];
        let tau = 0.12f32;

        // Compute exact joint probability `P_out(x0, x1)` produced by 1- or 2-draft speculative
        // rejection sampling when slot 1 is kept iff `trim_draft_len_unbiased_collision` == 2.
        let mut joint_unbiased = [[0.0f64; 3]; 3];
        for d0 in 0..3 {
            let prob_draw_d0 = q0[d0];
            let col1: f64 = q1_given[d0].iter().map(|q| q * q).sum();
            let mut scores = [0.0f32; 2];
            // Note: scores[1] = q0(d0) * col1 does NOT depend on d1!
            compute_unbiased_collision_scores(
                &[q0[d0] as f32, 0.0],
                &[1.0, col1 as f32],
                &mut scores,
            );
            let k_keep = trim_draft_len_unbiased_collision(&scores, 2, tau);

            let acc0 = (p0[d0] / q0[d0]).min(1.0);
            // Residual distribution at slot 0 if d0 is rejected:
            let res0_raw: [f64; 3] = std::array::from_fn(|x| (p0[x] - q0[x]).max(0.0));
            let res0_sum: f64 = res0_raw.iter().sum();

            // Branch 1: d0 rejected (prob `1 - acc0`) -> bonus draws x0 from res0, then next step draws x1 from p1_given[x0].
            if res0_sum > 1e-12 {
                for x0 in 0..3 {
                    let p_x0 = prob_draw_d0 * (1.0 - acc0) * (res0_raw[x0] / res0_sum);
                    for x1 in 0..3 {
                        joint_unbiased[x0][x1] += p_x0 * p1_given[x0][x1];
                    }
                }
            }

            // Branch 2: d0 accepted (`x0 = d0`, prob `acc0`).
            let p_acc0 = prob_draw_d0 * acc0;
            if k_keep == 1 {
                // Slot 1 was trimmed BEFORE inspecting d1! Target bonus draws x1 directly from p1_given[d0].
                for x1 in 0..3 {
                    joint_unbiased[d0][x1] += p_acc0 * p1_given[d0][x1];
                }
            } else {
                // Slot 1 was kept regardless of which d1 ~ q1_given[d0] was sampled!
                let res1_raw: [f64; 3] =
                    std::array::from_fn(|x| (p1_given[d0][x] - q1_given[d0][x]).max(0.0));
                let res1_sum: f64 = res1_raw.iter().sum();
                for d1 in 0..3 {
                    let q1 = q1_given[d0][d1];
                    let acc1 = (p1_given[d0][d1] / q1).min(1.0);
                    joint_unbiased[d0][d1] += p_acc0 * q1 * acc1;
                    if res1_sum > 1e-12 {
                        for x1 in 0..3 {
                            joint_unbiased[d0][x1] +=
                                p_acc0 * q1 * (1.0 - acc1) * (res1_raw[x1] / res1_sum);
                        }
                    }
                }
            }
        }

        let mut max_err = 0.0f64;
        for x0 in 0..3 {
            for x1 in 0..3 {
                let exact = p0[x0] * p1_given[x0][x1];
                max_err = max_err.max((joint_unbiased[x0][x1] - exact).abs());
            }
        }
        assert!(
            max_err < 1e-12,
            "unbiased collision trimming deviated from exact target joint distribution: max_err={max_err}"
        );
    }
}
