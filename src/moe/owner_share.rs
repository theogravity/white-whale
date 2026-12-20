//! Prompt owner share: replicated hot experts placed per prompt layer
//! (docs/notes/collect-wait-2026-12-19.md).
//!
//! Prompt layers split their routed experts by parity (`on_primary`): the
//! primary (the layer owner, which runs the tail) computes the even experts,
//! the peer the odd ones, pre-reduces its rows per token and sends the sums
//! back (the collect). The owner waits for that collect in most layers (the
//! owner-window capture P1: ~4.6 ms in 118 of 179 layers), because the peer's
//! expert phase ends later.
//!
//! `WW_PROMPT_OWNER_SHARE=<s>` (boot-only, 0.30-0.70; unset = the parity rule)
//! moves experts of a `WW_BALANCE_PLAN` replica (resident and pinned on both
//! GPUs) between the two sides of each expert-parallel prompt layer so that
//! the primary's share of the layer's routed rows comes as close to `s` as
//! the replicas allow ([`place`]). Every other expert keeps its parity side.
//! A moved expert is VRAM-resident on its new side, so no link byte is added.
//!
//! **Not bit-identical.** The peer sums its rows per token in FP16 before
//! the collect (`WW_PEER_REDUCE`, `WW_HALF_COLLECT`), and `finish_peer` adds
//! that sum in the slot of the token's first peer expert. Which experts sit
//! on the peer therefore changes how a token's routed outputs are grouped
//! and rounded. The lever is quality-gated, not hash-gated; it is in the
//! prefix-tier key (`PROMPT_NUMERICS_FLAGS`).

use super::balance::{bit, Bits, WORDS};
use anyhow::{anyhow, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// The accepted range of the share.
pub(crate) const MIN_SHARE: f64 = 0.30;
pub(crate) const MAX_SHARE: f64 = 0.70;

/// `WW_PROMPT_OWNER_SHARE`: unset or empty = `None` (the parity rule); else a
/// decimal `0.d`, `0.dd` or `0.ddd` in [0.30, 0.70]. Anything else is an error.
pub(crate) fn parse(v: Option<&str>) -> Result<Option<f64>, String> {
    let Some(v) = v.filter(|v| !v.is_empty()) else { return Ok(None) };
    let digits = v.strip_prefix("0.").unwrap_or("");
    let well_formed = (1..=3).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit());
    let share: f64 = if well_formed { v.parse().unwrap_or(f64::NAN) } else { f64::NAN };
    if !(MIN_SHARE..=MAX_SHARE).contains(&share) {
        return Err(format!(
            "WW_PROMPT_OWNER_SHARE must be a decimal 0.d to 0.ddd in {MIN_SHARE:.2}..={MAX_SHARE:.2}, got {v:?}"
        ));
    }
    Ok(Some(share))
}

/// The boot value (read once). `load_hot_set` reads it first, so a bad value
/// fails the boot while the hot set loads (as the other float settings).
pub(crate) fn share() -> Result<Option<f64>> {
    static BOOT: OnceLock<Result<Option<f64>, String>> = OnceLock::new();
    BOOT.get_or_init(|| parse(crate::env::var("WW_PROMPT_OWNER_SHARE").ok().as_deref()))
        .clone()
        .map_err(|e| anyhow!(e))
}

/// One distinct expert of a prompt layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub(crate) expert: usize,
    /// Routed rows (token, rank pairs) of this expert in the layer.
    pub(crate) rows: usize,
    /// Its parity side is the primary.
    pub(crate) primary: bool,
    /// Replicated: resident on both devices.
    pub(crate) movable: bool,
}

/// One layer's placement: the experts whose side flips, and the row counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Placed {
    /// Bit e set: expert e runs on the other side than its parity.
    pub(crate) flipped: Bits,
    pub(crate) rows: usize,
    /// The primary's rows after the placement.
    pub(crate) primary_rows: usize,
    pub(crate) moved_rows: usize,
    pub(crate) moved_experts: usize,
}

/// The placement rule. Target: `share` of the layer's rows on the primary.
/// When the primary has fewer rows than the target, the movable experts of
/// the peer's side, most rows first and then ascending expert id, move one by
/// one to the primary whenever the move brings the primary closer to the
/// target; when it has more, the movable experts of its own side move to the
/// peer the same way. Deterministic in the set of items (not their order).
pub(crate) fn place(items: &[Item], share: f64) -> Placed {
    let rows: usize = items.iter().map(|i| i.rows).sum();
    let mut own: usize = items.iter().filter(|i| i.primary).map(|i| i.rows).sum();
    let target = share * rows as f64;
    let mut placed = Placed { rows, ..Placed::default() };
    let to_primary = (own as f64) < target;
    let mut movable: Vec<&Item> = items
        .iter()
        .filter(|i| i.movable && i.rows > 0 && i.primary != to_primary)
        .collect();
    movable.sort_by_key(|i| (std::cmp::Reverse(i.rows), i.expert));
    for item in movable {
        let next = if to_primary { own + item.rows } else { own - item.rows };
        if (next as f64 - target).abs() < (own as f64 - target).abs() {
            own = next;
            placed.flipped[item.expert / 32] |= 1 << (item.expert % 32);
            placed.moved_rows += item.rows;
            placed.moved_experts += 1;
        }
    }
    placed.primary_rows = own;
    placed
}

/// Does expert `expert` run on the primary: its parity side, flipped when
/// the layer's placement moved it.
pub(crate) fn on_primary(parity_primary: bool, flipped: Option<&Bits>, expert: usize) -> bool {
    parity_primary != flipped.is_some_and(|b| bit(b, expert))
}

// ---- counters (`/metrics` `owner_window`) ----

static LAYERS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static PRIMARY_ROWS_BEFORE: AtomicU64 = AtomicU64::new(0);
static PRIMARY_ROWS: AtomicU64 = AtomicU64::new(0);
static MOVED_ROWS: AtomicU64 = AtomicU64::new(0);
static MOVED_EXPERTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record(placed: &Placed, primary_before: usize) {
    LAYERS.fetch_add(1, Relaxed);
    ROWS.fetch_add(placed.rows as u64, Relaxed);
    PRIMARY_ROWS_BEFORE.fetch_add(primary_before as u64, Relaxed);
    PRIMARY_ROWS.fetch_add(placed.primary_rows as u64, Relaxed);
    MOVED_ROWS.fetch_add(placed.moved_rows as u64, Relaxed);
    MOVED_EXPERTS.fetch_add(placed.moved_experts as u64, Relaxed);
}

/// (layers placed, rows, primary rows by parity, primary rows placed, moved rows, moved experts).
pub(crate) fn counters() -> [u64; 6] {
    [
        LAYERS.load(Relaxed),
        ROWS.load(Relaxed),
        PRIMARY_ROWS_BEFORE.load(Relaxed),
        PRIMARY_ROWS.load(Relaxed),
        MOVED_ROWS.load(Relaxed),
        MOVED_EXPERTS.load(Relaxed),
    ]
}

const _: () = assert!(WORDS * 32 == super::EXPERTS);

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(mut x: u64) -> impl FnMut() -> u64 {
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    #[test]
    fn parse_is_strict() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("")), Ok(None));
        assert_eq!(parse(Some("0.5")), Ok(Some(0.5)));
        assert_eq!(parse(Some("0.53")), Ok(Some(0.53)));
        assert_eq!(parse(Some("0.565")), Ok(Some(0.565)));
        assert_eq!(parse(Some("0.30")), Ok(Some(0.30)));
        assert_eq!(parse(Some("0.70")), Ok(Some(0.70)));
        for bad in ["0.29", "0.71", "0.5000", ".5", "0,5", "1", "0.5 ", " 0.5", "0.5e0", "+0.5", "0.", "nan", "53"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?}");
        }
    }

    fn items(n: usize, next: &mut impl FnMut() -> u64, movable_every: u64) -> Vec<Item> {
        (0..n)
            .map(|e| Item {
                expert: e,
                rows: (next() % 400) as usize,
                primary: e % 2 == 0,
                movable: next() % movable_every == 0,
            })
            .collect()
    }

    #[test]
    fn fixed_experts_keep_their_side_and_counts_add_up() {
        let mut next = xorshift(0x5eed);
        for _ in 0..500 {
            let items = items(384, &mut next, 6);
            let share = 0.30 + (next() % 41) as f64 / 100.0;
            let p = place(&items, share);
            let mut primary = 0;
            let mut moved = (0, 0);
            for i in &items {
                let flipped = bit(&p.flipped, i.expert);
                assert!(!flipped || i.movable, "a fixed expert moved");
                if on_primary(i.primary, Some(&p.flipped), i.expert) {
                    primary += i.rows;
                }
                if flipped {
                    moved.0 += i.rows;
                    moved.1 += 1;
                }
            }
            assert_eq!(p.rows, items.iter().map(|i| i.rows).sum::<usize>());
            assert_eq!(p.primary_rows, primary);
            assert_eq!((p.moved_rows, p.moved_experts), moved);
        }
    }

    #[test]
    fn placement_moves_towards_the_target_and_only_in_one_direction() {
        let mut next = xorshift(42);
        for _ in 0..500 {
            let items = items(384, &mut next, 4);
            let share = 0.30 + (next() % 41) as f64 / 100.0;
            let before: usize = items.iter().filter(|i| i.primary).map(|i| i.rows).sum();
            let p = place(&items, share);
            let target = share * p.rows as f64;
            assert!((p.primary_rows as f64 - target).abs() <= (before as f64 - target).abs());
            let towards_primary = (before as f64) < target;
            for i in items.iter().filter(|i| bit(&p.flipped, i.expert)) {
                assert_eq!(i.primary, !towards_primary, "moved against the direction");
            }
            // No single unmoved movable expert of the giving side would still bring the primary closer.
            for i in items.iter().filter(|i| i.movable && i.primary != towards_primary && !bit(&p.flipped, i.expert)) {
                let next = if towards_primary { p.primary_rows + i.rows } else { p.primary_rows - i.rows };
                assert!((next as f64 - target).abs() >= (p.primary_rows as f64 - target).abs());
            }
        }
    }

    #[test]
    fn placement_ignores_item_order_and_nothing_movable_is_the_parity_rule() {
        let mut next = xorshift(7);
        let mut items = items(384, &mut next, 3);
        let p = place(&items, 0.56);
        items.reverse();
        assert_eq!(place(&items, 0.56), p);
        for i in &mut items {
            i.movable = false;
        }
        let p = place(&items, 0.56);
        assert_eq!(p.flipped, [0u32; WORDS]);
        assert_eq!(p.moved_rows, 0);
        for e in 0..384 {
            assert_eq!(on_primary(e % 2 == 0, Some(&p.flipped), e), on_primary(e % 2 == 0, None, e));
        }
    }

    #[test]
    fn worked_example() {
        // Primary 100 rows, peer 200: target 0.5 of 300 = 150. The peer's replicas: 60, 40, 30 rows.
        let items = [
            Item { expert: 0, rows: 100, primary: true, movable: false },
            Item { expert: 1, rows: 70, primary: false, movable: false },
            Item { expert: 3, rows: 60, primary: false, movable: true },
            Item { expert: 5, rows: 40, primary: false, movable: true },
            Item { expert: 7, rows: 30, primary: false, movable: true },
        ];
        let p = place(&items, 0.5);
        // 60 first (100 -> 160 is 10 from 150, better than 50); 40 would give 200 (worse); 30 gives 190 (worse).
        assert_eq!(p.primary_rows, 160);
        assert!(bit(&p.flipped, 3) && !bit(&p.flipped, 5) && !bit(&p.flipped, 7));
        assert_eq!((p.moved_rows, p.moved_experts), (60, 1));
    }
}
