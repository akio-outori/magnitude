//! The expert bank's size in one store, derived from the store's ledger.
//!
//! The bank is cache: it holds whatever room no committed claim, no other
//! cache and the speed guarantee hold, between its floor
//! and the slot count past which the measured miss curve saves nothing.
//! The ledger's estimate gives that room (`Estimate::target`), and
//! [`shared_targets`] divides it among a store's holdings, recomputed at
//! every reading; nothing of it is stored, so a reading after memory frees
//! derives the larger bank whatever came before. The block is the one
//! threshold, both ways ([`held_target`]): the bank grows once the room
//! holds a block more than it holds, and shrinks once it holds a block more
//! than the room, so a move of the room within a block (others' jitter)
//! resizes nothing. [`bank_move`] turns a target and the slots held into
//! the one resize a store may run.

use crate::domain::BankHolding;
use crate::memory::ledger::{DeviceLedgers, Estimate};
use crate::planning::BankTier;

/// Facts of one store's bank for one load: its floor and ceiling from the
/// plan, the granule pool's block and the miss curve's saturation. None of
/// them is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankShape {
    /// The granule pool's block: the least resize either way, and the unit
    /// for shedding `owed` bytes.
    block_bytes: u64,
    /// The slots one decode step holds at once, held as committed memory
    /// (`CommittedKind::BankFloor`), never cache.
    floor_slots: u64,
    /// The most slots the bank may hold: the plan's ceiling, or fewer where
    /// the measured miss curve stops falling sooner, as a slot past it
    /// saves nothing and so takes no room.
    saturation_slots: u64,
}

impl BankShape {
    /// The shape of a bank of `floor` to `ceiling` slots (the plan's, its
    /// structure's most), growing by `block_bytes`, bounded by `bound` slots
    /// (its ceiling, or fewer where a tier holds nothing beside a whole device
    /// bank): it holds at most the lesser of the two.
    ///
    /// # Panics
    /// Where the floor lies past the ceiling: a plan that is no bank.
    pub fn new(block_bytes: u64, floor: u64, ceiling: u64, bound: u64) -> Self {
        assert!(floor <= ceiling, "invariant violated: a bank floor of {floor} slots past its ceiling of {ceiling}");
        Self { block_bytes, floor_slots: floor, saturation_slots: ceiling.min(bound).max(floor) }
    }

    /// The granule pool's block: the least resize either way, so a target
    /// moves what the holding holds only once it lies a block from it
    /// ([`held_target`]).
    pub fn block_bytes(&self) -> u64 {
        self.block_bytes
    }

    /// The shape of a host tier of at most `ceiling` host slots, growing by
    /// `block_bytes`, bounded by `bound`, beside a device bank that is
    /// `whole` ([`crate::planning::ExpertBankPlan::whole_at`]). A host tier
    /// serves only the experts the device lacks: while the device holds
    /// every expert it holds none, however much host RAM is free.
    pub fn host(block_bytes: u64, ceiling: u64, bound: u64, whole: bool) -> Self {
        let bound = match whole {
            true => 0,
            false => bound,
        };
        Self::new(block_bytes, 0, ceiling, bound)
    }

    pub fn floor_slots(&self) -> u64 {
        self.floor_slots
    }

    pub fn saturation_slots(&self) -> u64 {
        self.saturation_slots
    }
}

/// The most slots in `[from, to]` whose charge beyond `from`'s fits `room`,
/// `charge` the bank's charge at a slot count (its resident charge, which
/// rises in steps where a slot crosses its storage's granule, and never
/// falls): what a load's plan sizes its bank by beside what it commits,
/// and what the bank's target is at every reading.
///
/// # Panics
/// Where `from` lies past `to`. A charge that fails fails the search.
pub fn slots_within<E>(room: u64, (from, to): (u64, u64), charge: &dyn Fn(u64) -> Result<u64, E>) -> Result<u64, E> {
    assert!(from <= to, "invariant violated: slots from {from} past {to}");
    let admitted = charge(from)?.saturating_add(room);
    // The charge never falls with more slots: the last count within it.
    let (mut fits, mut over) = (from, to + 1);
    while over - fits > 1 {
        let middle = fits + (over - fits) / 2;
        match charge(middle)? <= admitted {
            true => fits = middle,
            false => over = middle,
        }
    }
    Ok(fits)
}

/// The slots a holding of `shape` holds within `room` bytes above its
/// floor, as `charge` holds slots ([`slots_within`]), within
/// `[floor, saturation]`: its floor where the room holds no step.
pub fn target_slots(room: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    slots_within(room, (shape.floor_slots, shape.saturation_slots), &|slots| Ok::<_, std::convert::Infallible>(charge(slots)))
        .unwrap_or_else(|never| match never {})
}

fn import_slots_in_estimate<E>(
    estimate: &Estimate,
    (floor, ceiling): (u64, u64),
    prefill_idle_class_bytes: u64,
    remaining_non_bank_load: u64,
    charge: &dyn Fn(u64) -> Result<u64, E>,
) -> Result<u64, E> {
    assert!(floor <= ceiling, "invariant violated: slots from {floor} past {ceiling}");
    let room = if estimate.is_unwired_unified_host() {
        estimate.unwired_uma_import_room(prefill_idle_class_bytes, remaining_non_bank_load)
    } else {
        estimate.import_room().saturating_sub(remaining_non_bank_load)
    };
    if ceiling == floor {
        return Ok(floor);
    }
    // Check the `whole` (`ceiling`) endpoint first: exact candidate demand can
    // drop at `whole` when tail decode-stage scratch disappears.
    if charge(ceiling)? <= room {
        return Ok(ceiling);
    }
    // Search strictly partial candidates `(floor, ceiling)` directly against
    // `room`, falling back to mandatory `floor` if no optional slot fits
    // (never raising the optional limit to `charge(floor)` when `floor` itself
    // exceeds `room`).
    if floor + 1 >= ceiling || charge(floor + 1)? > room {
        return Ok(floor);
    }
    let (mut fits, mut over) = (floor + 1, ceiling);
    while over - fits > 1 {
        let middle = fits + (over - fits) / 2;
        match charge(middle)? <= room {
            true => fits = middle,
            false => over = middle,
        }
    }
    Ok(fits)
}

/// Largest bank slot count in `[plan.floor(), plan.ceiling]` whose exact
/// incremental `demand(slots)` mapped onto `BankTier::Bank` fits the bank
/// store's import room, retaining mandatory `plan.floor()` handling when no
/// optional slot above the floor fits.
///
/// On unwired unified host stores (`Estimate::is_unwired_unified_host`),
/// prices the full `demand(slots)` (including deferred bank floor, elastic
/// records, shared decode stage, layout, placed allocations, slab tables, and
/// pooled tables) against
/// `Estimate::unwired_uma_import_room(prefill, remaining_non_bank_load)` so
/// optional bank slots never spend `cache_reserve`, `unit`, `guarantee`,
/// competing unbacked claims, unclaimed non-bank load bytes (such as vision
/// weights or unclaimed head upload peak), or `prefill_idle_class_bytes`.
pub fn import_slots_with_demand<E>(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    remaining_non_bank_load: u64,
    demand: &dyn Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
) -> Result<u64, E> {
    let estimate = at_load.of(BankTier::Bank);
    let charge = |slots: u64| Ok(ledgers.placed_in(device, demand(slots)?, BankTier::Bank));
    import_slots_in_estimate(
        estimate,
        (plan.floor(), plan.ceiling),
        plan.prefill_idle_class_bytes,
        remaining_non_bank_load,
        &charge,
    )
}

/// The experts' slots a load imports its bank `plan` at, `floor` the
/// import's weights with the bank at its floor: [`import_target`] in the
/// bank's store at the load's estimate `at_load`
/// (`memory::ledger::DeviceReading::room_after`), of what those weights
/// place there beside every claim the store's ledger holds (the
/// allocations after the import claimed before it, the load's request slot
/// among them), held at most at the plan's ceiling so headroom freed between
/// initial planning and post-import bank growth is claimed immediately.
pub fn import_slots(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    floor: crate::memory::ClaimDemand,
) -> u64 {
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Bank), plan.floor(), plan.ceiling, plan.ceiling);
    let charge = |slots| plan.resident_charge(slots).expect("invariant violated: a bank plan charges every size within its ceiling");
    let estimate = at_load.of(BankTier::Bank);
    let beside = ledgers.placed_in(device, floor, BankTier::Bank);
    // A bank whose records continue from the device's store into host
    // RAM's (an APU's carve-out, then its GTT) imports into both stores'
    // room, where its blocks land.
    if crate::memory::ledger::continues_into_host(device, plan.host().contract(BankTier::Bank)) {
        let room = at_load.device_storage(true, Estimate::import_room);
        return target_slots(room.saturating_sub(beside), &shape, &charge);
    }
    if estimate.is_unwired_unified_host() {
        let room = estimate.unwired_uma_import_room(plan.prefill_idle_class_bytes, beside);
        return target_slots(room, &shape, &charge);
    }
    import_target(estimate, beside, &shape, &charge)
}

/// The host tier's slots a load imports its bank `plan` at, in `[0, plan.host_slots]`,
/// bounded by post-sealing pinned host room beside `floor` (the import's weights at
/// `host_slots = 0`, i.e. the landing reserve floor).
pub fn import_host_slots(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    floor: crate::memory::ClaimDemand,
) -> u64 {
    if plan.host_slots == 0 || !plan.tiered() {
        return 0;
    }
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Host), 0, plan.host_slots, plan.host_slots);
    let charge = |slots| plan.host_charge(slots).expect("invariant violated: a bank plan charges every host size within its ceiling");
    let beside = ledgers.placed_in(device, floor, BankTier::Host);
    target_slots(at_load.of(BankTier::Host).pinned_import_room().saturating_sub(beside), &shape, &charge)
}

/// The host tier's slots in `[0, plan.host_slots]` admitted by a fresh
/// post-domain `HostRam` reading (`host_estimate`): `pinned_import_room()`
/// excludes swap-backed `cold_reclaimable` pages, preserves the OS/container
/// clean-page-cache reserve (`pinned_reserve`) and `guarantee`, and excludes
/// committed host holdings and uncharged post-domain process RSS folded into
/// `others`, so clamping here before `back_host_to` prevents over-committing
/// pinned host storage when domain allocation drops live `HostRam` supply.
pub fn clamped_host_slots(
    host_estimate: &Estimate,
    plan: &crate::planning::ExpertBankPlan,
) -> u64 {
    if plan.host_slots == 0 || !plan.tiered() {
        return 0;
    }
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Host), 0, plan.host_slots, plan.host_slots);
    let charge = |slots| plan.host_charge(slots).expect("invariant violated: a bank plan charges every host size within its ceiling");
    target_slots(host_estimate.pinned_import_room(), &shape, &charge)
}

/// The experts' target a load's import holds, `beside` the bytes the
/// import (its bank at its floor) places in the bank's store: the target as a
/// reading of the store derives it once they are held (`Estimate::import_room`,
/// held by [`target_slots`]), so a load imports what its first reading keeps.
pub fn import_target(estimate: &Estimate, beside: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    target_slots(estimate.import_room().saturating_sub(beside), shape, charge)
}

/// The slots a holding of `shape` holding `at` slots keeps given distinct
/// hold and grow rooms (`hold_room`, `grow_room` bytes above its floor),
/// owing claims or shortage relief `owed` bytes, and `external_over` bytes
/// by which the store's total holdings exceed its live budget or pressure
/// cap (`estimate.held().saturating_sub(min(budget, cap))`), as `charge`
/// holds slots:
/// - when `owed == 0` and `external_over == 0`, the holding NEVER shrinks on
///   transient OS/cache (`OtherCache`) room jitter (only structural
///   `at > saturation_slots` shrinks);
/// - when `external_over > 0` (e.g. a falling GPU grant or pressure cap
///   below `held`), physical relief fires toward `fits_hold` once the deficit
///   reaches `block_bytes`;
/// - when `owed > 0` (in-process claims or persistent shortage relief),
///   shedding fires immediately at exact `block_bytes` granularity, and any
///   overlap with `external_over` is spent once (`held.min(sheds)`), never
///   double-released;
/// - growth is judged against `grow_room`, leaving `guarantee` headroom free
///   before claiming new slots.
pub fn held_target_with_pressure(
    hold_room: u64,
    grow_room: u64,
    at: u64,
    owed: u64,
    external_over: u64,
    shape: &BankShape,
    charge: &dyn Fn(u64) -> u64,
) -> u64 {
    let block = shape.block_bytes.max(1);
    let floor_charge = charge(shape.floor_slots);
    let above_floor = charge(at).saturating_sub(floor_charge);
    let fits_hold = target_slots(hold_room, shape, charge);
    let fits_grow = target_slots(grow_room, shape, charge);
    let pressure_shrink = external_over > 0 && fits_hold < at && above_floor.saturating_sub(hold_room) >= block;
    let should_shrink = at > shape.saturation_slots || pressure_shrink;
    let gain = charge(fits_grow).saturating_sub(charge(at));
    let should_grow = owed == 0 && external_over == 0 && !should_shrink && fits_grow > at && gain >= block;
    let held = if at > shape.saturation_slots {
        shape.saturation_slots.min(if pressure_shrink { fits_hold } else { shape.saturation_slots })
    } else if pressure_shrink {
        fits_hold
    } else if should_grow {
        fits_grow
    } else {
        at
    };
    if owed == 0 {
        return held;
    }
    let left = above_floor.saturating_sub(owed.div_ceil(block).saturating_mul(block));
    let sheds = slots_within(left, (shape.floor_slots, at), &|slots| Ok::<_, std::convert::Infallible>(charge(slots)))
        .unwrap_or_else(|never| match never {});
    held.min(sheds)
}

/// [`held_target_with_pressure`] with `external_over = 0` (no budget/cap
/// violation: never shrinks opportunistically when `owed == 0`).
pub fn held_target_in(
    hold_room: u64,
    grow_room: u64,
    at: u64,
    owed: u64,
    shape: &BankShape,
    charge: &dyn Fn(u64) -> u64,
) -> u64 {
    held_target_with_pressure(hold_room, grow_room, at, owed, 0, shape, charge)
}

/// The slots a holding of `shape` holding `at` slots keeps within a single
/// `room` bytes above its floor, owing claims `owed` bytes, as `charge` holds
/// slots ([`held_target_in`]).
pub fn held_target(room: u64, at: u64, owed: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    held_target_in(room, room, at, owed, shape, charge)
}

/// The targets of one store's bank holdings sharing its `hold_room` and
/// `grow_room` under `external_over` bytes of budget/cap excess, each with
/// the slots it holds now and what it owes claims/shortage, in the order
/// given: each keeps what [`held_target_with_pressure`] keeps of the room
/// those before it leave.
pub fn shared_targets_with_pressure(
    hold_room: u64,
    grow_room: u64,
    external_over: u64,
    holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)],
) -> Vec<u64> {
    let (mut left_hold, mut left_grow) = (hold_room, grow_room);
    holdings
        .iter()
        .map(|(shape, at, owed, charge)| {
            let target = held_target_with_pressure(left_hold, left_grow, *at, *owed, external_over, shape, *charge);
            let used = charge(target) - charge(shape.floor_slots);
            left_hold = left_hold.saturating_sub(used);
            left_grow = left_grow.saturating_sub(used);
            target
        })
        .collect()
}

/// The targets of one store's bank holdings sharing its `hold_room` and
/// `grow_room` with `external_over = 0`, delegating to [`shared_targets_with_pressure`].
pub fn shared_targets_bounded(hold_room: u64, grow_room: u64, holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)]) -> Vec<u64> {
    shared_targets_with_pressure(hold_room, grow_room, 0, holdings)
}

/// The targets of one store's bank holdings sharing a single `room`, delegating
/// to [`shared_targets_bounded`].
pub fn shared_targets(room: u64, holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)]) -> Vec<u64> {
    shared_targets_bounded(room, room, holdings)
}

/// A bank holding as its derived target reads it: the tier whose store it
/// lies in, its size now, what it owes claims that took its cache
/// (`BankCache::owed`), its shape and its charge at any size
/// (`ElasticBank::targets`).
pub struct HoldingTarget<'a> {
    pub holding: BankHolding,
    pub tier: BankTier,
    /// The store its records continue into past its tier's, where its pool
    /// spans two (an APU's records, from the carve-out into host RAM), and
    /// the bytes above its floor it holds there: each store keeps of its
    /// part what that store's room holds, so a store's excess cuts its own
    /// part alone, and it grows into both stores' room.
    pub continues: Option<(seismic::StoreIdentity, u64)>,
    pub at: u64,
    pub owed: u64,
    pub prefill_reserve: u64,
    pub shape: BankShape,
    pub charge: Box<dyn Fn(u64) -> u64 + 'a>,
}

/// Each of `targets` with its derived target, read from `ledgers` now: in
/// each store, the room its estimate leaves the bank's cache
/// (`Estimate::target`), shared by the store's holdings in `targets'`
/// order ([`shared_targets`]). A holding whose records continue into a
/// second store ([`HoldingTarget::continues`]) holds both stores' room left
/// to it, and each store's excess over its limit presses it: an APU's
/// bank keeps its carve-out under host RAM's pressure, which presses only
/// what it holds in host RAM, its carve-out having no boundary. The one
/// derivation that following the targets and reporting them read.
pub fn derive<'t>(ledgers: &DeviceLedgers, targets: &'t [HoldingTarget<'t>]) -> Vec<(&'t HoldingTarget<'t>, u64)> {
    let stores_of = |target: &HoldingTarget<'_>| {
        let mut stores = vec![ledgers.of(target.tier).store()];
        stores.extend(target.continues.as_ref().map(|(store, _)| store.clone()).filter(|store| *store != stores[0]));
        stores
    };
    // Each store's room left to its holdings, as each takes its part, and
    // its excess over its limit.
    struct Left {
        store: seismic::StoreIdentity,
        hold: u64,
        grow: u64,
        over: u64,
    }
    let mut left: Vec<Left> = Vec::new();
    for target in targets {
        for store in stores_of(target) {
            if left.iter().any(|of| of.store == store) {
                continue;
            }
            let ledger = ledgers.keeping(&store).unwrap_or_else(|| panic!("invariant violated: a bank holding in {store:?}, a store its device's ledgers do not keep"));
            let estimate = ledger.estimate();
            let pinned = targets.iter().filter(|target| stores_of(target).contains(&store)).all(|target| target.tier == BankTier::Host);
            let (hold, grow) = match pinned {
                true => (estimate.pinned_hold_room(), estimate.pinned_grow_room()),
                // An unwired unified host store's growth leaves room for the
                // largest prefill class its holdings plan.
                false if estimate.is_unwired_unified_host() => {
                    let planned = targets.iter().filter(|target| stores_of(target).contains(&store)).map(|target| target.prefill_reserve).max().unwrap_or(0);
                    (estimate.hold_room(), estimate.unwired_uma_grow_room(planned, 0))
                }
                false => (estimate.hold_room(), estimate.grow_room()),
            };
            left.push(Left { store, hold, grow, over: estimate.excess(pinned) });
        }
    }
    targets
        .iter()
        .map(|target| {
            let at_stores = stores_of(target)
                .iter()
                .map(|store| left.iter().position(|left| left.store == *store).expect("every store of a holding is read"))
                .collect::<Vec<_>>();
            // What it holds above its floor in each store: all of it in its
            // tier's, but what it holds in the store it continues into.
            let above = (target.charge)(target.at) - (target.charge)(target.shape.floor_slots);
            let beyond = target.continues.as_ref().map_or(0, |(_, bytes)| (*bytes).min(above));
            let parts = [above - beyond, beyond];
            let (hold, grow, over) = at_stores.iter().enumerate().fold((0u64, 0u64, 0u64), |(hold, grow, over), (index, &at)| {
                // A store spanned with another never holds the other's part
                // for it, and only its own excess presses its own part: one
                // over its limit keeps of its part what its room holds, one
                // within it keeps its part whole, as a bank in one store
                // within its limit never shrinks to its room. So host RAM's
                // pressure cuts what an APU's bank holds in host RAM alone,
                // never its carve-out part to the carve-out's room.
                let kept = match at_stores.len() {
                    1 => left[at].hold,
                    _ if left[at].over == 0 => parts[index],
                    _ => left[at].hold.min(parts[index]),
                };
                (hold.saturating_add(kept), grow.saturating_add(left[at].grow), over.saturating_add(left[at].over))
            });
            let slots = held_target_with_pressure(hold, grow, target.at, target.owed, over, &target.shape, &*target.charge);
            // What it holds above its floor takes the room of its stores in
            // placement order: its tier's first.
            let mut used = (target.charge)(slots) - (target.charge)(target.shape.floor_slots);
            for at in at_stores {
                let (hold_taken, grow_taken) = (used.min(left[at].hold), used.min(left[at].grow));
                left[at].hold -= hold_taken;
                left[at].grow -= grow_taken;
                used -= hold_taken.max(grow_taken).min(used);
            }
            (target, slots)
        })
        .collect()
}

/// A bank holding's derived target in its store, beside what it holds now,
/// in its own units (slots, or a table's records).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedTarget {
    pub holding: crate::BankHolding,
    pub store: seismic::StoreIdentity,
    pub held: u64,
    pub target: u64,
    /// Its pool's block ([`BankShape::block_bytes`]): the least it shrinks by.
    pub block: u64,
}

/// The one resize a holding runs toward its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankMove {
    Grow { to: u64 },
    Shrink { to: u64 },
}

/// The resize toward `target` from `held` slots, the target a block or
/// more away wherever it differs ([`held_target`]).
pub fn bank_move(target: u64, held: u64) -> Option<BankMove> {
    match target.cmp(&held) {
        std::cmp::Ordering::Less => Some(BankMove::Shrink { to: target }),
        std::cmp::Ordering::Equal => None,
        std::cmp::Ordering::Greater => Some(BankMove::Grow { to: target }),
    }
}

#[cfg(test)]
mod tests;
