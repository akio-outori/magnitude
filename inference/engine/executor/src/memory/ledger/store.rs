//! Where a store's ledger is found and what a load allocated in it: the
//! scope's ledgers ([`Ledgers`]), a device's view of its stores
//! ([`DeviceLedgers`]), and the Seismic allocations a load holds
//! ([`Held`], [`Recorded`]).

use super::*;
use std::num::NonZeroU64;

/// Where ledgers are found: one store ledger per store identity, shared by
/// every load in the scope. The product uses the process's
/// ([`Self::process`]); a test may use one of its own ([`Self::new`]),
/// sharing nothing with other tests. A store has one ledger in a scope by
/// construction: there is no other way to make one.
pub struct Ledgers {
    pub(super) stores: Mutex<HashMap<seismic::StoreIdentity, Weak<Store>>>,
    pub(super) changes: Arc<Changes>,
    /// Where its stores read the footprints of grants' processes.
    pub(super) footprints: Arc<dyn Footprints>,
}

impl Ledgers {
    fn of(changes: Changes, footprints: Arc<dyn Footprints>) -> Self {
        Self { stores: Mutex::default(), changes: Arc::new(changes), footprints }
    }

    /// A test's scope of its own, no OS behind its stores: a record its
    /// test makes outside a change is a change of its own. Every process's
    /// footprint is unobserved.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn new() -> Self {
        Self::footprinted(Arc::new(Unobserved))
    }

    /// [`Self::new`], its grants' processes' footprints read from
    /// `footprints`: a test's script.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn footprinted(footprints: Arc<dyn Footprints>) -> Self {
        Self::of(Changes { alone: std::sync::atomic::AtomicBool::new(true), ..Changes::default() }, footprints)
    }

    /// A test's scope of its own under the process's rule: a record
    /// outside a change panics.
    #[cfg(test)]
    pub(crate) fn strict() -> Self {
        Self::of(Changes::default(), Arc::new(Unobserved))
    }

    /// The changes of this scope's stores ([`Changes`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    /// The process's scope.
    pub fn process() -> &'static Self {
        static PROCESS: OnceLock<Ledgers> = OnceLock::new();
        PROCESS.get_or_init(|| Ledgers::of(Changes::default(), Arc::new(SystemFootprints)))
    }

    /// The ledger in this scope of each of `stores`, as Seismic charges
    /// it: what a device opens charging, the stores it reaches
    /// ([`seismic::Devices::reached_stores`], [`seismic::Devices::open_in`]).
    /// Through it Seismic charges only its device's own entries
    /// ([`seismic::memory::Store::own`]), which opening allocates before any
    /// reading of the store; every claim is a [`DeviceLedgers`]', which
    /// exists only once its stores are read ([`UnreadLedgers::read`]).
    pub fn stores(&self, stores: Vec<seismic::StoreIdentity>) -> Vec<Arc<dyn seismic::memory::Store>> {
        let shape = Arc::new(LoadShape { stores: Vec::new() });
        stores.into_iter().map(|identity| Arc::new(self.view(identity, shape.clone())) as Arc<dyn seismic::memory::Store>).collect()
    }

    /// `store`'s one ledger in this scope, as a load of `shape` sees it:
    /// a test's, which reads it before it claims in it.
    #[cfg(test)]
    pub(crate) fn ledger(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>) -> Ledger {
        self.view(store, shape)
    }

    /// `store`'s one ledger in this scope, as a load of `shape` sees it,
    /// read or not: given out only as Seismic's charging view
    /// ([`Self::stores`]) or inside ledgers not yet read
    /// ([`UnreadLedgers`]).
    fn view(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>) -> Ledger {
        let mut stores = self.stores.lock().expect("ledger scope lock poisoned");
        let found = stores.get(&store).and_then(Weak::upgrade);
        let store = found.unwrap_or_else(|| {
            let made = Arc::new(Store {
                identity: store.clone(),
                state: Mutex::new(State::default()),
                changes: self.changes.clone(),
                pressure: Arc::default(),
                footprints: self.footprints.clone(),
            });
            stores.insert(store, Arc::downgrade(&made));
            made
        });
        Ledger { store, shape }
    }
}

/// A test scope's footprints: none observed.
#[cfg(any(test, feature = "fixtures"))]
pub(super) struct Unobserved;

#[cfg(any(test, feature = "fixtures"))]
impl Footprints for Unobserved {
    fn footprint(&self, _: seismic::ProcessId, _: &seismic::StoreIdentity) -> seismic::ProcessFootprint {
        seismic::ProcessFootprint::Unobserved
    }
}

/// The ledgers of the stores one opened device reaches before their first
/// reading ([`DeviceLedgers::open`]). A store's grant is read through its
/// opened device, so a device's own memory is charged as it opens, before
/// any reading of its stores ([`Ledgers::stores`]); a judgment needs a
/// reading. These hold no claim and judge nothing: their one use is the
/// first reading ([`Self::read`]), which gives the [`DeviceLedgers`] every
/// claim is made in. So no claim of a load is judged in a store never read.
#[must_use = "a device's ledgers claim only once read"]
pub struct UnreadLedgers(DeviceLedgers);

impl UnreadLedgers {
    /// The changes of the scope these ledgers are in, which the first
    /// sample is taken beside ([`Sample::settled`]).
    pub fn changes(&self) -> &Arc<Changes> {
        self.0.changes()
    }

    /// The ledgers read from `sample`, one instant's ([`DeviceLedgers::read`]),
    /// and the reading: the first a load holds.
    pub fn read(self, device: &seismic::Device, sample: &Sample) -> (DeviceLedgers, DeviceReading) {
        let reading = self.0.read(device, sample);
        (self.0, reading)
    }

    /// [`Self::read`] where the device's grant is `grant`
    /// ([`DeviceLedgers::read_granted`]): a test's, with no device opened.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn read_granted(self, sample: &Sample, grant: DeviceGrant) -> (DeviceLedgers, DeviceReading) {
        let reading = self.0.read_granted(sample, grant);
        (self.0, reading)
    }

    /// The ledgers read now, each store at `reading`, a test's scripted
    /// figures ([`Ledger::read`]), and the reading.
    #[cfg(test)]
    pub(crate) fn read_scripted(self, reading: Reading) -> (DeviceLedgers, DeviceReading) {
        let at = self.0.device.sampled(std::time::Instant::now());
        let device = self.0.device.read(at, reading);
        let host = (!Arc::ptr_eq(&self.0.device.store, &self.0.host.store)).then(|| self.0.host.read(at, reading));
        (self.0, DeviceReading { device, host })
    }
}

/// The ledgers of the stores one opened device reaches, built when the
/// device opens and passed down its load: its own memory's (device
/// allocations) and host RAM's (shared and host-tier allocations). On
/// unified memory both are the one store, so both are one ledger. An APU's
/// carve-out its kernel driver reports is a store apart: its ledger is the
/// device's, host RAM's beside it, where its device storage continues.
#[derive(Clone)]
pub struct DeviceLedgers {
    pub(super) device: Ledger,
    pub(super) host: Ledger,
    /// Host RAM ledger when a unified device's primary placement store is a
    /// DXGI-dedicated `DeviceMemory` store (Windows iGPUs), so `reached_stores`
    /// contains both `DeviceMemory` and `HostRam`. Kept so `keeping()`,
    /// `holding()`, and `Held::allocate()` can mint `HostRam` entries for
    /// `device.charges()`.
    pub(super) reached_host: Option<Ledger>,
}

impl DeviceLedgers {
    /// The ledgers `device` reaches in the process's scope, as a load of
    /// `shape` sees them, before their first reading.
    pub fn open(device: &seismic::Device, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::open_in(Ledgers::process(), device, shape)
    }

    /// The ledgers `device` reaches in `scope`: a test's own, so tests
    /// running together share no store.
    ///
    /// # Panics
    /// Where `device`'s own memory is a store apart from host RAM and its
    /// access path carries no device grant ([`seismic::GrantKind`]).
    pub fn open_in(scope: &Ledgers, device: &seismic::Device, shape: Arc<LoadShape>) -> UnreadLedgers {
        let view = |contract, shape| scope.view(placed_store(device.topology(), device.info(), contract), shape);
        let device_ledger = view(seismic::Contract::DeviceOnly, shape.clone());
        let host_ledger = view(seismic::Contract::Shared, shape.clone());
        let reached_host = (Arc::ptr_eq(&device_ledger.store, &host_ledger.store)
            && device_ledger.store.identity != seismic::StoreIdentity::HostRam)
            .then(|| scope.view(seismic::StoreIdentity::HostRam, shape));
        let ledgers = Self { device: device_ledger, host: host_ledger, reached_host };
        if !Arc::ptr_eq(&ledgers.device.store, &ledgers.host.store) {
            let path = device
                .info()
                .paths(seismic::Contract::DeviceOnly)
                .first()
                .and_then(|path| device.topology().access_path(*path))
                .expect("an opened device places device storage");
            assert!(
                matches!(
                    path.grant().map(|grant| grant.kind),
                    Some(seismic::GrantKind::DeviceUnopened | seismic::GrantKind::DeviceOpened)
                ) || carve_out(device.topology(), path),
                "invariant violated: {} has memory of its own without a device grant",
                device.info().selector()
            );
        }
        UnreadLedgers(ledgers)
    }

    /// These ledgers as a load of `shape` sees them: the same stores, read
    /// as these are.
    pub fn shaped(&self, shape: Arc<LoadShape>) -> Self {
        let view = |ledger: &Ledger| Ledger { store: ledger.store.clone(), shape: shape.clone() };
        Self {
            device: view(&self.device),
            host: view(&self.host),
            reached_host: self.reached_host.as_ref().map(view),
        }
    }

    /// Clone these ledgers with a distinct synthetic host store sharing the
    /// same `Changes` coordinator so unit tests can exercise split-store
    /// discrete-GPU paths (such as host-parking an evicted idle drafter) on
    /// any host without needing physical discrete VRAM.
    #[cfg(test)]
    pub(crate) fn with_split_host_store(&self, total: u64, free: u64) -> (Self, Ledger) {
        let host = Ledger {
            store: Arc::new(Store {
                identity: seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xD5; 16])),
                state: Mutex::new(State::default()),
                changes: self.device.store.changes.clone(),
                pressure: Arc::default(),
                footprints: self.device.store.footprints.clone(),
            }),
            shape: self.host.shape.clone(),
        };
        let at = std::time::Instant::now();
        host.read(
            host.sampled(at),
            Reading::device(
                total,
                free,
                seismic::Lag { release: std::time::Duration::ZERO, growth: std::time::Duration::ZERO },
            ),
        );
        (
            Self {
                device: self.device.clone(),
                host: host.clone(),
                reached_host: self.reached_host.clone(),
            },
            host,
        )
    }

    /// Whether the stores `device` reaches hold `demand` beside every
    /// committed claim, at `reading`'s OS figures with every holding since
    /// counted: [`Self::claim_at`]'s check, holding nothing.
    fn fits(&self, reading: &DeviceReading, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<(), Short> {
        let (on_device, on_host) = self.placed(Some(reading), device, demand);
        for ((ledger, held), bytes) in self.judged(Some(reading)).into_iter().zip([on_device, on_host]) {
            if bytes > 0 {
                ledger.covers(held, bytes)?;
            }
        }
        Ok(())
    }

    /// Each store's ledger and the reading a decision there is judged at:
    /// `reading`'s, which a load holds, or the latest where none.
    fn judged<'a>(&'a self, reading: Option<&'a DeviceReading>) -> [(&'a Ledger, Option<&'a Estimate>); 2] {
        let host = reading.map(|reading| reading.host.as_ref().unwrap_or(&reading.device));
        [(&self.device, reading.map(|reading| &reading.device)), (&self.host, host)]
    }

    /// Claim `demand`, an allocation of `kind` about to be made, in the
    /// stores `device` reaches ([`Self::placed`]), in `claiming`, a
    /// change's claim phase, each claim admitted by comparing its new bytes
    /// against its store's free room, cache yielding to it, by the store's
    /// latest reading: a domain's claim as it serves. A load claims at the reading it holds ([`Self::claim_at`]).
    /// Seismic charges the allocation's exact bytes to each claim's entry as
    /// it makes it ([`Held::allocate`]), and frees them as it frees it.
    /// Refused, nothing is held.
    ///
    /// # Panics
    /// For a sequence's state, which is claimed by its rows alone, or a
    /// pooled kind, whose granules its pool's entry allocates (the request
    /// slot is claimed by [`Self::claim_request_slot`]).
    pub fn claim(&self, claiming: &Claiming, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        self.claim_judged(claiming, None, device, kind, demand)
    }

    /// [`Self::claim`] at `reading`, the one a load holds from its start
    /// ([`Self::read`]): its OS figures fixed, every holding since in the
    /// scope's stores counted now, so a load's claims read one reading and
    /// no concurrent reading, resize or pressure event moves what it was
    /// planned against (design §5).
    pub fn claim_at(&self, claiming: &Claiming, reading: &DeviceReading, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        self.claim_judged(claiming, Some(reading), device, kind, demand)
    }

    /// `claims`, each of `kind` and taken in a store of these ledgers apart
    /// ([`Ledger::claim_units`]), as one holding over every store the
    /// device reaches: a store none of them claims in opened at none as the
    /// holding allocates ([`Held::allocate`]), kept only where an
    /// allocation lands there.
    ///
    /// # Panics
    /// For a claim of another kind, a pooled one, one of a store these do
    /// not reach, or two of one store.
    pub fn holding(&self, kind: CommittedKind, claims: Vec<Claim>) -> Held {
        assert!(!Holding::Committed(kind).pooled(), "invariant violated: a pooled {kind:?} holding allocates through its pool's entry");
        let ledgers = if Arc::ptr_eq(&self.device.store, &self.host.store) { vec![&self.device] } else { vec![&self.device, &self.host] };
        for claim in &claims {
            assert_eq!(claim.kind(), kind, "invariant violated: a {:?} claim in a {kind:?} holding", claim.kind());
            assert!(ledgers.iter().any(|ledger| Arc::ptr_eq(&claim.ledger().store, &ledger.store)), "invariant violated: a holding's claim in a store its device does not reach");
        }
        assert!(
            ledgers.iter().all(|ledger| claims.iter().filter(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)).count() <= 1),
            "invariant violated: a holding of two claims in one store"
        );
        let mut unclaimed: Vec<_> = ledgers
            .into_iter()
            .filter(|ledger| !claims.iter().any(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)))
            .map(|ledger| (ledger.clone(), kind))
            .collect();
        if let Some(extra) = &self.reached_host {
            if !claims.iter().any(|claim| Arc::ptr_eq(&claim.ledger().store, &extra.store)) {
                unclaimed.push((extra.clone(), kind));
            }
        }
        Held { claims, unclaimed, split: None, changes: self.device.store.changes.clone() }
    }

    /// The load's request slot ([`CommittedKind::RequestSlot`]) of
    /// `demand`, claimed in the one store the load's state lies in: a
    /// pooled holding, whose granules the state pool's entry allocates, so
    /// never a [`Held`].
    ///
    /// # Panics
    /// Where `demand` places bytes in other than one store.
    pub fn claim_request_slot(&self, claiming: &Claiming, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, None, device, demand)
    }

    /// [`Self::claim_request_slot`] at `reading`, the load's
    /// ([`Self::claim_at`]).
    pub fn claim_request_slot_at(&self, claiming: &Claiming, reading: &DeviceReading, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, Some(reading), device, demand)
    }

    fn claim_request_slot_judged(&self, claiming: &Claiming, reading: Option<&DeviceReading>, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        let (on_device, on_host) = self.placed(reading, device, demand);
        let mut placed = self.judged(reading).into_iter().zip([on_device, on_host]).filter(|(_, bytes)| *bytes > 0);
        let (Some(((ledger, held), bytes)), None) = (placed.next(), placed.next()) else {
            panic!("invariant violated: a request slot is claimed in other than one store");
        };
        ledger.claim_at(claiming, held, CommittedKind::RequestSlot, bytes)
    }

    fn claim_judged(&self, claiming: &Claiming, reading: Option<&DeviceReading>, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        assert!(!matches!(kind, CommittedKind::Request(_) | CommittedKind::Grant(_)), "a {kind:?} claim is taken by its own path");
        assert!(!Holding::Committed(kind).pooled(), "invariant violated: a pooled {kind:?} holding is claimed by its own path; its pool's entry allocates its granules");
        let ((on_device, on_host), (split_device, split_host)) = self.placement(reading, device, demand);
        let unified = Arc::ptr_eq(&self.device.store, &self.host.store);
        let mut claims = Vec::new();
        let mut unclaimed = Vec::new();
        for (index, ((ledger, held), bytes)) in self.judged(reading).into_iter().zip([on_device, on_host]).enumerate() {
            if bytes > 0 {
                claims.push(ledger.claim_at(claiming, held, kind, bytes)?);
            } else if !(unified && index == 1) {
                unclaimed.push((ledger.clone(), kind));
            }
        }
        if let Some(extra) = &self.reached_host {
            unclaimed.push((extra.clone(), kind));
        }
        let split = (split_device > 0 || split_host > 0).then(|| Split {
            device: self.device.store(),
            host: self.host.store(),
            on_device: split_device,
            on_host: split_host,
        });
        Ok(Held { claims, unclaimed, split, changes: self.device.store.changes.clone() })
    }

    /// The bytes `demand` places in the device's own memory's store and in
    /// host RAM's where it is a store apart: each contract's bytes in the
    /// store its storage lies in, a host tier's backing in host RAM, and
    /// the bytes the backend stages through host RAM there too. On unified
    /// memory every byte is the device's. Where a contract's placement
    /// continues from the device's store into host RAM (an APU's carve-out,
    /// then its GTT), its bytes lie in the device's store as far as its room
    /// at `reading` (the store's latest where none) takes them, and in host
    /// RAM past it, as its allocations land.
    pub(crate) fn placed(&self, reading: Option<&DeviceReading>, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> (u64, u64) {
        let (placed, _) = self.placement(reading, device, demand);
        placed
    }

    /// [`Self::placed`], with the bytes of contracts whose placement
    /// continues from the device's store into host RAM's that it split
    /// between them, `(on_device, on_host)`: a guess at the room the
    /// allocations find, which they settle as they land
    /// ([`Held::allocate`]).
    fn placement(&self, reading: Option<&DeviceReading>, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> ((u64, u64), (u64, u64)) {
        let (mut on_device, mut on_host) = (0u64, 0u64);
        let (mut split_device, mut split_host) = (0u64, 0u64);
        let apart = !Arc::ptr_eq(&self.device.store, &self.host.store);
        let room = || match reading {
            Some(reading) => reading.device.room(),
            None => self.device.estimate().room(),
        };
        let mut place = |contract, bytes: u64| {
            if bytes == 0 {
                return;
            }
            let device_store = Arc::ptr_eq(&self.of_contract(device, contract).store, &self.device.store);
            let (device_part, host_part) = match (device_store, apart && continues_into_host(device, contract)) {
                (true, true) => {
                    let part = bytes.min(room().saturating_sub(on_device));
                    split_device += part;
                    split_host += bytes - part;
                    (part, bytes - part)
                }
                (true, false) => (bytes, 0),
                (false, _) => (0, bytes),
            };
            on_device = on_device.checked_add(device_part).expect("a load's demand fits u64");
            on_host = on_host.checked_add(host_part).expect("a load's demand fits u64");
        };
        place(seismic::Contract::DeviceOnly, demand.device);
        place(seismic::Contract::Upload, demand.upload);
        place(seismic::Contract::Shared, demand.shared.checked_add(demand.host).expect("a load's demand fits u64"));
        if apart {
            on_host = on_host.checked_add(demand.staged).expect("a load's demand fits u64");
        }
        ((on_device, on_host), (split_device, split_host))
    }

    /// The bytes `demand` places in the store `tier` lies in
    /// ([`Self::placed`]).
    pub fn placed_in(&self, device: &seismic::Device, demand: crate::memory::ClaimDemand, tier: BankTier) -> u64 {
        let (on_device, on_host) = self.placed(None, device, demand);
        match Arc::ptr_eq(&self.of(tier).store, &self.device.store) {
            true => on_device,
            false => on_host,
        }
    }

    fn fit_most<E>(
        &self,
        reading: &DeviceReading,
        device: &seismic::Device,
        least: u64,
        most: u64,
        demand: &impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<u64, Short>, E> {
        assert!(least <= most, "invariant violated: an admission's least count exceeds its most");
        if self.fits(reading, device, demand(most)?).is_ok() {
            return Ok(Ok(most));
        }
        if let Err(short) = self.fits(reading, device, demand(least)?) {
            return Ok(Err(short));
        }
        // `fitting` fits, `over` does not.
        let (mut fitting, mut over) = (least, most);
        while over - fitting > 1 {
            let middle = fitting + (over - fitting) / 2;
            match self.fits(reading, device, demand(middle)?) {
                Ok(()) => fitting = middle,
                Err(_) => over = middle,
            }
        }
        Ok(Ok(fitting))
    }

    /// The most of `least..=most` whose `demand` fits, by halving at
    /// `reading`, the one the load holds, claimed as `kind` there in
    /// `claiming` ([`Self::claim_at`]), nothing allocated: `demand` never
    /// demands less of a larger count, and an error of it ends the search
    /// as it is.
    /// Short as `least` is where not even it fits.
    pub fn admit_most<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        least: u64,
        most: u64,
        demand: impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, Held), Short>, E> {
        let fitting = match self.fit_most(reading, device, least, most, &demand)? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        Ok(self.claim_at(claiming, reading, device, kind, demand(fitting)?).map(|held| (fitting, held)))
    }

    /// Size two independent slot ceilings `(least_a..=most_a)` (e.g. GPU bank
    /// slots) and `(least_b..=most_b)` (e.g. host tier slots down to 0) against
    /// `reading` and claim the fitting pair in one `claim_at`.
    pub fn admit_most_pair<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        (least_a, most_a): (u64, u64),
        (least_b, most_b): (u64, u64),
        demand: impl Fn(u64, u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, u64, Held), Short>, E> {
        let fitting_a = match self.fit_most(reading, device, least_a, most_a, &|a| demand(a, least_b))? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        match self.admit_most(claiming, reading, device, kind, least_b, most_b, |b| demand(fitting_a, b))? {
            Ok((fitting_b, held)) => Ok(Ok((fitting_a, fitting_b, held))),
            Err(short) => Ok(Err(short)),
        }
    }

    /// Read every store `device` reaches from `sample`, one instant's, and
    /// return each store's estimate as the reading leaves it
    /// ([`Ledger::read`]), the value a load prices against: the
    /// driver's own memory brought up to date in it before it was stamped
    /// ([`Sample::try_now`]): host RAM by the
    /// host's figures, on unified memory bounded by the device's working
    /// set under the wired ceiling (Metal's
    /// `recommendedMaxWorkingSetSize`, its grant); the device's own memory,
    /// where it is a store of its own, by what its grant leaves of the
    /// store's capacity, read in step with what the ledger counts.
    ///
    /// # Panics
    /// Where a device whose memory is its own reads no grant, or one it
    /// failed to read: every backend with such memory reads one for an
    /// opened device (CUDA's free figure, Vulkan's memory budget, which its
    /// floor requires, a discrete Metal GPU's working set less what it
    /// counts allocated).
    pub fn read(&self, device: &seismic::Device, sample: &Sample) -> DeviceReading {
        self.read_after(device, sample, false)
    }

    /// [`Self::read`], `after_idle` marking the first unpressured reading
    /// after an unmonitored idle sleep.
    pub fn read_after(&self, device: &seismic::Device, sample: &Sample, after_idle: bool) -> DeviceReading {
        let grant = device_grant(device.topology(), device.info(), sample);
        self.read_granted_after(sample, grant, after_idle)
    }

    /// [`Self::read`] of `sample` where the device's grant is `grant`: each
    /// store's reading folded into its ledger. A first reading is
    /// [`UnreadLedgers::read_granted`]'s.
    ///
    /// # Panics
    /// Where `grant` is of the other kind of store than these ledgers keep:
    /// unified grants for one store, a store's own for two.
    pub(crate) fn read_granted(&self, sample: &Sample, grant: DeviceGrant) -> DeviceReading {
        self.read_granted_after(sample, grant, false)
    }

    pub(crate) fn read_granted_after(&self, sample: &Sample, grant: DeviceGrant, after_idle: bool) -> DeviceReading {
        let at = sample.at();
        match (Arc::ptr_eq(&self.device.store, &self.host.store), grant) {
            (true, DeviceGrant::Host) => {
                DeviceReading { device: self.host.read_after(at, Reading::host(sample.host()), after_idle), host: None }
            }
            (true, DeviceGrant::Wired { working_set, left }) => {
                DeviceReading {
                    device: self.host.read_after(at, Reading::unified_with_left(sample.host(), working_set, left), after_idle),
                    host: None,
                }
            }
            (true, DeviceGrant::HostLimit { limit, dedicated }) => {
                DeviceReading {
                    device: self.host.read_after(at, Reading::host_limit(sample.host(), limit).with_dedicated(dedicated, dedicated), after_idle),
                    host: None,
                }
            }
            (true, DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left }) => {
                DeviceReading {
                    device: self
                        .host
                        .read_after(at, Reading::host_budget(sample.host(), capacity, left).with_dedicated(dedicated, dedicated_left), after_idle),
                    host: None,
                }
            }
            (false, DeviceGrant::CarveOut { capacity, free, cache_reserve, host_capacity, host_left }) => {
                // Host RAM pages and its pressure bounds it: the boundary
                // runs on it alone. The carve-out is no host RAM: no paging
                // reads it, so no boundary caps it. It is the device's own
                // memory, its driver's working room kept from the bank as on
                // a discrete device.
                let host = self.host.read_after(at, Reading::host_budget(sample.host(), host_capacity, host_left), after_idle);
                let device = self
                    .device
                    .read_after(at, Reading::device(capacity, free, IN_STEP).with_cache_reserve(cache_reserve), after_idle);
                DeviceReading { device, host: Some(host) }
            }
            (false, DeviceGrant::Own { capacity, free, cache_reserve }) => {
                let host = self.host.read_after(at, Reading::host(sample.host()), after_idle);
                let lag = own_lag(&self.device.store.identity, sample.host());
                let device = self.device.read_after(
                    at,
                    Reading::device(capacity, free, lag).with_cache_reserve(cache_reserve),
                    after_idle,
                );
                DeviceReading { device, host: Some(host) }
            }
            (unified, grant) => {
                let stores = if unified { "one store" } else { "two stores" };
                panic!("invariant violated: a device grant {grant:?} read into ledgers of {stores}")
            }
        }
    }

    /// The ledgers of a device whose own memory is `device`, a store apart
    /// from host RAM, in `scope`, for a load of `shape`: a test's, read from
    /// a recorded sample ([`UnreadLedgers::read_granted`]) with no device
    /// opened.
    #[cfg(test)]
    pub(crate) fn apart_in(scope: &Ledgers, device: seismic::StoreIdentity, shape: Arc<LoadShape>) -> UnreadLedgers {
        let host = scope.view(seismic::StoreIdentity::HostRam, shape.clone());
        UnreadLedgers(Self { device: scope.view(device, shape), host, reached_host: None })
    }

    /// The ledgers of host RAM's store in `scope`, as a unified device
    /// reaches it (both views one ledger), for a load of `shape`: a test's,
    /// read from a recorded sample ([`Sample::scripted`],
    /// [`UnreadLedgers::read_granted`]) with no device opened.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn unified_in(scope: &Ledgers, shape: Arc<LoadShape>) -> UnreadLedgers {
        let host = scope.view(seismic::StoreIdentity::HostRam, shape);
        UnreadLedgers(Self { device: host.clone(), host, reached_host: None })
    }

    /// The changes of the scope these ledgers are in, which a sample paired
    /// with them is taken beside ([`Sample::try_now`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.device.store.changes
    }

    /// The device's own memory's ledger: host RAM's on unified memory.
    pub fn device(&self) -> &Ledger {
        &self.device
    }

    /// Host RAM's ledger.
    pub fn host(&self) -> &Ledger {
        &self.host
    }

    /// The granule pool of `class` of the store `device` places `contract`
    /// in, opened at `granule`: its blocks whole granules the backend's
    /// allocations waste least on ([`seismic::block_bytes`],
    /// [`seismic::Device::native_allocations`]), each charged once to that
    /// pool's entry, what the backend allocates for it
    /// ([`seismic::BlockSize::held`], [`Ledger::pool_block`]), and its absent
    /// granule claimed first as [`CommittedKind::Absent`]. A load opens each
    /// store's pool of a class once.
    pub fn open_pool(&self, device: &seismic::Device, contract: seismic::Contract, class: PoolClass, granule: u64) -> Result<seismic::Pool, String> {
        self.open_pool_at(None, device, contract, class, granule).map_err(|error| error.to_string())
    }

    /// Like [`Self::open_pool`], claiming the pool's absent granule at
    /// `reading` (the load's reading when provided, else the store's latest)
    /// and returning [`OpenPoolError::Short`] if the store lacks room for it.
    pub fn open_pool_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
    ) -> Result<seismic::Pool, OpenPoolError> {
        let mut pools = self.open_pools_at(reading, device, contract, class, &[granule], device.native_allocations())?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_pool_with_allocations(
        &self,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
        allocations: seismic::NativeAllocations,
    ) -> Result<seismic::Pool, String> {
        let mut pools = self
            .open_pools_at(None, device, contract, class, &[granule], allocations)
            .map_err(|error| error.to_string())?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    /// Open the load's state granule pool(s) under [`PoolClass::State`]: one
    /// pool at `history_granule` for KV history slabs and, when the model has
    /// recurrent components (`recurrent_granule.is_some()`), a separate pool
    /// at `recurrent_granule` for recurrent-state bank slabs so large
    /// recurrent banks never inflate KV history granules. Both share the one
    /// `PoolClass::State` ledger entry and composite reclaimer, while each
    /// claims its own `CommittedKind::Absent(PoolClass::State)` granule.
    pub fn open_state_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        history_granule: u64,
        recurrent_granule: Option<u64>,
    ) -> Result<(seismic::Pool, Option<seismic::Pool>), OpenPoolError> {
        let mut granules = Vec::with_capacity(1 + usize::from(recurrent_granule.is_some()));
        granules.push(history_granule);
        if let Some(granule) = recurrent_granule {
            granules.push(granule);
        }
        let mut pools = self.open_pools_at(reading, device, contract, PoolClass::State, &granules, device.native_allocations())?;
        let recurrent = if recurrent_granule.is_some() { pools.pop() } else { None };
        let history = pools.pop().expect("history pool");
        Ok((history, recurrent))
    }

    /// Open the load's expert-bank records granule pool(s) under
    /// [`PoolClass::Records`]: one pool per distinct group granule in
    /// `granules` (1 for uniform models), sized with `device.native_allocations()`
    /// (matching both VRAM allocation granularity and Linux 2 MiB large-page
    /// host registration granularity so linked host tiers pack multiple
    /// records per `cuMemHostRegister` block). All pools share the one
    /// `PoolClass::Records` ledger entry and composite reclaimer, while each
    /// claims its own `CommittedKind::Absent(PoolClass::Records)` granule.
    pub fn open_records_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        granules: &[u64],
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        self.open_pools_at(reading, device, contract, PoolClass::Records, granules, device.native_allocations())
    }

    /// Open one or more granule pools of `class` in the store `device` places
    /// `contract` in, one per granule in `granules`, sized with `allocations`:
    /// all pools share one `PoolClass` ledger entry and one composite
    /// [`PoolReclaimer`], while each claims its own
    /// `CommittedKind::Absent(class)` granule.
    fn open_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granules: &[u64],
        allocations: seismic::NativeAllocations,
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        assert!(!granules.is_empty(), "invariant violated: open_pools_at called with no granules");
        let blocks = granules
            .iter()
            .map(|&granule| {
                seismic::block_bytes(seismic::BlockSizing { granule, allocations })
                    .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool blocks: {error:?}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ledger = self.of_contract(device, contract);
        let held = self
            .judged(reading)
            .into_iter()
            .find_map(|(candidate, estimate)| Arc::ptr_eq(&candidate.store, &ledger.store).then_some(estimate))
            .flatten();
        let mut absents = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let absent = self
                .changes()
                .change(|keeping| ledger.claim_at(&keeping.claims(), held, CommittedKind::Absent(class), block.absent))
                .map_err(|short| OpenPoolError::Short {
                    purpose: format!("the {contract:?} store's {class:?} pool"),
                    short,
                })?;
            absents.push(absent);
        }
        let largest_block = NonZeroU64::new(blocks.iter().map(|block| block.held).max().expect("non-empty blocks")).expect("a block holds a granule");
        let mut absents_iter = absents.into_iter();
        let first_absent = absents_iter.next().expect("non-empty absents");
        let first_entries = ledger.pool_block_with_absent(class, largest_block, first_absent);
        // The bank's records continue from the device's carve-out into host
        // RAM where its placement does: its pools' blocks are charged in the
        // store each lands in, each store's ledger keeping its blocks' entry
        // and returning its blocks alone for its own demand. Every other
        // class stays in its contract's first store.
        let beside = (class == PoolClass::Records && !Arc::ptr_eq(&self.device.store, &self.host.store) && continues_into_host(device, contract))
            .then(|| self.host.pool_block_beside(class, largest_block));
        let mut block_entries = vec![first_entries.blocks.clone()];
        block_entries.extend(beside.clone());
        let charges = |absent: Arc<dyn seismic::memory::Entry>| {
            seismic::PoolCharges::apart(&device.charges_in_stores(block_entries.clone()), &device.charges_in(contract, absent))
        };
        let mut pools = Vec::with_capacity(granules.len());
        let first_pool = seismic::Pool::open(&charges(first_entries.absent.clone()), contract, granules[0], blocks[0].bytes)
            .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}")))?;
        pools.push(first_pool);
        for ((&granule, block), absent) in granules[1..].iter().zip(&blocks[1..]).zip(absents_iter) {
            let pool = seismic::Pool::open(&charges(absent.entry()), contract, granule, block.bytes)
                .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}")))?;
            pools.push(pool);
        }
        let mut order: Vec<usize> = (0..pools.len()).collect();
        order.sort_by(|&a, &b| blocks[b].held.cmp(&blocks[a].held).then_with(|| b.cmp(&a)));
        let reclaim_pools: Vec<seismic::WeakPool> = order.into_iter().map(|i| pools[i].downgrade()).collect();
        if beside.is_some() {
            self.host.register_pool_reclaimer(class, Arc::new(PoolReclaimer { pools: reclaim_pools.clone(), store: self.host.store() }));
        }
        ledger.register_pool_reclaimer(class, Arc::new(PoolReclaimer { pools: reclaim_pools, store: ledger.store() }));
        Ok(pools)
    }

    /// The ledger of the store `device` places `contract`'s fixed storage
    /// in: one of these, by construction of the device's ledgers.
    pub fn of_contract(&self, device: &seismic::Device, contract: seismic::Contract) -> &Ledger {
        let store = placed_store(device.topology(), device.info(), contract);
        self.keeping(&store)
            .unwrap_or_else(|| panic!("invariant violated: {contract:?} storage lies in a store the device's ledgers do not keep"))
    }

    /// The ledger of `store`, where these keep one.
    pub fn keeping(&self, store: &seismic::StoreIdentity) -> Option<&Ledger> {
        [Some(&self.device), Some(&self.host), self.reached_host.as_ref()]
            .into_iter()
            .flatten()
            .find(|ledger| ledger.store.identity == *store)
    }

    /// Pre-claimed [`CommittedKind::Measurement`] room for an in-process
    /// measurement on `device` (a tiered load's transfer-queue line, or a
    /// harness ceiling walk beside a loaded domain): claims `demand` via
    /// [`Self::claim`] (synchronously reclaiming backed cache such as bank
    /// slots outside both ledger and backend locks before admitting), and
    /// pairs those claims with the [`seismic::Charges`] that allocate through
    /// them. Any store `demand` places 0 bytes in opens at none. Dropping the
    /// returned [`MeasurementCharges`] releases the peak reservation whole.
    ///
    /// # Panics
    /// Where `device` reaches a store these do not keep: only another
    /// device's would.
    pub fn claim_measurement(
        &self,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<MeasurementCharges, Short> {
        let held = self.changes().back(|claiming| self.claim(&claiming, device, CommittedKind::Measurement, demand))?;
        let charges = device.charges(|store| {
            if let Some(claim) = held.claims.iter().find(|claim| claim.ledger().store.identity == *store) {
                claim.entry()
            } else {
                let ledger = self
                    .keeping(store)
                    .unwrap_or_else(|| panic!("invariant violated: a measurement job's device reaches {store:?}, a store its ledgers do not keep"));
                Arc::new(ledger.growing(CommittedKind::Measurement))
            }
        });
        Ok(MeasurementCharges { charges, _held: held })
    }

    /// The ledger of the store `tier` lies in.
    pub fn of(&self, tier: BankTier) -> &Ledger {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => &self.host,
        }
    }

    /// The claim `load`'s host tier backs its load-time slots in, split from
    /// the load's `weights` ([`Held::split_backing`]): exactly where `load`
    /// holds host slots, as its bank opens with them (`BankCache::opened`),
    /// of the tier's bytes above its floor
    /// ([`crate::planning::ModelLoadPlan::host_tier_bytes`]). Those may be
    /// none: a tier is charged at least its landing reserve, in whole
    /// granules, so its first slots may cost nothing more.
    pub fn host_backing(&self, weights: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<Option<Claim>, String> {
        if load.expert_bank().is_none_or(|bank| bank.host_slots == 0) {
            return Ok(None);
        }
        Ok(Some(weights.split_backing(&self.host, load.host_tier_bytes()?)))
    }

    /// Split the load-time pooled records of `load`'s expert bank and banked
    /// stored tables out of `weights` as [`CommittedKind::Backing`] claims
    /// before `weights` allocates its non-pooled tensors: the pool's entry
    /// allocates their granules (`Holding::Pool`), so non-pooled buffer
    /// rounding and temporary import workspaces never consume the bank's
    /// unallocated record reserve before `ServedBank::new` carves it.
    pub fn split_records(&self, device: &seismic::Device, weights: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let on_bank = bank
            .resident_charge(bank.slots)?
            .checked_add(bank.tables_charge()?)
            .ok_or_else(|| "bank record charge overflows".to_owned())?;
        self.split_bank_backing(device, weights, bank.host().contract(BankTier::Bank), on_bank);
        let on_host = bank.host_charge(0)?;
        if on_host > 0 {
            let backing = weights.split_backing(self.of(BankTier::Host), on_host);
            weights.claims.push(backing);
        }
        Ok(())
    }

    /// Split the pooled records of `load`'s expert bank above its floor out of
    /// `growth` as a [`CommittedKind::Backing`] claim so `ServedBank::new`
    /// carves them cleanly from `Recorded`.
    pub fn split_bank_growth_records(&self, device: &seismic::Device, growth: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let above = bank
            .resident_charge(bank.slots)?
            .checked_sub(bank.resident_charge(bank.floor())?)
            .ok_or_else(|| "bank growth record charge underflows floor".to_owned())?;
        self.split_bank_backing(device, growth, bank.host().contract(BankTier::Bank), above);
        Ok(())
    }

    /// Split `bytes` of the bank's pooled records out of `held` as
    /// [`CommittedKind::Backing`] claims where `held` claimed them: in the
    /// bank tier's store, and, where its records' `contract` continues into
    /// host RAM's store (an APU's carve-out, then its GTT), what that store
    /// left unallocated past it in host RAM's, as the claim itself spilled
    /// ([`Self::placed`]).
    fn split_bank_backing(&self, device: &seismic::Device, held: &mut Held, contract: seismic::Contract, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let bank = self.of(BankTier::Bank);
        let spills = !Arc::ptr_eq(&bank.store, &self.host.store) && continues_into_host(device, contract);
        let first = match spills {
            true => bytes.min(held.unallocated_in(bank)),
            false => bytes,
        };
        let backing = held.split_backing(bank, first);
        held.claims.push(backing);
        if first < bytes {
            let backing = held.split_backing(&self.host, bytes - first);
            held.claims.push(backing);
        }
    }
}

/// Synchronous reclaimer for a granule pool's spare/releasing blocks, held
/// weakly so it never extends the pool's lifetime.
/// A store's ledger's reclaimer of its pools of one class: what their
/// blocks in `store` return, never another store's, as their ledger's
/// demand asks (`seismic::Pool::return_freed_sync_in`).
struct PoolReclaimer {
    pools: Vec<seismic::WeakPool>,
    store: seismic::StoreIdentity,
}

impl CacheReclaimer for PoolReclaimer {
    fn reclaim(&self, need: u64) -> Result<u64, ReclaimError> {
        let mut freed_total = 0u64;
        for weak in &self.pools {
            let remaining = need.saturating_sub(freed_total);
            if remaining == 0 {
                break;
            }
            let Some(pool) = weak.upgrade() else {
                continue;
            };
            let freed = pool
                .return_freed_sync_in(&self.store, remaining)
                .map_err(|error| ReclaimError::Invariant(error.to_string()))?;
            freed_total = freed_total.saturating_add(freed);
        }
        match freed_total {
            0 => Err(ReclaimError::AtFloor),
            freed => Ok(freed),
        }
    }
}

/// Why opening a store's granule pool failed ([`DeviceLedgers::open_pool_at`]).
#[derive(Debug)]
pub enum OpenPoolError {
    /// The pool's store had no room for its absent granule.
    Short { purpose: String, short: Short },
    /// Sizing or backend error while opening the pool.
    Internal(String),
}

impl std::fmt::Display for OpenPoolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short { purpose, short } => {
                let available = short.required.saturating_sub(short.over);
                write!(formatter, "{purpose}: allocation requires {} bytes; {available} bytes available", short.required)
            }
            Self::Internal(reason) => formatter.write_str(reason),
        }
    }
}

/// A store's granule pool's two entries of its ledger ([`Ledger::pool_block`]):
/// its blocks', whose granules its slabs claim and release, and its absent
/// granule's, which no claim takes.
pub struct PoolEntries {
    pub blocks: Arc<dyn seismic::memory::Entry>,
    pub absent: Arc<dyn seismic::memory::Entry>,
}

impl PoolEntries {
    /// The charges a pool of the store `device` places `contract` in is
    /// made through: its blocks to the blocks' entry, its absent granule
    /// to the absent granule's ([`seismic::PoolCharges::apart`]), each
    /// minted for that store alone ([`seismic::Device::charges_in`]).
    ///
    /// # Panics
    /// Where `contract`'s storage lies in another store than these
    /// entries'.
    pub fn charges(self, device: &seismic::Device, contract: seismic::Contract) -> seismic::PoolCharges {
        seismic::PoolCharges::apart(&device.charges_in(contract, self.blocks), &device.charges_in(contract, self.absent))
    }
}

/// What a device's own memory's store grants at a sample, beside host
/// RAM's figures ([`DeviceLedgers::read`]).
#[derive(Clone, Copy, Debug)]
pub enum DeviceGrant {
    /// Host RAM with no separate device ceiling (CPU).
    Host,
    /// macOS unified Metal: host RAM bounded by the kernel wired ceiling,
    /// where the host has one, and `recommendedMaxWorkingSetSize`, optionally
    /// paired with live unallocated working-set headroom (`left`) from
    /// `MTLDevice.currentAllocatedSize` ([`Reading::unified_with_left`]).
    Wired { working_set: u64, left: Option<u64> },
    /// Unified host RAM bounded by a static device ceiling (unified CUDA's
    /// total or usable memory on Linux or Windows), plus any OS-unmanaged
    /// DXGI-dedicated carve-out bytes spanned by the placement.
    HostLimit { limit: u64, dedicated: u64 },
    /// Unified host RAM bounded by a Vulkan heap budget (`left` left of
    /// `capacity` beyond current heap usage), plus any OS-unmanaged
    /// DXGI-dedicated bytes spanned by the placement, `dedicated_left` of
    /// them free at the sample. A carve-out a Linux kernel driver reports is
    /// a store apart ([`Self::CarveOut`]), never merged here.
    HostBudget { capacity: u64, left: u64, dedicated: u64, dedicated_left: u64 },
    /// A store of the device's own: `free` of its `capacity` that its grant
    /// leaves, read in step with what the ledger counts, plus an elastic-cache
    /// reserve kept free for external contexts (e.g. CUDA primary context
    /// creation) without reducing `budget()` or resident admission.
    Own { capacity: u64, free: u64, cache_reserve: u64 },
    /// An APU's carve-out its kernel driver reports, a store apart from
    /// host RAM: `free` of its `capacity` as the driver counts it, read in
    /// step with what the ledger counts, and no paging of its own; host
    /// RAM beside it, the rest of the device's placement, under a Vulkan
    /// heap budget leaving `host_left` of `host_capacity`.
    CarveOut { capacity: u64, free: u64, cache_reserve: u64, host_capacity: u64, host_left: u64 },
}

/// Each store's estimate as one reading of a device's stores left it
/// ([`DeviceLedgers::read`]): a value its holder keeps, so pricing it needs
/// no later state of the ledgers.
#[derive(Clone, Debug)]
pub struct DeviceReading {
    /// The device's own memory's store: host RAM's on unified memory.
    pub(super) device: Estimate,
    /// Host RAM's, where it is a store apart from the device's.
    pub(super) host: Option<Estimate>,
}

impl DeviceReading {
    /// A reading of the two stores' estimates, as a test or fixture sets
    /// them from scripted readings.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn of(device: Estimate, host: Option<Estimate>) -> Self {
        Self { device, host }
    }

    /// The estimates a load prices at this reading once `ledgers` hold
    /// what they hold now ([`Ledger::room_after`] in each store): the
    /// reading's OS figures fixed, and every holding since it, the load's
    /// own claims and other loads' alike, counted. With nothing held
    /// since, each [`Estimate::room`] is the reading's own: the room the
    /// load's plan settles into (`PlanningRoom`), its search and its claims
    /// read, the one authority on room (design §5). Reads no OS figure.
    pub fn room_after(&self, ledgers: &DeviceLedgers) -> LoadEstimate {
        let device = ledgers.device.room_after(&self.device);
        let host = self.host.as_ref().map(|host| ledgers.host.room_after(host));
        LoadEstimate { device, host }
    }
}

impl LoadEstimate {
    /// The room device storage has at this estimate where its placement
    /// continues from the device's store into host RAM's (`continues`: an
    /// APU's carve-out, then its GTT; [`continues_into_host`]): both
    /// stores' room, as its allocations land in the one and then the other.
    /// Elsewhere the device's store's alone. `room` reads one store's.
    pub fn device_storage(&self, continues: bool, room: impl Fn(&Estimate) -> u64) -> u64 {
        let host = self.host.as_ref().filter(|_| continues).map_or(0, &room);
        room(&self.device).saturating_add(host)
    }

    /// The estimate of the store `tier` lies in: the device's own memory's
    /// for the bank, host RAM's for a host tier (the device's on unified
    /// memory, where they are one store).
    pub fn of(&self, tier: BankTier) -> &Estimate {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => self.host.as_ref().unwrap_or(&self.device),
        }
    }
}

/// The estimates a load's room is read from, one per store its device
/// reaches ([`DeviceReading::room_after`]).
#[derive(Clone, Debug)]
pub struct LoadEstimate {
    /// The device's own memory's store, where its state and bank lie: host
    /// RAM's on unified memory.
    pub device: Estimate,
    /// Host RAM's, where it is a store apart from the device's (a discrete
    /// device: its host tier, staging and shared storage); none on unified
    /// memory, where the two are one store and `device` is it.
    pub host: Option<Estimate>,
}

/// Pre-claimed [`CommittedKind::Measurement`] room paired with the
/// [`seismic::Charges`] that allocate through its claims
/// ([`DeviceLedgers::claim_measurement`]). Field order drops `charges` before
/// `_held` releases the peak reservation back to the ledger.
#[must_use]
pub struct MeasurementCharges {
    charges: seismic::Charges,
    _held: Held,
}

impl MeasurementCharges {
    /// Charges allocating through the pre-claimed measurement room.
    pub fn charges(&self) -> &seismic::Charges {
        &self.charges
    }
}

/// A holding's bytes split between the device's store and host RAM's as a
/// guess at the device's room: its allocations land where the backend
/// finds room, not where the guess put them.
struct Split {
    device: seismic::StoreIdentity,
    host: seismic::StoreIdentity,
    on_device: u64,
    on_host: u64,
}

/// The committed claims of one allocation across the stores a device
/// reaches ([`DeviceLedgers::claim`]): every store once, either claimed in
/// (`claims`) or not yet (`unclaimed`), and never of a pooled kind, whose
/// granules its pool's entry allocates. Kept for the life of the
/// allocation; dropped, its bytes are free.
#[must_use]
pub struct Held {
    claims: Vec<Claim>,
    /// Stores the device reaches where this claim initially placed 0 bytes:
    /// opened on demand inside [`Self::allocate`] if an allocation lands there
    /// (such as a discrete GPU's `Contract::Shared` / `Contract::Words` buffer
    /// during program preparation, qualification, or resource allocation).
    unclaimed: Vec<(Ledger, CommittedKind)>,
    /// The bytes it split between the device's store and host RAM's where
    /// their contracts' placement continues from one into the other
    /// ([`DeviceLedgers::placement`]), until its allocation settles them.
    split: Option<Split>,
    /// The changes of the scope its device's ledgers are in: every
    /// allocation through it, and its record, is one of them.
    changes: Arc<Changes>,
}

impl Held {
    /// `make`, the allocation on the owner's thread, as one change
    /// ([`Changes::change`]) in its claim phase (an allocation past its
    /// claim takes cache as a claim does): handed the charges `device`'s
    /// ledger mints from this holding ([`seismic::Device::charges`]), every
    /// allocation it makes in a store the device reaches is charged to this
    /// holding's non-pooled claim there, at its exact bytes, as Seismic
    /// makes it.
    ///
    /// This is the only way an allocation is charged to a holding: the
    /// charges name a claim in every store the device reaches, those this
    /// holding placed no bytes in included (opened at none, kept only
    /// where an allocation landed), so no allocation it makes goes
    /// uncharged. `make` is lent them, which are not `Clone`, for the
    /// change alone: nothing it returns holds them, so nothing allocates
    /// through them after the change ends (what allocates later is handed
    /// its charges at that call).
    ///
    /// # Panics
    /// Where `device` reaches a store its ledgers do not keep: a holding
    /// covers every store of the device its ledgers were opened for
    /// ([`DeviceLedgers::claim`]), so only another device's would.
    pub fn allocate<T>(&mut self, device: &seismic::Device, make: impl FnOnce(&seismic::Charges) -> T) -> T {
        let changes = self.changes.clone();
        changes.change(|keeping| {
            let _claiming = keeping.claims();
            let mut extra: Vec<Claim> = self
                .unclaimed
                .iter()
                .map(|(ledger, kind)| {
                    let id = ledger.state().insert(Holding::Committed(*kind), 0);
                    Claim::held(ledger.clone(), id, *kind)
                })
                .collect();
            let before: Vec<(seismic::StoreIdentity, u64)> = self.claims.iter().chain(extra.iter()).map(|claim| (claim.store(), claim.bytes())).collect();
            let charges = device.charges(|store| {
                self.claims
                    .iter()
                    .chain(extra.iter())
                    .find(|claim| claim.ledger().store.identity == *store)
                    .unwrap_or_else(|| panic!("invariant violated: a holding names no claim in {store:?}, a store its device reaches"))
                    .entry()
            });
            let outcome = make(&charges);
            drop(charges);
            let mut retained = Vec::new();
            for (claim, slot) in extra.drain(..).zip(std::mem::take(&mut self.unclaimed)) {
                if claim.allocated_bytes() > 0 || claim.bytes() > 0 {
                    self.claims.push(claim);
                } else {
                    drop(claim);
                    retained.push(slot);
                }
            }
            self.unclaimed = retained;
            if let Some(split) = self.split.take() {
                self.settle(&split, &before);
            }
            outcome
        })
    }

    /// The split settled where the allocation landed: what one store's
    /// claim grew past its bytes, the bytes the guess put in the other
    /// store landed here instead, so that other store's claim sheds as many
    /// of its unallocated bytes, no more than the guess put there. A claim
    /// then holds no bytes for an allocation that landed in another store,
    /// and turns cache whole as its holder idles it ([`Claim::into_cache`]).
    fn settle(&mut self, split: &Split, before: &[(seismic::StoreIdentity, u64)]) {
        let grew = |claims: &[Claim], store: &seismic::StoreIdentity| -> u64 {
            let was = before.iter().find(|(at, _)| at == store).map_or(0, |(_, bytes)| *bytes);
            claims.iter().find(|claim| claim.store() == *store).map_or(0, |claim| claim.bytes().saturating_sub(was))
        };
        let moved = [(split.host.clone(), grew(&self.claims, &split.device).min(split.on_host)), (split.device.clone(), grew(&self.claims, &split.host).min(split.on_device))];
        for (store, moved) in moved {
            if let Some(claim) = self.claims.iter_mut().find(|claim| claim.store() == store) {
                let shed = moved.min(claim.unallocated());
                claim.shed(shed);
            }
        }
    }

    /// The claims, one per store.
    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    /// The claims, to keep for the life of the allocation.
    pub fn into_claims(self) -> Vec<Claim> {
        self.claims
    }

    /// The bytes claimed in `store`.
    pub fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.claims.iter().filter(|claim| claim.ledger().store.identity == *store).map(Claim::bytes).sum()
    }

    /// The bytes claimed in `ledger`'s store that none has allocated yet.
    pub fn unallocated_in(&self, ledger: &Ledger) -> u64 {
        self.claims.iter().filter(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)).map(Claim::unallocated).sum()
    }

    /// Split off `bytes` claimed in `ledger`'s store, before any is
    /// allocated, as a [`CommittedKind::Backing`] claim: memory the
    /// allocation backs after the rest is made (a host tier backed to its
    /// load-time slots, which its bank allocates as each slot backs). An
    /// allocation claiming nothing there claims no bytes there, and splits
    /// off a backing of none.
    ///
    /// # Panics
    /// Where it claimed fewer unallocated bytes there.
    pub fn split_backing(&mut self, ledger: &Ledger, bytes: u64) -> Claim {
        match self.claims.iter_mut().find(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)) {
            Some(claim) => claim.split_backing(bytes),
            None => {
                assert_eq!(bytes, 0, "invariant violated: a backing split from an allocation claiming nothing in {:?}", ledger.store.identity);
                let kind = CommittedKind::Backing(PoolClass::Records);
                let id = ledger.state().insert(Holding::Committed(kind), 0);
                Claim::held(ledger.clone(), id, kind)
            }
        }
    }
}

/// `free`, on the owner's thread, the free of what `claims` hold, and their
/// release, as one change ([`Changes::change`]); with no claims there is no
/// record to make.
pub fn free<R>(claims: Vec<Claim>, free: impl FnOnce() -> R) -> R {
    let Some(changes) = claims.first().map(|claim| claim.ledger().store.changes.clone()) else {
        return free();
    };
    changes.change(|_| {
        let freed = free();
        drop(claims);
        freed
    })
}

/// What a load allocated as it started: each allocation's claim, its exact
/// bytes charged to it by Seismic as it was made ([`Held::allocate`]), held
/// for the domain's life. The arena's allocations are claimed as
/// [`CommittedKind::Arena`] and gathered into its claim
/// ([`Self::claim_arena`]); the pooled holdings the load's granules back are
/// carved from the load's headroom ([`Self::carve`]), their granules the
/// pool entry's allocation. Nothing is recorded at first.
#[derive(Default)]
pub struct Recorded {
    claims: Vec<Claim>,
}

impl Recorded {

    /// `held`, an allocation the load made as it started, joins the record.
    ///
    /// # Panics
    /// Where it is not a load's, the arena's or the state tables'
    /// allocation.
    pub fn record(&mut self, held: Held) {
        for claim in held.claims {
            assert!(
                matches!(
                    claim.kind(),
                    CommittedKind::Load
                        | CommittedKind::Arena
                        | CommittedKind::StateTables
                        | CommittedKind::Backing(PoolClass::Records)
                ),
                "invariant violated: a load records only its own, its arena's, its state tables' and its record backings' allocations, not {:?}",
                claim.kind()
            );
            self.claims.push(claim);
        }
    }

    /// `bytes` of the load's claims in `store` as a pooled holding of
    /// `kind`: bytes the load was admitted for that its claims never
    /// allocated, which the store's pool backs as granules of its own
    /// allocation. Never admitted again.
    ///
    /// # Panics
    /// For a kind the pool does not back, whose bytes are charged where they
    /// are allocated; or where the load's claims there leave fewer bytes
    /// unallocated.
    /// The bytes of the load's claims in `store` its allocations left
    /// unallocated: what [`Self::carve`] can carve there.
    pub fn unallocated(&self, store: &seismic::StoreIdentity) -> u64 {
        self.claims
            .iter()
            .filter(|claim| {
                matches!(claim.kind(), CommittedKind::Backing(PoolClass::Records) | CommittedKind::Load) && claim.ledger().store.identity == *store
            })
            .map(|claim| {
                let entry = *claim.ledger().state().entry(claim.id());
                entry.bytes - entry.allocated
            })
            .sum()
    }

    pub fn carve(&mut self, store: &seismic::StoreIdentity, kind: CommittedKind, bytes: u64) -> Claim {
        assert!(Holding::Committed(kind).pooled(), "invariant violated: {kind:?} is charged where it is allocated, never carved");
        let mut left = bytes;
        let mut ledger = self
            .claims
            .iter()
            .find(|claim| claim.ledger().store.identity == *store)
            .map(|claim| claim.ledger().clone());
        for source in [CommittedKind::Backing(PoolClass::Records), CommittedKind::Load] {
            for claim in self
                .claims
                .iter()
                .filter(|claim| claim.kind() == source && claim.ledger().store.identity == *store)
            {
                let mut state = claim.ledger().state();
                let entry = *state.entry(claim.id());
                let taken = left.min(entry.bytes - entry.allocated);
                state.resize(claim.id(), entry.bytes - taken);
                left -= taken;
                ledger.get_or_insert_with(|| claim.ledger().clone());
            }
        }
        assert_eq!(left, 0, "invariant violated: a holding carves {bytes} bytes of a load's unallocated bytes in {store:?}");
        self.claims
            .retain(|claim| !(claim.kind() == CommittedKind::Backing(PoolClass::Records) && claim.bytes() == 0));
        let ledger = ledger.unwrap_or_else(|| panic!("invariant violated: a load records nothing in {store:?}"));
        let id = ledger.state().insert(Holding::Committed(kind), bytes);
        Claim::held(ledger, id, kind)
    }

    /// The arena's claim: the [`CommittedKind::Arena`] allocations the load
    /// recorded in `ledger`'s store, its graph scratch and bound constants,
    /// each holding exactly what its allocations charged
    /// ([`Claim::fit_allocated`]). A group's class beyond one place is
    /// claimed as the group opens, never here.
    pub fn claim_arena(&mut self, ledger: &Ledger, mut reserve: u64) -> ArenaClaim {
        let store = ledger.store();
        let (mut arena, rest): (Vec<Claim>, Vec<Claim>) = std::mem::take(&mut self.claims)
            .into_iter()
            .partition(|claim| claim.kind() == CommittedKind::Arena && claim.ledger().store.identity == store);
        self.claims = rest;
        for claim in &mut arena {
            let kept = claim.fit_allocated_with_reserve(reserve);
            reserve = reserve.saturating_sub(kept);
        }
        ArenaClaim::of(arena)
    }

    /// The record's claims, held for the domain's life.
    pub fn into_claims(self) -> Vec<Claim> {
        self.claims
    }
}

/// Resolve the [`DeviceGrant`] for `executor`'s `DeviceOnly` placement at
/// `sample`.
///
/// Unified devices on Windows with DXGI-reported dedicated memory (e.g. Intel
/// Arc 140V reporting a 128 MiB compatibility carve-out, or AMD Strix Halo
/// reporting a 96 GB BIOS carve-out) place `DeviceOnly` across two paths:
/// `[DeviceMemory(dedicated), HostRam(total - dedicated)]`, both carrying the
/// same unified [`seismic::GrantKind`]. Summing grants across every path in the
/// placement gives the full unified grant capacity rather than only Path 0's
/// dedicated carve-out, and records the OS-unmanaged `dedicated` carve-out so
/// [`Reading::with_dedicated`] restores it alongside `GlobalMemoryStatusEx`.
pub(crate) fn device_grant(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    sample: &Sample,
) -> DeviceGrant {
    let path_ids = executor.paths(seismic::Contract::DeviceOnly);
    let first = path_ids
        .first()
        .and_then(|path| topology.access_path(*path))
        .expect("an opened device places device storage");
    let grant_from_status = || match sample.status().grant_left(first) {
        Some(Ok(left)) => left.value,
        Some(Err(error)) => panic!("invariant violated: {} read no grant of its own memory: {error}", executor.selector()),
        None => panic!("invariant violated: an opened device whose memory is its own reports no grant"),
    };
    let unified_totals = |expected: seismic::GrantKind| -> (u64, u64) {
        let mut total = 0u64;
        let mut dedicated = 0u64;
        for id in path_ids {
            let path = topology
                .access_path(*id)
                .expect("a placement's path belongs to its topology");
            let grant = path
                .grant()
                .expect("invariant violated: a unified placement mixes granted and ungranted paths");
            assert_eq!(
                grant.kind, expected,
                "invariant violated: a unified placement mixes grant kinds ({expected:?} vs {:?})",
                grant.kind
            );
            total = total.saturating_add(grant.bytes.value);
            if matches!(
                topology.store(path.store()).expect("a path's store is of its revision").kind(),
                seismic::StoreKind::DeviceMemory(_)
            ) {
                dedicated = dedicated.saturating_add(grant.bytes.value);
            }
        }
        (total, dedicated)
    };
    if carve_out(topology, first) {
        let capacity = topology.store(first.store()).expect("a path's store is of its revision").capacity().value;
        // A sample of no executor (a scripted one) reads no grant: the
        // carve-out and host RAM beside it read whole.
        let read = |path: &seismic::AccessPath| match sample.status().sample.executors.contains(&path.executor()) {
            true => sample.status().grant_left(path),
            false => None,
        };
        let free = match read(first) {
            Some(Ok(left)) => left.value.min(capacity),
            Some(Err(error)) => panic!("invariant violated: {} read no grant of its carve-out: {error}", executor.selector()),
            None => capacity,
        };
        let host = path_ids
            .get(1)
            .and_then(|path| topology.access_path(*path))
            .filter(|path| path.store() == topology.host_ram().id())
            .unwrap_or_else(|| panic!("invariant violated: {}'s placement leaves its carve-out for no host RAM", executor.selector()));
        let host_capacity = host.grant().map_or(0, |grant| grant.bytes.value);
        let host_left = match read(host) {
            Some(Ok(left)) => left.value.min(host_capacity),
            Some(Err(error)) => panic!("invariant violated: {} read no grant of host RAM beside its carve-out: {error}", executor.selector()),
            None => host_capacity,
        };
        let cache_reserve = match executor.backend() {
            seismic::BackendName::Vulkan => crate::memory::supply::device_cache_reserve(capacity),
            _ => 0,
        };
        return DeviceGrant::CarveOut { capacity, free, cache_reserve, host_capacity, host_left };
    }
    match first.grant() {
        None => DeviceGrant::Host,
        Some(grant) => match grant.kind {
            seismic::GrantKind::Wired => {
                let (working_set, _) = unified_totals(seismic::GrantKind::Wired);
                let left = path_ids
                    .iter()
                    .map(|id| {
                        let path = topology.access_path(*id).expect("a placement's path belongs to its topology");
                        sample.status().grant_left(path).and_then(Result::ok).map(|reported| reported.value)
                    })
                    .try_fold(0u64, |acc, left| left.map(|bytes| acc.saturating_add(bytes)));
                DeviceGrant::Wired { working_set, left }
            }
            seismic::GrantKind::HostLimit => {
                let (limit, dedicated) = unified_totals(seismic::GrantKind::HostLimit);
                DeviceGrant::HostLimit { limit, dedicated }
            }
            seismic::GrantKind::HostBudget => {
                let (capacity, dedicated) = unified_totals(seismic::GrantKind::HostBudget);
                let dedicated_left = dedicated_left(topology, path_ids, sample).map_or(dedicated, |left| left.min(dedicated));
                let left = sample
                    .grant
                    .unwrap_or_else(|| panic!("invariant violated: {} read no grant with its usage", executor.selector()))
                    .left
                    .min(capacity);
                DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left }
            }
            seismic::GrantKind::DeviceUnopened => {
                let store_id = first.store();
                let capacity = topology.store(store_id).expect("a path's store is of its revision").capacity().value;
                let free = sample.grant.map_or_else(grant_from_status, |grant| grant.left);
                let cache_reserve = match executor.backend() {
                    seismic::BackendName::Cuda => record_cuda_unopened_free(store_id, free),
                    seismic::BackendName::Vulkan => {
                        crate::memory::supply::device_cache_reserve(capacity)
                    }
                    _ => 0,
                };
                DeviceGrant::Own { capacity, free, cache_reserve }
            }
            seismic::GrantKind::DeviceOpened => {
                let store_id = first.store();
                let store_capacity = topology.store(store_id).expect("a path's store is of its revision").capacity().value;
                let capacity = match grant.bytes.by {
                    seismic::ReportedBy::DxgiLocalBudget => store_capacity.min(grant.bytes.value),
                    _ => store_capacity,
                };
                let free = grant_from_status().min(capacity);
                let cache_reserve = match executor.backend() {
                    seismic::BackendName::Cuda => measure_cuda_opened_reserve(store_id, free, capacity),
                    seismic::BackendName::Vulkan => {
                        crate::memory::supply::device_cache_reserve(capacity)
                    }
                    _ => 0,
                };
                DeviceGrant::Own { capacity, free, cache_reserve }
            }
        },
    }
}

/// What the live sample leaves of the placement's device-dedicated paths
/// (a carve-out the OS does not manage), summed: their grants less what the
/// process uses of the device's heaps, attributed to them first. Only the
/// sample shows what of a carve-out is in use: host RAM's counters never
/// do, so without it a full carve-out reads as free supply and hides what
/// others use of host RAM. None where a path reports no live grant (a
/// scripted sample), and the carve-out reads free as before.
fn dedicated_left(topology: &seismic::DeviceTopology, path_ids: &[seismic::AccessPathId], sample: &Sample) -> Option<u64> {
    let status = sample.status();
    path_ids
        .iter()
        .map(|id| topology.access_path(*id).expect("a placement's path belongs to its topology"))
        .filter(|path| {
            matches!(
                topology.store(path.store()).expect("a path's store is of its revision").kind(),
                seismic::StoreKind::DeviceMemory(_)
            )
        })
        .map(|path| match status.sample.executors.contains(&path.executor()) {
            true => status.grant_left(path).and_then(Result::ok).map(|left| left.value),
            false => None,
        })
        .try_fold(0u64, |sum, left| left.map(|bytes| sum.saturating_add(bytes)))
}

#[derive(Clone, Copy, Default)]
struct CudaCtxTrack {
    unopened_free: Option<u64>,
    measured_reserve: Option<u64>,
}

fn cuda_ctx_tracker() -> &'static std::sync::Mutex<std::collections::HashMap<seismic::StoreId, CudaCtxTrack>> {
    static TRACKER: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<seismic::StoreId, CudaCtxTrack>>,
    > = std::sync::OnceLock::new();
    TRACKER.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn record_cuda_unopened_free(store: seismic::StoreId, free: u64) -> u64 {
    let mut map = cuda_ctx_tracker().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(store).or_default();
    if entry.measured_reserve.is_none() {
        entry.unopened_free = Some(free);
    }
    entry.measured_reserve.unwrap_or(0)
}

fn measure_cuda_opened_reserve(store: seismic::StoreId, free_after: u64, capacity: u64) -> u64 {
    let mut map = cuda_ctx_tracker().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(store).or_default();
    *entry.measured_reserve.get_or_insert_with(|| {
        crate::memory::supply::cuda_primary_ctx_reserve(entry.unopened_free, free_after, capacity)
    })
}

/// Whether `device`'s storage and host RAM share host RAM's ceiling: its
/// placement reaches host RAM, on unified memory as its one store and on an
/// APU whose carve-out is a store apart after the carve-out. A discrete
/// device's memory is apart from host RAM's. The one rule a search's room
/// states it by ([`crate::RoomNow::host_shared`]).
pub(crate) fn shares_host(device: &seismic::Device) -> bool {
    executor_shares_host(device.topology(), device.info())
}

/// [`shares_host`] of `executor` of `topology`, opened or not: device
/// storage's placement reaches the store shared memory lies in
/// (`seismic::DeviceTopology::shared_ranges_lie_in_device_memory`), one
/// store on unified memory, and on an APU whose carve-out is a store apart,
/// host RAM after the carve-out.
fn executor_shares_host(topology: &seismic::DeviceTopology, executor: &seismic::Executor) -> bool {
    topology.shared_ranges_lie_in_device_memory(executor)
}

/// Of `stores`, the one whose holdings exceed its limit the more
/// ([`Estimate::excess`]): the store a shrink of what spans them relieves,
/// whose blocks it returns. None where none is over.
pub(crate) fn pressed(stores: [&Ledger; 2]) -> Option<seismic::StoreIdentity> {
    stores
        .into_iter()
        .map(|ledger| (ledger.estimate().excess(false), ledger.store()))
        .filter(|(excess, _)| *excess > 0)
        .max_by_key(|(excess, _)| *excess)
        .map(|(_, store)| store)
}

/// Whether `device`'s placement of `contract` continues from its first
/// store into host RAM: an APU whose carve-out is a store apart, whose
/// device storage lands in host RAM once the carve-out is full.
pub(crate) fn continues_into_host(device: &seismic::Device, contract: seismic::Contract) -> bool {
    executor_continues_into_host(device.topology(), device.info(), contract)
}

/// [`continues_into_host`] of `executor` of `topology`, opened or not.
pub(crate) fn executor_continues_into_host(topology: &seismic::DeviceTopology, executor: &seismic::Executor, contract: seismic::Contract) -> bool {
    let host_ram = topology.host_ram().id();
    let first = executor.paths(contract).first().and_then(|path| topology.access_path(*path)).map(|path| path.store());
    first.is_some_and(|first| first != host_ram)
        && executor.paths(contract).iter().skip(1).filter_map(|path| topology.access_path(*path)).any(|path| path.store() == host_ram)
}

/// Whether `path` reaches an APU's carve-out its kernel driver reports
/// (`seismic::ReportedBy::DriverCarveOut`): a store of the device's apart
/// from host RAM, granted as host-class memory.
fn carve_out(topology: &seismic::DeviceTopology, path: &seismic::AccessPath) -> bool {
    let store = topology.store(path.store()).expect("a path's store is of its revision");
    matches!(store.kind(), seismic::StoreKind::DeviceMemory(_)) && store.capacity().by == seismic::ReportedBy::DriverCarveOut
}

/// The store `device` places `contract`'s fixed storage in.
fn placed_store(topology: &seismic::DeviceTopology, executor: &seismic::Executor, contract: seismic::Contract) -> seismic::StoreIdentity {
    executor
        .paths(contract)
        .first()
        .and_then(|path| topology.access_path(*path))
        .and_then(|path| topology.store_identity(path.store()))
        .expect("an opened device places device, upload and shared storage")
}

/// The lag of a device store's grant behind what the ledger counts of it: none.
const IN_STEP: seismic::Lag = seismic::Lag {
    release: std::time::Duration::ZERO,
    growth: std::time::Duration::ZERO,
};

/// How late a change of the process's shows in a reading of `store`, one
/// a device's ledgers keep, the lag [`DeviceLedgers::read`] reads it at:
/// host RAM's (unified memory's included) by the host's own mechanisms,
/// `host`'s lag ([`Reading::host`]); a device store whose memory is its own
/// in the next reading, its grant read in step with the change
/// (`IN_STEP`). A change made at `t` shows in a reading taken at or past
/// `t + λ` of its direction (`memory::journal`).
///
/// # Panics
/// For a volume: no ledger keeps one.
pub fn own_lag(store: &seismic::StoreIdentity, host: &seismic::HostSample) -> seismic::Lag {
    match store {
        seismic::StoreIdentity::HostRam => host.lag,
        seismic::StoreIdentity::DeviceMemory(_) => IN_STEP,
        seismic::StoreIdentity::Volume(_) => panic!("invariant violated: a volume's changes are read into no ledger"),
    }
}

#[cfg(test)]
mod tests {
    use super::{device_grant, executor_shares_host, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
    use seismic::fixtures::{
        recorded, LUNAR_LAKE_WINDOWS_DEDICATED, LUNAR_LAKE_WINDOWS_HEAP, LUNAR_LAKE_WINDOWS_HOST,
        STRIX_HALO_WINDOWS_DEDICATED, STRIX_HALO_WINDOWS_HEAPS, STRIX_HALO_WINDOWS_HOST,
    };
    use seismic::{Availability, BackendName, Contract, GrantKind};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn windows_host_sample(total: u64, free: u64) -> seismic::HostSample {
        let at = Instant::now();
        seismic::HostSample {
            at,
            page_bytes: 4_096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(free).expect("bytes fit i64"),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 128 << 20,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            swapped_out: None,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        }
    }

    /// Windows 11 Intel Arc 140V (Lunar Lake iGPU, #275): DXGI reports a 128 MiB
    /// compatibility dedicated carve-out while Vulkan exposes a ~18 GiB unified
    /// heap. `device_grant` must sum both placement paths (`DeviceMemory` +
    /// `HostRam`) instead of clamping `HostBudget` to Path 0's 128 MiB.
    #[test]
    fn windows_lunar_lake_igpu_reads_full_shared_heap_grant_not_128mb_dedicated() {
        let topology = recorded::lunar_lake_windows();
        let vulkan = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Vulkan)
            .expect("Lunar Lake Windows Vulkan executor");
        assert!(executor_shares_host(&topology, vulkan));
        assert_eq!(vulkan.paths(Contract::DeviceOnly).len(), 2);

        let scope = Ledgers::new();
        let mut sample = Sample::scripted(
            scope.changes(),
            windows_host_sample(LUNAR_LAKE_WINDOWS_HOST, 24 * seismic::fixtures::GB),
        );
        let live_left = 16 * seismic::fixtures::GB;
        sample.grant = Some(seismic::memory::Grant { left: live_left });

        let grant = device_grant(&topology, vulkan, &sample);
        match grant {
            DeviceGrant::HostBudget { capacity, left, dedicated, .. } => {
                assert_eq!(capacity, LUNAR_LAKE_WINDOWS_HEAP);
                assert_eq!(left, live_left);
                assert_eq!(dedicated, LUNAR_LAKE_WINDOWS_DEDICATED);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        let (_, reading) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, grant);
        assert_eq!(reading.device.capacity(), LUNAR_LAKE_WINDOWS_HEAP);
        assert_eq!(reading.device.budget(), live_left);
    }

    /// Windows 11 AMD Strix Halo (96 GB BIOS carve-out + 32 GB Windows RAM,
    /// 110 GB Vulkan heaps): `device_grant` sums both paths (`96 GB + 14 GB`)
    /// and restores the 96 GB OS-unmanaged carve-out via `with_dedicated`, so
    /// capacity is 110 GB rather than being capped at 32 GB `WindowsTotalPhys`
    /// or 96 GB Path 0.
    #[test]
    fn windows_strix_halo_reads_full_dedicated_plus_shared_grant() {
        let topology = recorded::strix_halo_windows();
        let vulkan = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Vulkan)
            .expect("Strix Halo Windows Vulkan executor");
        assert!(executor_shares_host(&topology, vulkan));

        let expected_total: u64 = STRIX_HALO_WINDOWS_HEAPS.iter().sum();
        let scope = Ledgers::new();
        let mut sample = Sample::scripted(
            scope.changes(),
            windows_host_sample(STRIX_HALO_WINDOWS_HOST, 20 * seismic::fixtures::GB),
        );
        let live_left = 100 * seismic::fixtures::GB;
        sample.grant = Some(seismic::memory::Grant { left: live_left });

        let grant = device_grant(&topology, vulkan, &sample);
        match grant {
            DeviceGrant::HostBudget { capacity, left, dedicated, .. } => {
                assert_eq!(capacity, expected_total);
                assert_eq!(left, live_left);
                assert_eq!(dedicated, STRIX_HALO_WINDOWS_DEDICATED);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        let (_, reading) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, grant);
        assert_eq!(reading.device.capacity(), expected_total);
        assert_eq!(reading.device.budget(), live_left);
    }

    /// Strix Halo on Linux with a 64 GiB carve-out amdgpu reports: its
    /// carve-out and host RAM are two stores, read apart. The carve-out
    /// reads as device memory, no paging of its own, so no boundary caps
    /// it; host RAM reads with its paging, and others' swap-out under
    /// scarce free memory sets its boundary B alone. No carve-out is merged into host RAM's reading.
    #[test]
    fn a_carve_out_apu_reads_two_stores_and_host_pressure_caps_host_ram_alone() {
        use crate::memory::ledger::{CacheKind, PoolClass};
        const GB: u64 = seismic::fixtures::GB;
        let topology = recorded::strix_halo_linux_carve_out();
        let vulkan = topology.executors().iter().find(|exec| exec.backend() == BackendName::Vulkan).expect("its Vulkan executor");
        assert!(executor_shares_host(&topology, vulkan), "device storage continues into host RAM");
        let carve_out = topology.store(topology.access_path(vulkan.paths(Contract::DeviceOnly)[0]).unwrap().store()).unwrap();
        let carve_out_identity = topology.store_identity(carve_out.id()).unwrap();
        let scope = Ledgers::new();
        let at = Instant::now();
        let sample_at = |at: Instant, swapped: u64, free: u64| {
            let mut host = windows_host_sample(64 * GB, free);
            host.at = at;
            host.counted.at = at;
            host.swapped_out = Some(swapped);
            Sample::scripted(scope.changes(), host)
        };
        let sample = sample_at(at, 0, 6 * GB);
        let grant = device_grant(&topology, vulkan, &sample);
        let host_capacity = match grant {
            DeviceGrant::CarveOut { capacity, free, cache_reserve, host_capacity, host_left } => {
                assert_eq!(capacity, seismic::fixtures::STRIX_HALO_CARVE_OUT);
                assert_eq!(cache_reserve, crate::memory::supply::device_cache_reserve(capacity), "the carve-out keeps its driver's working room from the bank");
                assert_eq!(free, capacity, "a scripted sample reads the carve-out whole");
                assert_eq!(host_left, host_capacity);
                host_capacity
            }
            other => panic!("expected the carve-out's grant, got {other:?}"),
        };
        assert!(host_capacity > 0);
        let (ledgers, reading) = DeviceLedgers::apart_in(&scope, carve_out_identity.clone(), Arc::new(LoadShape { stores: Vec::new() })).read_granted(&sample, grant);
        assert_eq!(reading.device.capacity(), seismic::fixtures::STRIX_HALO_CARVE_OUT, "the carve-out is no host RAM");
        let host = reading.host.as_ref().expect("host RAM is a store apart");
        assert!(host.capacity() <= 64 * GB, "host RAM's reading holds no carve-out");
        // The bank's records in both stores, above their floors.
        let block = std::num::NonZeroU64::new(GB / 4).unwrap();
        let _device_pool = ledgers.device().pool_block(PoolClass::Records, block);
        let _host_pool = ledgers.host().pool_block(PoolClass::Records, block);
        let _device_cache = ledgers.device().cached(CacheKind::Bank, 20 * GB).expect("the carve-out holds it");
        let _host_cache = ledgers.host().cached(CacheKind::Bank, 4 * GB).expect("host RAM holds it");
        // Others lose 1 GiB to swap within one step while free memory is
        // scarce: host RAM's boundary yields; the carve-out's has none.
        let pages = GB / 4_096;
        for (step, swapped) in [(1, 0), (2, pages)] {
            let sample = sample_at(at + Duration::from_millis(100 * step), swapped, GB / 8);
            let grant = device_grant(&topology, vulkan, &sample);
            ledgers.read_granted(&sample, grant);
        }
        assert!(ledgers.host().estimate().cap().is_some(), "others' swap-out sets host RAM's boundary");
        assert_eq!(ledgers.device().estimate().cap(), None, "the carve-out has no boundary");
    }

    /// The live budget a carve-out APU's load plans against (the 2026-12-02
    /// regression: GLM planned 79 bank slots against the carve-out's 68.6 GB
    /// alone, not ~360 against the carve-out and host RAM): device storage
    /// continues from the carve-out into host RAM, so its room is both
    /// stores', as the merged store's was, and so is the search's room and
    /// the import's.
    #[test]
    fn a_carve_out_apus_load_plans_against_both_stores_room() {
        const GB: u64 = seismic::fixtures::GB;
        let topology = recorded::strix_halo_linux_carve_out();
        let vulkan = topology.executors().iter().find(|exec| exec.backend() == BackendName::Vulkan).expect("its Vulkan executor");
        let carve_out = topology.store_identity(topology.access_path(vulkan.paths(Contract::DeviceOnly)[0]).unwrap().store()).unwrap();
        let scope = Ledgers::new();
        let mut host = windows_host_sample(64 * GB, 30 * GB);
        host.swapped_out = Some(0);
        let sample = Sample::scripted(scope.changes(), host);
        let (ledgers, reading) = DeviceLedgers::apart_in(&scope, carve_out, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, device_grant(&topology, vulkan, &sample));
        let at = reading.room_after(&ledgers);
        let (carve_out_room, host_room) = (at.device.room(), at.host.as_ref().expect("host RAM apart").room());
        assert!(host_room > 20 * GB, "host RAM has room: {host_room}");
        let budget = crate::planning::MemoryBudget::live_ledger(&topology, vulkan, &reading, &ledgers, 0);
        assert_eq!(budget.device.available, carve_out_room + host_room, "device storage spans both stores");
        assert!(budget.device.available > seismic::fixtures::STRIX_HALO_CARVE_OUT, "never the carve-out alone");
        assert!(budget.host.is_none(), "host RAM is device storage's, no staging store apart");
    }

    /// A carve-out APU's ledgers after others lost 1 GiB to swap with free
    /// memory scarce, its bank
    /// holding `in_carve_out` bytes in the carve-out and `in_host` in host
    /// RAM beside 4 GiB of host RAM's other cache, and the derived target
    /// of a bank of 1 GiB slots holding both, over host RAM's boundary.
    fn derived_under_host_pressure(in_carve_out: u64, in_host: u64) -> (u64, u64) {
        derived_under_host_pressure_taken(in_carve_out, in_host, 0)
    }

    /// [`derived_under_host_pressure`], an admission's claim in the carve-out
    /// having taken `taken` bytes of the bank's cache there before the bank
    /// shed them (they are what it owes claims, not what pressure cuts).
    fn derived_under_host_pressure_taken(in_carve_out: u64, in_host: u64, taken: u64) -> (u64, u64) {
        use crate::experts::derived::{derive, BankShape, HoldingTarget};
        use crate::memory::ledger::{CacheKind, PoolClass};
        const GB: u64 = seismic::fixtures::GB;
        let topology = recorded::strix_halo_linux_carve_out();
        let vulkan = topology.executors().iter().find(|exec| exec.backend() == BackendName::Vulkan).expect("its Vulkan executor");
        let carve_out = topology.store_identity(topology.access_path(vulkan.paths(Contract::DeviceOnly)[0]).unwrap().store()).unwrap();
        let scope = Ledgers::new();
        let at = Instant::now();
        let sample_at = |at: Instant, swapped: u64, free: u64| {
            let mut host = windows_host_sample(64 * GB, free);
            host.at = at;
            host.counted.at = at;
            host.swapped_out = Some(swapped);
            Sample::scripted(scope.changes(), host)
        };
        let sample = sample_at(at, 0, 30 * GB);
        let (ledgers, _) = DeviceLedgers::apart_in(&scope, carve_out, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, device_grant(&topology, vulkan, &sample));
        let block = std::num::NonZeroU64::new(GB).unwrap();
        let _pools = (ledgers.device().pool_block(PoolClass::Records, block), ledgers.host().pool_block(PoolClass::Records, block));
        let _carve_out = ledgers.device().cached(CacheKind::Bank, in_carve_out).expect("the carve-out holds it");
        let _host = (in_host > 0).then(|| ledgers.host().cached(CacheKind::Bank, in_host).expect("host RAM holds it"));
        let _other = ledgers.host().cached(CacheKind::Vision, 4 * GB).expect("host RAM holds it");
        for (step, swapped) in [(1, 0), (2, GB / 4_096)] {
            let sample = sample_at(at + Duration::from_millis(100 * step), swapped, GB / 8);
            ledgers.read_granted(&sample, device_grant(&topology, vulkan, &sample));
        }
        assert!(ledgers.host().estimate().cap().is_some(), "host RAM is under its boundary");
        let _admission = (taken > 0).then(|| {
            let device = ledgers.device();
            let claim = device
                .change(|keeping| device.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, taken))
                .expect("the admission takes the bank's cache");
            assert!(device.estimate().hold_room() < in_carve_out, "the claim took the carve-out's room from the bank");
            assert_eq!(device.estimate().excess(false), 0, "the carve-out is within its limit");
            claim
        });
        let slots = (in_carve_out + in_host) / GB;
        let targets = [HoldingTarget {
            holding: crate::BankHolding::Experts,
            tier: crate::planning::BankTier::Bank,
            continues: Some((seismic::StoreIdentity::HostRam, in_host)),
            at: slots,
            owed: 0,
            prefill_reserve: 0,
            shape: BankShape::new(GB, 0, 128, 128),
            charge: Box::new(|slots| slots * GB),
        }];
        let target = derive(&ledgers, &targets)[0].1;
        (slots, target)
    }

    /// The store a shrink of an APU's bank returns blocks of
    /// ([`pressed`], `BankCache::pressed`): host RAM, whose boundary presses the bank,
    /// never the carve-out, which has none; none before any store is over.
    #[test]
    fn host_pressure_on_a_carve_out_bank_returns_host_ram_alone() {
        use crate::memory::ledger::{CacheKind, PoolClass};
        const GB: u64 = seismic::fixtures::GB;
        let topology = recorded::strix_halo_linux_carve_out();
        let vulkan = topology.executors().iter().find(|exec| exec.backend() == BackendName::Vulkan).expect("its Vulkan executor");
        let carve_out = topology.store_identity(topology.access_path(vulkan.paths(Contract::DeviceOnly)[0]).unwrap().store()).unwrap();
        let scope = Ledgers::new();
        let at = Instant::now();
        let sample_at = |at: Instant, swapped: u64, free: u64| {
            let mut host = windows_host_sample(64 * GB, free);
            host.at = at;
            host.counted.at = at;
            host.swapped_out = Some(swapped);
            Sample::scripted(scope.changes(), host)
        };
        let sample = sample_at(at, 0, 30 * GB);
        let (ledgers, _) = DeviceLedgers::apart_in(&scope, carve_out.clone(), Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, device_grant(&topology, vulkan, &sample));
        let block = std::num::NonZeroU64::new(GB).unwrap();
        let _pools = (ledgers.device().pool_block(PoolClass::Records, block), ledgers.host().pool_block(PoolClass::Records, block));
        let _carve_out = ledgers.device().cached(CacheKind::Bank, 60 * GB).expect("the carve-out holds it");
        let _host = ledgers.host().cached(CacheKind::Bank, 8 * GB).expect("host RAM holds it");
        let pressed = || super::pressed([ledgers.device(), ledgers.host()]);
        assert_eq!(pressed(), None, "neither store is over its limit");
        for (step, swapped) in [(1, 0), (2, 2 * GB / 4_096)] {
            let sample = sample_at(at + Duration::from_millis(100 * step), swapped, GB / 8);
            ledgers.read_granted(&sample, device_grant(&topology, vulkan, &sample));
        }
        assert!(ledgers.host().estimate().excess(false) > 0, "others' swap-out under scarce free memory puts host RAM over its boundary");
        assert_eq!(ledgers.device().estimate().excess(false), 0, "the carve-out has no boundary");
        assert_eq!(pressed(), Some(seismic::StoreIdentity::HostRam), "a shrink returns host RAM, never the carve-out");
    }

    /// A component's holding split between the carve-out and host RAM by a
    /// guess at the carve-out's room, whose allocation found more room in
    /// the carve-out than guessed (the 2026-12-02 abort: a drafter's host
    /// RAM claim held 352 MB with 174 MB allocated as it idled): settled,
    /// the host RAM claim holds what landed there alone, the carve-out's
    /// what landed there, and both turn cache whole.
    #[test]
    fn a_split_holding_settles_where_its_allocation_landed() {
        use super::Split;
        use crate::memory::ledger::{CacheKind, CommittedKind, Ledger, Reclaim};
        use seismic::memory::Wiring;
        const MB: u64 = 1 << 20;
        const GB: u64 = seismic::fixtures::GB;
        let topology = recorded::strix_halo_linux_carve_out();
        let vulkan = topology.executors().iter().find(|exec| exec.backend() == BackendName::Vulkan).expect("its Vulkan executor");
        let carve_out = topology.store_identity(topology.access_path(vulkan.paths(Contract::DeviceOnly)[0]).unwrap().store()).unwrap();
        let scope = Ledgers::new();
        let mut host = windows_host_sample(64 * GB, 30 * GB);
        host.swapped_out = Some(0);
        let sample = Sample::scripted(scope.changes(), host);
        let (ledgers, _) = DeviceLedgers::apart_in(&scope, carve_out.clone(), Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, device_grant(&topology, vulkan, &sample));
        let kind = CommittedKind::Component;
        let claim = |ledger: &Ledger, bytes| ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, kind, bytes)).expect("it fits");
        let mut held = ledgers.holding(kind, vec![claim(ledgers.device(), 100 * MB), claim(ledgers.host(), 352 * MB)]);
        let split = Split { device: carve_out.clone(), host: seismic::StoreIdentity::HostRam, on_device: 100 * MB, on_host: 352 * MB };
        let before: Vec<_> = held.claims().iter().map(|claim| (claim.store(), claim.bytes())).collect();
        // 278 MB land in the carve-out, 178 MB past its claim; 174 MB in host RAM.
        for (claim, bytes) in held.claims().iter().zip([278 * MB, 174 * MB]) {
            claim.ledger().change(|_| {
                let entry = claim.entry();
                entry.take(&entry.change(), bytes, Wiring::Pageable)
            })
            .expect("the allocation is admitted");
        }
        held.settle(&split, &before);
        let figures: Vec<_> = held.claims().iter().map(|claim| (claim.bytes(), claim.allocated_bytes())).collect();
        assert_eq!(figures, [(278 * MB, 278 * MB), (174 * MB, 174 * MB)], "each claim holds what landed in its store");
        for claim in held.into_claims() {
            let _cached = claim.into_cache(CacheKind::Drafter, Reclaim::Deferred);
        }
    }

    /// A bank the carve-out holds whole keeps its target under host RAM's
    /// pressure: the carve-out is no host RAM, and has room for it.
    #[test]
    fn a_bank_within_the_carve_out_keeps_its_target_under_host_pressure() {
        const GB: u64 = seismic::fixtures::GB;
        let (at, target) = derived_under_host_pressure(20 * GB, 0);
        assert!(target >= at, "a bank in the carve-out is never shrunk for host RAM: {target} of {at}");
    }

    /// A bank whose carve-out room an admission's claim took is never cut
    /// to that room by host RAM's pressure (the 2026-12-02 cascade: one
    /// host pressure warning beside one admission shrank GLM's bank from
    /// 337 slots to 41, its carve-out part to the carve-out's room, reading
    /// after reading): host RAM's boundary cuts its host RAM part alone,
    /// and what the claim took the bank sheds as owed.
    #[test]
    fn host_pressure_never_cuts_a_carve_out_part_to_the_carve_outs_room() {
        const GB: u64 = seismic::fixtures::GB;
        let in_carve_out = seismic::fixtures::STRIX_HALO_CARVE_OUT / GB * GB - 2 * GB;
        let (at, target) = derived_under_host_pressure_taken(in_carve_out, 4 * GB, 6 * GB);
        assert!(at - target <= 4, "the cut is within its host RAM part: {target} of {at}");
    }

    /// A bank spilling into host RAM is cut under host RAM's pressure, and
    /// only by what it holds there.
    #[test]
    fn a_bank_spilling_into_host_ram_is_cut_only_in_host_ram() {
        const GB: u64 = seismic::fixtures::GB;
        let (at, target) = derived_under_host_pressure(64 * GB, 4 * GB);
        assert!(target < at, "host RAM's boundary cuts the bank: {target} of {at}");
        assert!(at - target <= 4, "the cut is within its host RAM part: {target} of {at}");
    }

    /// Every available executor of every recorded machine whose ledgers
    /// open (it places device and shared storage: the A10-8Q's Vulkan
    /// places no shared storage), with its device storage in a store apart
    /// from its shared storage (memory of its own: discrete CUDA and
    /// Vulkan, and a discrete Metal GPU), has a device grant kind its
    /// ledgers open and read by; a discrete Metal GPU's device path names
    /// the working set it reads.
    #[test]
    fn every_device_with_memory_of_its_own_reads_its_grant() {
        let machines = [
            recorded::m4_pro(),
            recorded::m4_pro_without_unified_memory(),
            recorded::m4_pro_with_metal_refused(),
            recorded::rtx3090(),
            recorded::gb10(),
            recorded::strix_halo_linux(),
            recorded::strix_halo_windows(),
            recorded::lunar_lake(),
            recorded::lunar_lake_windows(),
            recorded::ryzen_igpu_and_rtx4070(),
            recorded::a10_8q(),
        ];
        let mut own = Vec::new();
        for topology in &machines {
            let opens = |executor: &&seismic::Executor| {
                *executor.availability() == Availability::Available
                    && [Contract::DeviceOnly, Contract::Shared].iter().all(|contract| !executor.paths(*contract).is_empty())
            };
            for executor in topology.executors().iter().filter(opens) {
                if executor_shares_host(topology, executor) {
                    continue;
                }
                let device = executor.paths(Contract::DeviceOnly)[0];
                let kind = topology.access_path(device).unwrap().grant().expect("own memory has a grant").kind;
                assert!(
                    matches!(kind, GrantKind::DeviceUnopened | GrantKind::DeviceOpened),
                    "{:?} has own memory with grant kind {kind:?}",
                    executor.selector()
                );
                own.push((executor.backend(), kind));
                if executor.backend() == seismic::BackendName::Metal {
                    assert!(
                        topology.grant_sources().any(|(path, _, _)| path.id() == device),
                        "a discrete Metal GPU's device path reads its working set"
                    );
                }
            }
        }
        assert!(own.contains(&(seismic::BackendName::Metal, GrantKind::DeviceUnopened)), "{own:?}");
    }
}
