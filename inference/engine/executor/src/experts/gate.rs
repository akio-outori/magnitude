//! A streamed layer's gate rows (`BankPart::GateRows`, `routed_select_streamed`'s
//! `gate_publish`): each step's residual rows at the layer's route, in the
//! step's slot `q mod slots`, stamped with `q mod 2^31` and the rows. The host
//! polls the stamps while the step runs and reads a slot's rows once its
//! stamp names the step.

use super::Words;

/// The stamp's modulus: the step is stamped `q mod 2^31`.
const STAMP_MODULUS: u64 = 1 << 31;

const VERIFY_ROWS: usize = magnitude_kernels::constants::VERIFY_ROWS as usize;

/// One streamed layer's gate rows, host-shared: `slots` slots of
/// `VERIFY_ROWS` rows of `hidden` f32 each, and each slot's stamp: the
/// step it holds, stored last, then its rows.
pub(crate) struct GateRows {
    rows: seismic::Tensor,
    stamps: Words,
    slots: usize,
    hidden: usize,
}

/// A slot's rows of one step, as the device published them.
pub(crate) struct Published {
    pub step: u64,
    /// `[count, hidden]`, row-major.
    pub rows: Vec<f32>,
    pub count: usize,
}

impl GateRows {
    /// The gate rows `rows` hold (`[slots, VERIFY_ROWS, hidden]` f32,
    /// host-shared) beside their `stamps` (`[slots, 2]` i32), every stamp
    /// naming no step.
    pub(crate) fn new(rows: seismic::Tensor, stamps: seismic::Tensor) -> Result<Self, String> {
        let extents = rows.extents().to_vec();
        let [slots, verify, hidden] = extents[..] else {
            return Err(format!("gate rows of extents {extents:?}"));
        };
        if verify as usize != VERIFY_ROWS || slots == 0 || stamps.extents() != [slots, 2] {
            return Err(format!("gate rows of extents {extents:?}, stamps {:?}", stamps.extents()));
        }
        rows.shared_address().ok_or("gate rows the host does not address")?;
        Ok(Self {
            stamps: Words::new(stamps, 2 * slots, -1)?,
            slots: usize::try_from(slots).map_err(|_| "gate rows exceed the host")?,
            hidden: usize::try_from(hidden).map_err(|_| "gate rows exceed the host")?,
            rows,
        })
    }

    /// Step `step`'s rows, where its slot's stamp names it: none before the
    /// device publishes them or once a later step took the slot. The stamp,
    /// read with acquire, orders the rows the device stored before it.
    pub(crate) fn published(&self, step: u64) -> Option<Published> {
        let slot = (step % self.slots as u64) as usize;
        if self.stamps.load(2 * slot) as u64 != step % STAMP_MODULUS {
            return None;
        }
        let count = usize::try_from(self.stamps.load(2 * slot + 1)).ok().filter(|count| (1..=VERIFY_ROWS).contains(count));
        let count = count.unwrap_or_else(|| panic!("step {step}'s gate rows stamp {} rows", self.stamps.load(2 * slot + 1)));
        let len = count * self.hidden;
        let base = self.rows.shared_address().expect("host-addressed since it was made").as_ptr().cast::<f32>();
        // SAFETY: in bounds of the extents `new` checked; the device stored
        // the step's rows before the stamp this read acquired.
        let mut rows = unsafe { std::slice::from_raw_parts(base.add(slot * VERIFY_ROWS * self.hidden), len) }.to_vec();
        // SAFETY: `f32` values are initialized 4-byte elements.
        let bytes = unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u8>(), len * 4) };
        seismic::Element::f32().canonicalize_in_place(bytes);
        // A later step that took the slot while the rows were read leaves
        // them torn: they are the step's only while its stamp still names it.
        (self.stamps.load(2 * slot) as u64 == step % STAMP_MODULUS).then_some(Published { step, rows, count })
    }

    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }
}

/// The experiment's record of every published step's rows
/// (`MAGNITUDE_GATE_DUMP`): `(u64 taken ns, u64 step, u32 layer, u32 rows, u32 hidden,
/// f32 x rows x hidden)` records, appended.
pub(crate) struct GateDump {
    file: std::fs::File,
}

impl GateDump {
    pub(crate) fn from_env() -> Option<Self> {
        let path = std::env::var_os("MAGNITUDE_GATE_DUMP")?;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok()?;
        Some(Self { file })
    }

    pub(crate) fn record(&mut self, layer: usize, published: &Published, hidden: usize) {
        use std::io::Write;
        let mut out = Vec::with_capacity(28 + 4 * published.rows.len());
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        out.extend_from_slice(&now.to_le_bytes());
        out.extend_from_slice(&published.step.to_le_bytes());
        out.extend_from_slice(&(layer as u32).to_le_bytes());
        out.extend_from_slice(&(published.count as u32).to_le_bytes());
        out.extend_from_slice(&(hidden as u32).to_le_bytes());
        for value in &published.rows {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let _ = self.file.write_all(&out);
    }
}
