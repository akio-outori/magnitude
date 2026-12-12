//! A streamed layer's gate rows (`BankPart::GateRows`, `routed_select_streamed`'s
//! `gate_publish`): each step's residual rows at the layer's route, in the
//! step's slot `q mod slots`, stamped with `q mod 2^24` and the rows. The host
//! reads a slot at the step's park, once its stamp names the step.

/// The stamp's modulus: `q mod 2^24` is exact in f32.
const STAMP_MODULUS: u64 = 1 << 24;

/// The rows of a slot, the stamp's beside them.
const SLOT_ROWS: usize = magnitude_kernels::constants::VERIFY_ROWS as usize + 1;

/// One streamed layer's gate rows, host-shared: `slots` slots of
/// `VERIFY_ROWS + 1` rows of `hidden` f32 each, the last row the stamp.
pub(crate) struct GateRows {
    tensor: seismic::Tensor,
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
    /// The gate rows `tensor` holds (`[slots, VERIFY_ROWS + 1, hidden]`
    /// f32, host-shared), every stamp set to name no step.
    pub(crate) fn new(tensor: seismic::Tensor) -> Result<Self, String> {
        let extents = tensor.extents().to_vec();
        let [slots, rows, hidden] = extents[..] else {
            return Err(format!("gate rows of extents {extents:?}"));
        };
        if rows as usize != SLOT_ROWS || slots == 0 || hidden < 2 {
            return Err(format!("gate rows of extents {extents:?}"));
        }
        tensor.shared_address().ok_or("gate rows the host does not address")?;
        let rows = Self {
            slots: usize::try_from(slots).map_err(|_| "gate rows exceed the host")?,
            hidden: usize::try_from(hidden).map_err(|_| "gate rows exceed the host")?,
            tensor,
        };
        for slot in 0..rows.slots {
            // SAFETY: no step has run: nothing else writes the slot.
            unsafe { rows.as_ptr().add(rows.index(slot, SLOT_ROWS - 1, 0)).write_volatile(-1.0) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        Ok(rows)
    }

    fn as_ptr(&self) -> *mut f32 {
        self.tensor.shared_address().expect("host-addressed since it was made").as_ptr().cast()
    }

    fn index(&self, slot: usize, row: usize, column: usize) -> usize {
        (slot * SLOT_ROWS + row) * self.hidden + column
    }

    fn at(&self, slot: usize, row: usize, column: usize) -> f32 {
        // SAFETY: in bounds of the tensor `new` checked; a value the device
        // may be writing is read whole (an aligned 4-byte load).
        unsafe { self.as_ptr().add(self.index(slot, row, column)).read_volatile() }
    }

    /// Step `step`'s rows, where its slot's stamp names it: none before the
    /// device publishes them (its park) or once a later step took the slot.
    /// Read where the host reads the step's request: its park orders every
    /// device write before it.
    pub(crate) fn published(&self, step: u64) -> Option<Published> {
        let slot = (step % self.slots as u64) as usize;
        let stamp = SLOT_ROWS - 1;
        if self.at(slot, stamp, 0) != (step % STAMP_MODULUS) as f32 {
            return None;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let count = self.at(slot, stamp, 1) as usize;
        assert!((1..=stamp).contains(&count), "step {step}'s gate rows stamp {count} rows of {stamp}");
        let len = count * self.hidden;
        // SAFETY: in bounds; the device wrote the step's rows before its park.
        let mut rows = unsafe { std::slice::from_raw_parts(self.as_ptr().add(self.index(slot, 0, 0)), len) }.to_vec();
        // SAFETY: `f32` values are initialized 4-byte elements.
        let bytes = unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u8>(), len * 4) };
        seismic::Element::f32().canonicalize_in_place(bytes);
        Some(Published { step, rows, count })
    }

    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }
}

/// The experiment's record of every published step's rows
/// (`MAGNITUDE_GATE_DUMP`): `(u64 step, u32 layer, u32 rows, u32 hidden,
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
        let mut out = Vec::with_capacity(20 + 4 * published.rows.len());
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
