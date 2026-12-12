//! A streamed layer's gate rows (`BankPart::GateRows`, `routed_select_streamed`'s
//! `gate_publish`): each step's residual rows at the layer's route, in the
//! step's slot `q mod slots`, stamped with `q mod 2^24` and the rows. The host
//! reads a slot at the step's park, once its stamp names the step.

use super::Words;

/// The stamp's modulus: `q mod 2^24` is exact in f32.
const STAMP_MODULUS: u64 = 1 << 24;

/// One streamed layer's gate rows, host-shared: `slots` slots of
/// `VERIFY_ROWS + 1` rows of `hidden` f32 each, the last row the stamp.
pub(crate) struct GateRows {
    words: Words,
    slots: usize,
    hidden: usize,
}

/// A slot's rows of one step, as the device published them.
pub(crate) struct Published {
    pub step: u64,
    /// `[rows, hidden]`, row-major.
    pub rows: Vec<f32>,
    pub count: usize,
}

impl GateRows {
    /// The gate rows `words` hold, of `hidden` columns: every stamp names
    /// no step (the words begin NaN).
    pub(crate) fn new(words: Words, hidden: usize) -> Result<Self, String> {
        let row_words = (magnitude_kernels::constants::VERIFY_ROWS as usize + 1) * hidden;
        if hidden == 0 || words.len() % row_words != 0 || words.len() == 0 {
            return Err(format!("gate rows of {} words are not slots of {row_words}", words.len()));
        }
        Ok(Self { slots: words.len() / row_words, words, hidden })
    }

    fn at(&self, slot: usize, row: usize, column: usize) -> f32 {
        let rows = magnitude_kernels::constants::VERIFY_ROWS as usize + 1;
        f32::from_bits(self.words.load((slot * rows + row) * self.hidden + column) as u32)
    }

    /// Step `step`'s rows, where its slot's stamp names it: none before the
    /// device publishes them (its park) or once a later step took the slot.
    pub(crate) fn published(&self, step: u64) -> Option<Published> {
        let slot = (step % self.slots as u64) as usize;
        let stamp_row = magnitude_kernels::constants::VERIFY_ROWS as usize;
        if self.at(slot, stamp_row, 0) != (step % STAMP_MODULUS) as f32 {
            return None;
        }
        let count = self.at(slot, stamp_row, 1) as usize;
        assert!(
            (1..=stamp_row).contains(&count),
            "step {step}'s gate rows stamp {count} rows of {stamp_row}"
        );
        let rows = (0..count).flat_map(|row| (0..self.hidden).map(move |column| (row, column))).map(|(row, column)| self.at(slot, row, column)).collect();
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
