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
        (self.stamps.load(2 * slot) as u64 == step % STAMP_MODULUS).then_some(Published { rows, count })
    }

    /// Each slot's stamp now (the step word).
    pub(crate) fn stamps(&self) -> Vec<i32> {
        (0..self.slots).map(|slot| self.stamps.load(2 * slot)).collect()
    }
}

/// How a router turns a logit into the score it ranks (`ScoreFunction`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Score {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

/// A streamed layer's router on the host, as its selection ranks
/// (`routed_select`'s contract): `rms(x) * norm`, the router's logits, each
/// expert's score plus its selection bias. Its weights are held as BF16, the
/// router's own width where it stores BF16: a prediction ranks, so the
/// rounding of a wider store changes nothing it uses.
pub(crate) struct GateRouter {
    /// `[experts, hidden]`, BF16 bits.
    weight: Box<[u16]>,
    norm: Box<[f32]>,
    bias: Box<[f32]>,
    epsilon: f32,
    score: Score,
    experts: usize,
}

impl GateRouter {
    /// The router of `experts` experts over `norm.len()` columns, its
    /// weights `weight` (`[experts, hidden]` values).
    pub(crate) fn new(weight: Vec<f32>, norm: Vec<f32>, bias: Option<Vec<f32>>, epsilon: f32, score: Score, experts: usize) -> Result<Self, String> {
        let hidden = norm.len();
        if weight.len() != experts * hidden || bias.as_ref().is_some_and(|bias| bias.len() != experts) {
            return Err(format!("a gate router of {} weights, {experts} experts of {hidden}", weight.len()));
        }
        let bf16 = |value: f32| {
            let bits = value.to_bits();
            ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
        };
        Ok(Self {
            weight: weight.into_iter().map(bf16).collect(),
            norm: norm.into(),
            bias: bias.unwrap_or_else(|| vec![0.0; experts]).into(),
            epsilon,
            score,
            experts,
        })
    }

    pub(crate) fn hidden(&self) -> usize {
        self.norm.len()
    }

    /// The `take` experts `row` ranks highest, the highest first.
    pub(crate) fn rank(&self, row: &[f32], take: usize) -> Vec<usize> {
        let hidden = self.hidden();
        assert_eq!(row.len(), hidden, "a gate row of {} columns for a router of {hidden}", row.len());
        let mean = row.iter().map(|&x| x * x).sum::<f32>() / hidden as f32;
        let inverse = 1.0 / (mean + self.epsilon).sqrt();
        let input: Vec<f32> = row.iter().zip(&*self.norm).map(|(&x, &w)| x * inverse * w).collect();
        let mut keys: Vec<f32> = self
            .weight
            .chunks_exact(hidden)
            .map(|weights| {
                let mut sum = [0.0f32; 8];
                for (weights, input) in weights.chunks_exact(8).zip(input.chunks_exact(8)) {
                    for lane in 0..8 {
                        sum[lane] += f32::from_bits(u32::from(weights[lane]) << 16) * input[lane];
                    }
                }
                let tail = hidden - hidden % 8;
                sum.iter().sum::<f32>()
                    + weights[tail..].iter().zip(&input[tail..]).map(|(&w, &x)| f32::from_bits(u32::from(w) << 16) * x).sum::<f32>()
            })
            .collect();
        match self.score {
            Score::Sigmoid => keys.iter_mut().for_each(|z| *z = 1.0 / (1.0 + (-*z).exp())),
            Score::SqrtSoftplus => keys.iter_mut().for_each(|z| *z = (z.max(0.0) + (-z.abs()).exp().ln_1p()).sqrt()),
            Score::Softmax => {
                let max = keys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                keys.iter_mut().for_each(|z| *z = (*z - max).exp());
                let sum: f32 = keys.iter().sum();
                keys.iter_mut().for_each(|z| *z /= sum);
            }
        }
        keys.iter_mut().zip(&*self.bias).for_each(|(key, bias)| *key += bias);
        let mut order: Vec<usize> = (0..self.experts).collect();
        let take = take.min(self.experts);
        order.select_nth_unstable_by(take.saturating_sub(1), |&a, &b| keys[b].total_cmp(&keys[a]).then(b.cmp(&a)));
        order.truncate(take);
        order.sort_unstable_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(b.cmp(&a)));
        order
    }
}

/// A gate's prediction: the experts streamed layer `target`'s router ranks
/// highest for step `step`'s rows, which layer `from` published, the
/// highest first, each row's in turn (`rows` rows of `ranked` each).
#[derive(Debug)]
pub(crate) struct Gated {
    pub step: u64,
    pub from: usize,
    pub target: usize,
    pub ranked: usize,
    pub experts: Vec<usize>,
}

/// One streamed layer the gate watches: its rows, and the layers whose
/// routers it predicts, each the router of the layer at that lead.
pub(crate) struct Watched {
    pub layer: usize,
    pub rows: std::sync::Arc<GateRows>,
    pub targets: Vec<(usize, std::sync::Arc<GateRouter>)>,
}

/// The gate's loop until `stopping`: each watched layer's newly published
/// steps (its stamps), each row ranked by each target's router (`ranked`
/// experts), sent as a [`Gated`], `sent` woken for each step's (the
/// service that drains them, at once: a prediction is worth its lead).
pub(crate) fn predict(watched: Vec<Watched>, ranked: usize, gated: std::sync::mpsc::Sender<Gated>, sent: impl Fn(), stopping: impl Fn() -> bool) {
    let mut last: Vec<u64> = vec![0; watched.len()];
    while !stopping() {
        let mut any = false;
        for (watched, last) in watched.iter().zip(&mut last) {
            let mut fresh: Vec<u64> = watched.rows.stamps().into_iter().filter_map(|stamp| u64::try_from(stamp).ok()).filter(|&step| step > *last).collect();
            fresh.sort_unstable();
            for step in fresh {
                let Some(published) = watched.rows.published(step) else { continue };
                *last = step;
                any = true;
                let seen = std::time::Instant::now();
                for (target, router) in &watched.targets {
                    let experts = published.rows.chunks_exact(router.hidden()).flat_map(|row| router.rank(row, ranked)).collect();
                    seismic_io::timeline::note(
                        seismic_io::timeline::Kind::Noted("gated"),
                        step,
                        (*target as i64, published.count as i64, seen.elapsed().as_nanos() as i64),
                    );
                    if gated.send(Gated { step, from: watched.layer, target: *target, ranked, experts }).is_err() {
                        return;
                    }
                }
                sent();
            }
        }
        if !any {
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
    }
}

/// Each streamed layer's router as the gate runs it ([`GateRouter`]): a
/// target layer's whose router reads a dense weight through an RMS norm,
/// from `artifact`; none of another layer (a draft's, or one whose input
/// the gate does not form).
pub(crate) fn routers(
    plan: &crate::planning::ExpertBankPlan,
    definition: &magnitude_family_contracts::ModelDefinition,
    artifact: &magnitude_artifacts::gguf::GgufArtifact,
) -> Result<Vec<Option<std::sync::Arc<GateRouter>>>, String> {
    use magnitude_family_contracts::{ExpertSelection, InputNorm, RouterInput, ScoreFunction, WeightScope};
    let floats = |descriptor: &magnitude_family_contracts::WeightDescriptor| -> Result<Option<Vec<f32>>, String> {
        if !descriptor.transforms.is_empty() {
            return Ok(None);
        }
        let tensor = artifact.tensor(&descriptor.name).map_err(|error| error.to_string())?;
        let bytes = tensor.read().map_err(|error| error.to_string())?;
        let halves = || bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]]));
        Ok(match tensor.encoding {
            magnitude_artifacts::gguf::Encoding::F32 => {
                Some(bytes.chunks_exact(4).map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect())
            }
            magnitude_artifacts::gguf::Encoding::BF16 => Some(halves().map(|bits| f32::from_bits(u32::from(bits) << 16)).collect()),
            magnitude_artifacts::gguf::Encoding::F16 => Some(halves().map(f16).collect()),
            _ => None,
        })
    };
    plan.layers()
        .iter()
        .map(|layer| {
            let WeightScope::TargetSublayer(index) = layer.scope else { return Ok(None) };
            let Some((_, sublayer)) = definition.decoder.sublayers().find(|(at, _)| *at == index) else { return Ok(None) };
            let Some(routed) = crate::operators::routed::routed_ffn(&sublayer.op) else { return Ok(None) };
            let router = &routed.router;
            let norm = match (&router.input, &sublayer.input) {
                (RouterInput::Residual(norm), _) | (RouterInput::Operator, InputNorm::Rms(norm)) => norm,
                (RouterInput::Operator, InputNorm::HyperConnectionMix(input)) => match &input.norm {
                    Some(norm) => norm,
                    None => return Ok(None),
                },
                _ => return Ok(None),
            };
            let score = match router.score {
                ScoreFunction::Softmax => Score::Softmax,
                ScoreFunction::Sigmoid => Score::Sigmoid,
                ScoreFunction::SqrtSoftplus => Score::SqrtSoftplus,
            };
            let ExpertSelection::TopK { bias } = &router.selection;
            let (Some(weight), Some(norm_weight)) = (floats(&router.weight)?, floats(&norm.weight)?) else { return Ok(None) };
            let bias = match bias {
                Some(bias) => match floats(bias)? {
                    Some(bias) => Some(bias),
                    None => return Ok(None),
                },
                None => None,
            };
            let experts = usize::try_from(routed.experts).map_err(|_| "experts exceed the host")?;
            GateRouter::new(weight, norm_weight, bias, norm.epsilon as f32, score, experts).map(|router| Some(std::sync::Arc::new(router)))
        })
        .collect()
}

/// An IEEE half's value.
fn f16(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => {
            let value = mantissa as f32 * f32::powi(2.0, -24);
            return if sign == 0 { value } else { -value };
        }
        0x1f => 0xff << 23 | mantissa << 13,
        _ => (exponent + 112) << 23 | mantissa << 13,
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
mod tests {
    use super::{GateRouter, Score};

    /// A router ranks as its selection does: `rms(x) * norm`, each logit's
    /// score plus its bias, the highest first, the BF16 weights' values.
    #[test]
    fn a_gate_router_ranks_as_its_selection() {
        let (experts, hidden) = (384usize, 5120usize);
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let weight: Vec<f32> = (0..experts * hidden).map(|_| f32::from_bits(next().to_bits() & 0xffff_0000)).collect();
        let norm: Vec<f32> = (0..hidden).map(|_| 1.0 + next()).collect();
        let bias: Vec<f32> = (0..experts).map(|_| next() * 0.1).collect();
        let row: Vec<f32> = (0..hidden).map(|_| next() * 4.0).collect();
        let router = GateRouter::new(weight.clone(), norm.clone(), Some(bias.clone()), 1e-6, Score::SqrtSoftplus, experts).unwrap();
        let mean = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / hidden as f64;
        let inverse = 1.0 / (mean + 1e-6).sqrt();
        let mut keys: Vec<(f64, usize)> = (0..experts)
            .map(|expert| {
                let z: f64 = (0..hidden).map(|c| f64::from(weight[expert * hidden + c]) * f64::from(row[c]) * inverse * f64::from(norm[c])).sum();
                ((z.max(0.0) + (-z.abs()).exp().ln_1p()).sqrt() + f64::from(bias[expert]), expert)
            })
            .collect();
        keys.sort_by(|a, b| b.0.total_cmp(&a.0));
        let started = std::time::Instant::now();
        let ranked = router.rank(&row, 6);
        eprintln!("a row ranked in {:?}", started.elapsed());
        assert_eq!(ranked, keys.iter().take(6).map(|&(_, expert)| expert).collect::<Vec<_>>());
    }
}
