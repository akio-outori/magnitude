//! A projection launch's low-rank term (`adapt_rows`, functions.seismic): the
//! LoRA branch of an adapted model's projections. Every projection entry takes
//! the rows L [M, R] that `low_rank_down` forms from the projection's input and
//! the up matrix U [N, R] over the launch's output columns (B with alpha / r
//! folded in); an unadapted launch binds the absent term, R = 0, whose ports
//! hold nothing and are never read.

use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_constants::GraphConstant;
use seismic::{Dim, Element, WorkflowTensor};

/// One projection launch's low-rank term.
pub(crate) struct LowRank {
    /// R, the term's rank (0: absent).
    pub rank: Dim,
    /// L [M, R], F32.
    pub rows: WorkflowTensor,
    /// U [N, R], F32.
    pub up: WorkflowTensor,
}

impl LowRank {
    /// The absent term of a launch over `rows` rows (their class dimension
    /// `rows_class`, or fixed without one) publishing `columns` columns.
    pub(crate) fn absent<G: GraphDraft, R, C>(
        graph: &mut G,
        rows: R,
        rows_class: Option<&'static str>,
        columns: C,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<Self, GraphError>
    where
        Dim: From<R> + From<C>,
    {
        Ok(Self {
            rank: Dim::from(0),
            rows: GraphConstant::absent_rows(graph, rows, rows_class, constants)?,
            up: GraphConstant::empty_of(graph, Element::f32(), &[Dim::from(columns), Dim::from(0)], constants)?,
        })
    }

    /// The entry dimension the term binds.
    pub(crate) fn dimension(&self) -> (&'static str, Dim) {
        ("R", self.rank.clone())
    }
}
