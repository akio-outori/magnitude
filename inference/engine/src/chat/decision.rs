//! Decisions over a loaded decision model (llama.cpp's `/v1/systemone`): each
//! question of a request is one prompt its readout renders, run through the
//! worker as a greedy one-token generation that reads its labels' logits at
//! the prompt's final position, and answered from them.
use crate::error::RequestError;
use crate::invocation::{Invocation, ReleaseGuard};
use crate::worker::{EngineClient, RequestEvent, RequestOptions};
use magnitude_chat::{
    decision::{DecisionQuestion, DecisionReadout},
    ChatError, EndOfGeneration, Options, Sampling, SpecialTokens, TokenId,
};
use magnitude_generation::Shaping;
use magnitude_scheduler::prefix_cache::PrefixRetention;
use serde_json::{Map, Value};
use std::sync::Arc;

/// One decision request: a state and its questions, by name, in request
/// order, as the protocol gives them.
pub struct DecisionRequest {
    pub state: Value,
    pub questions: Map<String, Value>,
}

/// The answers to a decision request, by question name in request order, and
/// the input tokens every prompt of it occupied.
pub struct Decided {
    pub answers: Map<String, Value>,
    pub input_tokens: u64,
}

/// Why a decision request was not answered.
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionError {
    /// The request cannot be asked of the model.
    Chat(ChatError),
    /// The engine refused or ended a question's request.
    Request(RequestError),
}

impl From<ChatError> for DecisionError {
    fn from(error: ChatError) -> Self {
        Self::Chat(error)
    }
}

impl From<RequestError> for DecisionError {
    fn from(error: RequestError) -> Self {
        Self::Request(error)
    }
}

/// One question ready to run: its name, its question and its prompt.
struct Asked {
    id: String,
    question: DecisionQuestion,
    tokens: Vec<TokenId>,
}

/// Answer `request` with the model `invocation` binds. The questions share
/// their prompt up to the question itself (the state): the first runs alone
/// and retains its state there, and the rest resume from it together.
pub async fn decide(
    invocation: Invocation,
    request: DecisionRequest,
    output_capacity: usize,
) -> Result<Decided, DecisionError> {
    let Invocation {
        host,
        engine,
        release,
    } = invocation;
    let invalid = |message: String| DecisionError::Chat(ChatError::InvalidRequest(message));
    let readout = host
        .decision()
        .ok_or_else(|| invalid("the model is not a decision model".into()))?
        .clone();
    if request.questions.is_empty() {
        return Err(invalid("\"questions\" must be a non-empty object".into()));
    }
    let now = super::operations::now();
    let asked = {
        let host = host.clone();
        let readout = readout.clone();
        magnitude_service_utils::blocking::run(move || {
            request
                .questions
                .iter()
                .map(|(id, value)| {
                    let question = readout
                        .question(value)
                        .map_err(|error| ChatError::InvalidRequest(format!("questions.{id}: {error}")))?;
                    let prompt = readout
                        .prompt(&request.state, id, &question, now)
                        .map_err(ChatError::InvalidRequest)?;
                    let tokens = host
                        .tokenizer()
                        .encode(&prompt, SpecialTokens::Recognize)
                        .map_err(ChatError::Internal)?;
                    Ok(Asked {
                        id: id.clone(),
                        question,
                        tokens,
                    })
                })
                .collect::<Result<Vec<_>, ChatError>>()
        })
        .await?
    };
    // Every question's request holds the instance lease until it retires.
    let release = Arc::new(release);
    // A state retained where the prompts diverge serves every question after
    // the first: the first runs alone and retains it, the rest resume from
    // it. The boundary lies below every prompt's end.
    let retention = match asked.as_slice() {
        [_] => PrefixRetention::Transient,
        _ => {
            let shortest = asked.iter().map(|asked| asked.tokens.len()).min().unwrap_or(0);
            let boundary = shared_prefix(&asked).min(shortest.saturating_sub(1));
            if boundary == 0 {
                PrefixRetention::Transient
            } else {
                PrefixRetention::Retain {
                    cache_points: vec![boundary],
                    user_branch: None,
                    partition: None,
                }
            }
        }
    };
    let context = Context {
        engine,
        readout,
        context_tokens: host.definition().decoder.context_limit as usize,
        vocabulary: host.definition().decoder.active_vocabulary() as usize,
        output_capacity,
        retention,
        release,
        host,
    };
    let context = Arc::new(context);
    let mut asked = asked.into_iter();
    let first = asked.next().expect("a decision request has a question");
    let mut answered = vec![context.ask(first).await?];
    let mut rest = tokio::task::JoinSet::new();
    for (index, asked) in asked.enumerate() {
        let context = context.clone();
        rest.spawn(async move { (index, context.ask(asked).await) });
    }
    let mut later = Vec::with_capacity(rest.len());
    while let Some(joined) = rest.join_next().await {
        let (index, answer) = joined.map_err(|error| {
            DecisionError::Chat(ChatError::Internal(format!("a decision task ended: {error}")))
        })?;
        later.push((index, answer?));
    }
    later.sort_by_key(|(index, _)| *index);
    answered.extend(later.into_iter().map(|(_, answer)| answer));
    let input_tokens = answered.iter().map(|answer| answer.input_tokens).sum();
    Ok(Decided {
        answers: answered
            .into_iter()
            .map(|answer| (answer.id, answer.answer))
            .collect(),
        input_tokens,
    })
}

/// What every question of one request runs with.
struct Context {
    host: Arc<crate::host::HostArtifacts>,
    engine: EngineClient,
    readout: Arc<DecisionReadout>,
    context_tokens: usize,
    vocabulary: usize,
    output_capacity: usize,
    retention: PrefixRetention,
    release: Arc<ReleaseGuard>,
}

/// One question's answer and the input tokens its prompt occupied.
struct Answer {
    id: String,
    answer: Value,
    input_tokens: u64,
}

impl Context {
    /// Run `asked` and answer it from the logits of its labels.
    async fn ask(&self, asked: Asked) -> Result<Answer, DecisionError> {
        let Asked {
            id,
            question,
            tokens,
        } = asked;
        let prompt_tokens = tokens.len();
        if prompt_tokens >= self.context_tokens {
            return Err(DecisionError::Chat(ChatError::ContextLengthExceeded {
                prompt_tokens,
                context_tokens: self.context_tokens,
            }));
        }
        let input = self.host.prepare_input(tokens, &[])?;
        let method = self.engine.ready_info().model.method.policy();
        let options = Options {
            max_tokens: 1,
            output_capacity: self.output_capacity,
            context_limit: self.context_tokens,
            vocabulary: self.vocabulary,
            stop_tokens: self.host.tokenizer().stop_tokens().clone(),
            suppressed_tokens: self.host.tokenizer().suppressed_tokens().clone(),
            sampling: Sampling::Greedy,
            // Greedy selection of the readout's row, unshaped, as a load
            // exporting logits requires.
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            seed: 0,
            forced_quantum: 0,
            method: method.resolve(Sampling::Greedy),
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
            read_logits: Some(self.readout.labels(&question).to_vec()),
        };
        let mut request = self
            .engine
            .admit_with_lease(
                RequestOptions {
                    input,
                    options,
                    constraint: None,
                    retention: self.retention.clone(),
                    output_capacity: self.output_capacity,
                },
                ReleaseGuard::new(self.release.clone()),
            )
            .await?;
        loop {
            match request.receive().await {
                Some(RequestEvent::Output(_)) => {}
                Some(RequestEvent::Completed { read_logits, .. }) => {
                    let scores = read_logits.ok_or_else(|| {
                        DecisionError::Chat(ChatError::Internal(
                            "a decision request completed without reading its labels".into(),
                        ))
                    })?;
                    return Ok(Answer {
                        answer: self.readout.answer(&question, &scores),
                        id,
                        input_tokens: prompt_tokens as u64,
                    });
                }
                Some(RequestEvent::Failed(error)) => return Err(error.into()),
                None => {
                    return Err(RequestError::WorkerLost {
                        reason: "the decision request ended without a terminal outcome".into(),
                    }
                    .into())
                }
            }
        }
    }
}

/// The tokens every question's prompt shares from its start.
fn shared_prefix(asked: &[Asked]) -> usize {
    let Some((first, rest)) = asked.split_first() else {
        return 0;
    };
    rest.iter().fold(first.tokens.len(), |shared, asked| {
        first.tokens[..shared]
            .iter()
            .zip(&asked.tokens)
            .take_while(|(left, right)| left == right)
            .count()
    })
}
