//! A decision model's readout (llama.cpp's `/v1/systemone`): a question of
//! one type (`choice`, `score` or `noul`) over a state becomes one prompt,
//! which the package's `systemone` template renders, and the model's answer is
//! read at the prompt's final position as the logits of one label token per
//! option, divided by the readout's temperature for that question and
//! normalized. Nothing is generated.

use crate::tokenizer::{ByteBpeTokenizer, SpecialTokens};
use crate::TemplateBundle;
use magnitude_artifacts::{DecisionPayload, TemplatePayload, DECISION_TEMPLATE};
use magnitude_generation::TokenId;
use magnitude_templates::Template;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// The labels an `openjev` readout reads, in option order: one letter per
/// option, each a single token of the model's vocabulary.
const OPENJEV_LABELS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The levels a `score` question rates along, at least and at most.
const SCORE_LEVELS: std::ops::RangeInclusive<usize> = 2..=10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionKind {
    /// One of named options.
    Choice,
    /// An expected level along ordered levels, lowest first.
    Score,
    /// The probability that a statement is true.
    Noul,
}

impl QuestionKind {
    /// The question type's name on the wire, in the template and in the
    /// readout's temperatures.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

/// One question as the readout asks it: its options in label order, each a
/// key and its description (any JSON value, `null` for none).
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionQuestion {
    kind: QuestionKind,
    instructions: Value,
    options: Vec<(String, Value)>,
}

impl DecisionQuestion {
    pub fn kind(&self) -> QuestionKind {
        self.kind
    }

    pub fn options(&self) -> usize {
        self.options.len()
    }
}

/// Why a question cannot be asked of a readout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuestionError(pub String);

impl std::fmt::Display for QuestionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A loaded decision model's readout: its prompt template, its labels and
/// its temperatures.
pub struct DecisionReadout {
    template: Template,
    labels: Vec<TokenId>,
    temperatures: BTreeMap<String, f64>,
}

impl std::fmt::Debug for DecisionReadout {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecisionReadout")
            .field("labels", &self.labels.len())
            .field("temperatures", &self.temperatures)
            .finish_non_exhaustive()
    }
}

impl DecisionReadout {
    /// The readout `decision` declares, over the package's `systemone`
    /// template (with `bundle`'s special tokens) and `tokenizer`'s labels.
    /// Only the `openjev` readout is understood; any other is refused.
    pub fn interpret(
        decision: &DecisionPayload,
        templates: &TemplatePayload,
        bundle: &TemplateBundle,
        tokenizer: &ByteBpeTokenizer,
    ) -> Result<Self, String> {
        if decision.kind != "openjev" {
            return Err(format!(
                "decision readout {:?} is not supported",
                decision.kind
            ));
        }
        let source = templates
            .sources
            .iter()
            .find(|source| source.name == DECISION_TEMPLATE)
            .ok_or_else(|| format!("decision model has no {DECISION_TEMPLATE:?} template"))?;
        let template = Template::new(&source.source, bundle.special_tokens())
            .map_err(|error| format!("{DECISION_TEMPLATE} template: {error}"))?;
        let mut labels = Vec::with_capacity(OPENJEV_LABELS.len());
        for letter in OPENJEV_LABELS.chars() {
            let tokens = tokenizer.encode(&letter.to_string(), SpecialTokens::Literal)?;
            let [token] = tokens.as_slice() else {
                return Err(format!("decision label {letter:?} is not a single token"));
            };
            if labels.contains(token) {
                return Err(format!("decision label {letter:?} shares its token"));
            }
            labels.push(*token);
        }
        Ok(Self {
            template,
            labels,
            temperatures: decision.temperatures.clone(),
        })
    }

    /// The question `value` asks (`{"type", "instructions", "criteria"}`).
    pub fn question(&self, value: &Value) -> Result<DecisionQuestion, QuestionError> {
        let invalid = |message: &str| QuestionError(message.to_owned());
        let question = value.as_object().ok_or_else(|| invalid("must be an object"))?;
        let instructions = question
            .get("instructions")
            .filter(|instructions| !instructions.is_null())
            .ok_or_else(|| invalid("\"instructions\" must be provided"))?
            .clone();
        let criteria = question.get("criteria").unwrap_or(&Value::Null);
        let (kind, options) = match question.get("type").and_then(Value::as_str) {
            Some("choice") => {
                let criteria = criteria
                    .as_object()
                    .filter(|criteria| !criteria.is_empty())
                    .ok_or_else(|| invalid("\"criteria\" must be a non-empty object"))?;
                let options = criteria
                    .iter()
                    .map(|(key, description)| (key.clone(), description.clone()))
                    .collect();
                (QuestionKind::Choice, options)
            }
            Some("score") => {
                let levels = criteria
                    .as_array()
                    .filter(|levels| SCORE_LEVELS.contains(&levels.len()))
                    .ok_or_else(|| {
                        QuestionError(format!(
                            "\"criteria\" must be an array of {} to {} levels",
                            SCORE_LEVELS.start(),
                            SCORE_LEVELS.end()
                        ))
                    })?;
                let options = levels
                    .iter()
                    .enumerate()
                    .map(|(level, description)| (level.to_string(), description.clone()))
                    .collect();
                (QuestionKind::Score, options)
            }
            Some("noul") => {
                let described = match criteria {
                    Value::Null => None,
                    Value::Object(criteria) => Some(criteria),
                    _ => return Err(invalid("\"criteria\" must be an object")),
                };
                // The `openjev` readout lists the true option first.
                let options = ["true", "false"]
                    .into_iter()
                    .map(|key| {
                        let description = described
                            .and_then(|criteria| criteria.get(key))
                            .cloned()
                            .unwrap_or(Value::Null);
                        (key.to_owned(), description)
                    })
                    .collect();
                (QuestionKind::Noul, options)
            }
            _ => return Err(invalid("\"type\" must be one of: choice, score, noul")),
        };
        let question = DecisionQuestion {
            kind,
            instructions,
            options,
        };
        if question.options.len() > self.labels.len() {
            return Err(QuestionError(format!(
                "too many options ({}), this model supports at most {}",
                question.options.len(),
                self.labels.len()
            )));
        }
        Ok(question)
    }

    /// The prompt asking `question` (named `id`) about `state`.
    pub fn prompt(
        &self,
        state: &Value,
        id: &str,
        question: &DecisionQuestion,
        now: i64,
    ) -> Result<String, String> {
        let options = question
            .options
            .iter()
            .map(|(key, description)| json!({"key": key, "description": description}))
            .collect::<Vec<_>>();
        // The template is given the raw JSON values and serializes those that
        // are not strings itself.
        let mut context = Map::new();
        context.insert("id".into(), Value::String(id.to_owned()));
        context.insert("type".into(), Value::String(question.kind.name().to_owned()));
        context.insert("instructions".into(), question.instructions.clone());
        context.insert("state".into(), state.clone());
        context.insert("options".into(), Value::Array(options));
        context.insert("images".into(), Value::Array(Vec::new()));
        self.template
            .render(&context, now)
            .map_err(|error| format!("{DECISION_TEMPLATE} template: {error}"))
    }

    /// The label token of each of `question`'s options, in option order.
    pub fn labels(&self, question: &DecisionQuestion) -> &[TokenId] {
        &self.labels[..question.options.len()]
    }

    /// `question`'s answer from the logits of its labels (`scores`, in option
    /// order).
    pub fn answer(&self, question: &DecisionQuestion, scores: &[f32]) -> Value {
        assert_eq!(
            scores.len(),
            question.options.len(),
            "invariant violated: one score per option"
        );
        let temperature = self.temperature(question);
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights = scores
            .iter()
            .map(|&score| (f64::from(score - peak) / temperature).exp())
            .collect::<Vec<_>>();
        let total = weights.iter().sum::<f64>();
        let probabilities = weights
            .iter()
            .map(|weight| weight / total)
            .collect::<Vec<_>>();
        let keyed = || {
            question
                .options
                .iter()
                .zip(&probabilities)
                .map(|((key, _), &probability)| (key.clone(), json!(probability)))
                .collect::<Map<_, _>>()
        };
        match question.kind {
            QuestionKind::Noul => {
                let (index, _) = question
                    .options
                    .iter()
                    .enumerate()
                    .find(|(_, (key, _))| key == "true")
                    .expect("invariant violated: a noul question has a true option");
                json!({"type": "noul", "noul": probabilities[index]})
            }
            QuestionKind::Choice => {
                let best = (0..probabilities.len())
                    .reduce(|best, index| {
                        if probabilities[index] > probabilities[best] {
                            index
                        } else {
                            best
                        }
                    })
                    .expect("invariant violated: a choice has options");
                json!({
                    "type": "choice",
                    "choice": question.options[best].0,
                    "probabilities": keyed(),
                    "confidence": choice_confidence(&probabilities),
                })
            }
            QuestionKind::Score => {
                let expected = probabilities
                    .iter()
                    .enumerate()
                    .map(|(level, probability)| level as f64 * probability)
                    .sum::<f64>();
                let legend = question
                    .options
                    .iter()
                    .map(|(key, description)| (key.clone(), description.clone()))
                    .collect::<Map<_, _>>();
                json!({
                    "type": "score",
                    "score": expected,
                    "legend": legend,
                    "probabilities": keyed(),
                    "confidence": score_confidence(&probabilities),
                })
            }
        }
    }

    /// The temperature `question`'s scores are divided by: the one fitted for
    /// its type and option-count bucket, else for its type, else none.
    fn temperature(&self, question: &DecisionQuestion) -> f64 {
        let count = question.options.len();
        let bucket = match count {
            0..=2 => "2",
            3..=5 => "3_5",
            6..=10 => "6_10",
            _ => "11",
        };
        let kind = question.kind.name();
        self.temperatures
            .get(&format!("{kind}.{bucket}"))
            .or_else(|| self.temperatures.get(kind))
            .copied()
            .unwrap_or(1.0)
    }
}

/// How far the most likely option stands above a uniform answer, from 0
/// (uniform) to 1 (certain): TypeSafe's published formula.
fn choice_confidence(probabilities: &[f64]) -> f64 {
    if probabilities.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / probabilities.len() as f64;
    let peak = probabilities.iter().copied().fold(0.0, f64::max);
    ((peak - uniform) / (1.0 - uniform)).max(0.0)
}

/// One minus the expected distance from the most likely level, relative to
/// that of a uniform answer around the levels' centre: TypeSafe's published
/// formula.
fn score_confidence(probabilities: &[f64]) -> f64 {
    let count = probabilities.len();
    if count < 2 {
        return 1.0;
    }
    let mode = (0..count)
        .reduce(|best, index| {
            if probabilities[index] > probabilities[best] {
                index
            } else {
                best
            }
        })
        .expect("invariant violated: a score has levels");
    let centre = (count - 1) as f64 / 2.0;
    let (distance, uniform) = probabilities.iter().enumerate().fold(
        (0.0, 0.0),
        |(distance, uniform), (level, probability)| {
            (
                distance + probability * (level as f64 - mode as f64).abs(),
                uniform + (level as f64 - centre).abs() / count as f64,
            )
        },
    );
    (1.0 - distance / uniform).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenJev's `systemone` template, as llama.cpp's conversion writes it.
    const OPENJEV: &str = include_str!("../tests/assets/OpenJev-systemone.jinja");

    fn openjev() -> DecisionReadout {
        DecisionReadout {
            template: Template::new(OPENJEV, &Default::default()).unwrap(),
            labels: (0..52).map(TokenId).collect(),
            temperatures: BTreeMap::from([
                ("choice".to_owned(), 0.85),
                ("noul".to_owned(), 1.5547),
            ]),
        }
    }

    /// The prompts are the layout OpenJev was trained on (its helper's text
    /// readout): the state, the question, one lettered line per option.
    #[test]
    fn prompts_are_the_trained_layout() {
        let readout = openjev();
        let state = json!({"message": "charged twice", "order": 7});
        let choice = readout
            .question(&json!({
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": "charges", "shipping": null}
            }))
            .unwrap();
        assert_eq!(
            readout.prompt(&state, "route", &choice, 0).unwrap(),
            "<|im_start|>user\nState:\n{\"message\": \"charged twice\", \"order\": 7}\n\n\
             Question: Which team?\nOptions:\n[A] billing: charges\n[B] shipping: \n\n\
             Answer with the letter of the best option only.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let noul = readout
            .question(&json!({"type": "noul", "instructions": "Angry?"}))
            .unwrap();
        assert_eq!(
            readout.prompt(&json!("text state"), "angry", &noul, 0).unwrap(),
            "<|im_start|>user\nState:\ntext state\n\nQuestion: Angry?\nOptions:\n\
             [A] yes: The statement is true.\n[B] no: The statement is false.\n\n\
             Answer with the letter of the best option only.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let score = readout
            .question(&json!({"type": "score", "instructions": "Urgent?", "criteria": ["later", "now"]}))
            .unwrap();
        assert!(readout
            .prompt(&state, "urgency", &score, 0)
            .unwrap()
            .contains("Question: Urgent? Rate along the ordered levels below (lowest first).\nOptions:\n[A] 0: later\n[B] 1: now\n"));
    }

    #[test]
    fn answers_are_the_tempered_softmax_of_the_label_logits() {
        let readout = openjev();
        let noul = readout
            .question(&json!({"type": "noul", "instructions": "Angry?"}))
            .unwrap();
        // The true option is read first: p = sigmoid((true - false) / T).
        let answer = readout.answer(&noul, &[2.0, 0.0]);
        let expected = 1.0 / (1.0 + (-2.0f64 / 1.5547).exp());
        assert!((answer["noul"].as_f64().unwrap() - expected).abs() < 1e-6);
        let choice = readout
            .question(&json!({"type": "choice", "instructions": "?", "criteria": {"a": null, "b": null, "c": null}}))
            .unwrap();
        let answer = readout.answer(&choice, &[0.0, 3.0, 0.0]);
        assert_eq!(answer["choice"], "b");
        let probabilities = answer["probabilities"].as_object().unwrap();
        assert_eq!(probabilities.keys().collect::<Vec<_>>(), ["a", "b", "c"]);
        let total = probabilities.values().map(|p| p.as_f64().unwrap()).sum::<f64>();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn questions_beyond_the_labels_or_levels_are_refused() {
        let readout = openjev();
        let criteria = (0..53).map(|index| (index.to_string(), Value::Null)).collect::<Map<_, _>>();
        assert!(readout
            .question(&json!({"type": "choice", "instructions": "?", "criteria": criteria}))
            .is_err());
        assert!(readout
            .question(&json!({"type": "score", "instructions": "?", "criteria": ["only"]}))
            .is_err());
        assert!(readout.question(&json!({"type": "choice", "criteria": {"a": null}})).is_err());
    }

    #[test]
    fn confidence_is_zero_when_uniform_and_one_when_certain() {
        assert_eq!(choice_confidence(&[0.25; 4]), 0.0);
        assert_eq!(choice_confidence(&[1.0, 0.0, 0.0]), 1.0);
        assert!(score_confidence(&[0.0, 1.0, 0.0]) > 0.999);
        assert!(score_confidence(&[0.5, 0.0, 0.5]) < 1e-9);
    }
}
