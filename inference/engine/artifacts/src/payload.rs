//! Literal tokenizer and chat-template payloads carried by a container.
//!
//! These types deliberately preserve GGUF metadata rather than selecting a
//! tokenizer implementation or template/parser family.

use crate::{
    gguf::{Directory, Metadata, Scalar, Value},
    Error,
};

#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub struct TokenizerPayload {
    pub metadata: Vec<Metadata>,
}

impl TokenizerPayload {
    pub fn from_directory(directory: &Directory) -> Self {
        Self {
            metadata: directory
                .metadata
                .iter()
                .filter(|entry| {
                    entry.name.starts_with("tokenizer.")
                        && entry.name != "tokenizer.chat_template"
                        && !entry.name.starts_with("tokenizer.chat_template.")
                        // The index of the named templates: template
                        // metadata, which encodes nothing.
                        && entry.name != CHAT_TEMPLATE_INDEX
                })
                .cloned()
                .collect(),
        }
    }

    pub fn value(&self, name: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateSource {
    /// `default` for `tokenizer.chat_template`, otherwise the metadata suffix.
    pub name: String,
    pub source: String,
    pub provenance: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TemplatePayload {
    pub sources: Vec<TemplateSource>,
}

impl TemplatePayload {
    pub fn from_directory(directory: &Directory, provenance: &str) -> Result<Self, Error> {
        let has_unsuffixed_default = directory.value("tokenizer.chat_template").is_some();
        let mut sources = Vec::new();
        for entry in &directory.metadata {
            let name = if entry.name == "tokenizer.chat_template" {
                "default"
            } else if let Some(name) = entry.name.strip_prefix("tokenizer.chat_template.") {
                name
            } else {
                continue;
            };
            if name.is_empty() {
                return Err(Error::Invalid(
                    "GGUF chat-template variant has an empty name".into(),
                ));
            }
            if name == "default"
                && entry.name != "tokenizer.chat_template"
                && has_unsuffixed_default
            {
                continue;
            }
            let source = entry
                .value
                .string()
                .ok_or_else(|| Error::Invalid("GGUF chat template must be text".into()))?;
            sources.push(TemplateSource {
                name: name.to_owned(),
                source: source.to_owned(),
                provenance: format!("{provenance}#{}", entry.name),
            });
        }
        sources.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(Self { sources })
    }
}

/// The named template a decision model's prompts are rendered with
/// ([`DecisionPayload`]): no chat template, since it renders a question rather
/// than messages.
pub const DECISION_TEMPLATE: &str = "systemone";

/// The GGUF key listing a file's named chat templates (llama.cpp
/// `LLM_KV_TOKENIZER_CHAT_TEMPLATES`). The templates themselves are the
/// `tokenizer.chat_template.<name>` entries [`TemplatePayload`] reads.
const CHAT_TEMPLATE_INDEX: &str = "tokenizer.chat_templates";

/// A decision model's readout, as its GGUF declares it in
/// `<architecture>.decision.*` (llama.cpp's `/v1/systemone` convention): which
/// readout the model was trained for (`decision.type`, such as `openjev`) and
/// the temperature each question type's label scores are divided by before
/// their softmax (`decision.temperature.<question type>[.<option bucket>]`).
/// The prompt is the package's `systemone` chat template.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionPayload {
    pub kind: String,
    /// Temperature by name: a question type (`choice`, `score`, `noul`),
    /// optionally followed by `.` and an option-count bucket.
    pub temperatures: std::collections::BTreeMap<String, f64>,
}

impl DecisionPayload {
    /// The readout `directory` declares, if it declares one. Every key of
    /// the `decision.` namespace must be one this reads: a declared readout
    /// is either understood whole or refused.
    pub fn from_directory(directory: &Directory) -> Result<Option<Self>, Error> {
        let Some(architecture) = directory
            .value("general.architecture")
            .and_then(Value::string)
        else {
            return Ok(None);
        };
        let prefix = format!("{architecture}.decision.");
        let mut kind = None;
        let mut temperatures = std::collections::BTreeMap::new();
        for entry in &directory.metadata {
            let Some(key) = entry.name.strip_prefix(&prefix) else {
                continue;
            };
            if key == "type" {
                let value = entry.value.string().filter(|value| !value.is_empty());
                kind = Some(value.ok_or_else(|| {
                    Error::Invalid(format!("{} must be a non-empty string", entry.name))
                })?);
            } else if let Some(name) = key.strip_prefix("temperature.") {
                let temperature = match &entry.value {
                    Value::Scalar(Scalar::Float(value)) => Some(*value),
                    _ => None,
                }
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| {
                    Error::Invalid(format!("{} must be a positive number", entry.name))
                })?;
                if name.is_empty() {
                    return Err(Error::Invalid(format!("{} names no question type", entry.name)));
                }
                temperatures.insert(name.to_owned(), temperature);
            } else {
                return Err(Error::Invalid(format!(
                    "unrecognized decision metadata {}",
                    entry.name
                )));
            }
        }
        match kind {
            Some(kind) => Ok(Some(Self {
                kind: kind.to_owned(),
                temperatures,
            })),
            None if temperatures.is_empty() => Ok(None),
            None => Err(Error::Invalid(format!(
                "{prefix}temperature.* without {prefix}type"
            ))),
        }
    }
}
