//! TypeSafe's System One protocol (`POST /v1/systemone`), as llama.cpp serves
//! it for decision models: a state and named questions, each answered with a
//! typed decision read from the model's label logits.
use crate::error::ApiError;
use crate::{with_request_id, Serving};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use magnitude_engine::chat::DecisionRequest;
use serde_json::{json, Value};

/// Answer a decision request.
#[tracing::instrument(
    name = "serving.systemone",
    skip_all,
    fields(decision.id = tracing::field::Empty, model.id = tracing::field::Empty),
    err(Debug)
)]
pub async fn systemone(
    State(state): State<Serving>,
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(body) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    let Value::Object(mut body) = body else {
        return Err(ApiError::invalid("the request body must be an object"));
    };
    let model = match body.remove("model") {
        Some(Value::String(model)) if !model.is_empty() => model,
        _ => return Err(ApiError::invalid("\"model\" must be provided").with_param("model")),
    };
    let decision_state = match body.remove("state") {
        Some(Value::Null) | None => {
            return Err(ApiError::invalid("\"state\" must be provided").with_param("state"))
        }
        Some(decision_state) => decision_state,
    };
    let questions = match body.remove("questions") {
        Some(Value::Object(questions)) if !questions.is_empty() => questions,
        _ => {
            return Err(ApiError::invalid("\"questions\" must be a non-empty object")
                .with_param("questions"))
        }
    };
    match body.remove("images") {
        None | Some(Value::Null) => {}
        Some(Value::Array(images)) if images.is_empty() => {}
        Some(_) => {
            return Err(ApiError::invalid("image input is not supported for decisions")
                .with_param("images"))
        }
    }
    if body.contains_key("assets") {
        return Err(
            ApiError::invalid("image input is not supported for decisions").with_param("assets"),
        );
    }
    let id = state.next_id("systemone-icn-");
    let span = tracing::Span::current();
    span.record("decision.id", id.as_str());
    span.record("model.id", model.as_str());
    let invocation = state
        .models
        .invoke(&model, None)
        .await
        .map_err(|error| ApiError::from(error).with_param("model"))?;
    let decided = invocation
        .decide(DecisionRequest {
            state: decision_state,
            questions,
        })
        .await?;
    let response = Json(json!({
        "id": id,
        "model": model,
        "answers": decided.answers,
        "usage": {"input_tokens": decided.input_tokens, "output_tokens": 0},
    }))
    .into_response();
    Ok(with_request_id(response, &id))
}
