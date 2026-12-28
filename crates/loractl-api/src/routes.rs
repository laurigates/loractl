//! The HTTP endpoints: `POST /runs`, `DELETE /runs/{id}` and
//! `GET /runs/{id}/events`.

use crate::state::{self, AppState, RegisterError, StopRequest};
use axum::Router;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{delete, get, post};
use futures_core::Stream;
use loractl_core::TrainConfig;
use serde::Serialize;
use std::convert::Infallible;
use std::sync::Arc;
use subtle::ConstantTimeEq;

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/runs", post(create_run))
        .route("/runs/{id}", delete(stop_run))
        .route("/runs/{id}/events", get(run_events))
        // The auth gate wraps EVERY route (#62): a future endpoint added above
        // is authenticated by default, never open by omission.
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_bearer_token,
        ))
        .with_state(state)
}

/// Auth gate (#62): a no-op when no token is configured; otherwise every
/// request must present `Authorization: Bearer <token>` before it reaches a
/// handler — so a rejected request does no work (no body deserialization, no
/// registry lookup) and leaves no trace (no run, no id burned).
async fn require_bearer_token(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.config.api_token.as_deref() else {
        return next.run(request).await;
    };
    if bearer_token_matches(request.headers().get(header::AUTHORIZATION), expected) {
        return next.run(request).await;
    }
    // One message for missing, malformed, and wrong: the response must not
    // tell a caller how close they got.
    let mut response = error_response(StatusCode::UNAUTHORIZED, "missing or invalid bearer token");
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    response
}

/// True iff `header` is exactly `Bearer <expected>`. The scheme match is
/// case-insensitive (RFC 9110 §11.1); the token bytes are compared in
/// constant time, so a mismatch's timing does not reveal how many leading
/// bytes matched. (`ct_eq` short-circuits only on *length*, which an
/// attacker cannot exploit without the bytes themselves.)
fn bearer_token_matches(header: Option<&HeaderValue>, expected: &str) -> bool {
    let Some(value) = header.and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some((scheme, token)) = value.split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer") && bool::from(token.as_bytes().ct_eq(expected.as_bytes()))
}

/// `201 {"id":1,"events_url":"/runs/1/events"}` — a typed struct (not
/// `json!`) so the field order is stable for the golden test.
#[derive(Serialize)]
struct CreatedRun {
    id: u64,
    events_url: String,
}

#[derive(Serialize)]
struct ApiError {
    error: String,
}

fn error_response(status: StatusCode, error: impl Into<String>) -> Response {
    (
        status,
        Json(ApiError {
            error: error.into(),
        }),
    )
        .into_response()
}

/// Starts a run. An invalid body is rejected by the `Json` extractor (422)
/// before this handler runs, so no run is ever registered for it.
///
/// Four admission gates follow. The first and the third exist because the
/// endpoint is unauthenticated **by default** (#37 — the optional bearer gate,
/// #62, is [`require_bearer_token`] above):
///
/// 1. **Path confinement** — every client-supplied path is resolved under a
///    server-owned base and rejected (`400`) if it escapes it:
///    `output.dir`/`output.name` (writes) and `resume.from` (a read) under the
///    output base; `dataset.path`, `model.base` and the `model.*` file
///    overrides (reads, #224) under the input base. The config the trainer
///    runs with carries the *resolved* paths for all of these, never the
///    client's raw strings (`model.checkpoint` is validated and kept, since
///    core joins it onto the already-resolved `model.base`).
/// 2. **Config check** — [`Trainer::validate`](loractl_core::Trainer::validate)
///    on the trainer this config selects; a refusal is a `400` with its message.
/// 3. **Concurrency cap** — each run occupies a blocking thread doing real
///    compute; past the cap the request is refused (`429`) rather than queued,
///    so a client learns immediately instead of timing out.
/// 4. **One run per output directory** — two runs writing one directory
///    overwrite each other's checkpoints and optimizer state, so the second is
///    refused (`409`) while the first is in flight.
///
/// A refused request leaves no run behind and burns no id.
async fn create_run(
    State(state): State<Arc<AppState>>,
    Json(mut config): Json<TrainConfig>,
) -> Response {
    match crate::paths::confine_output(&state.output_base, &config.output.dir, &config.output.name)
    {
        Ok(dir) => config.output.dir = dir,
        Err(error) => return error_response(StatusCode::BAD_REQUEST, error),
    }
    // `resume.from` (#180) is the read twin of `output.dir`: the trainer opens
    // and parses whatever it names, so it goes through the same confinement.
    if let Some(from) = config.resume.from.clone() {
        match crate::paths::confine_resume(&state.output_base, &from) {
            Ok(path) => config.resume.from = Some(path),
            Err(error) => return error_response(StatusCode::BAD_REQUEST, error),
        }
    }

    // #224: dataset and model paths are reads too, and their load errors
    // stream back over SSE — confined under the input base.
    if let Err(error) = crate::paths::confine_inputs(&state.input_base, &mut config) {
        return error_response(StatusCode::BAD_REQUEST, error);
    }

    let trainer = (state.factory)(&config);
    if let Err(error) = trainer.validate(&config) {
        return error_response(StatusCode::BAD_REQUEST, format!("{error:#}"));
    }

    let (id, run) = match state.register_run(&config.output.dir) {
        Ok(registered) => registered,
        Err(RegisterError::Saturated) => {
            return error_response(
                StatusCode::TOO_MANY_REQUESTS,
                format!(
                    "too many concurrent runs (limit {}); retry when a run finishes",
                    state.config.max_concurrent_runs
                ),
            );
        }
        Err(RegisterError::OutputDirInUse(id)) => {
            return error_response(
                StatusCode::CONFLICT,
                format!(
                    "output.dir is in use by run {id}; pick another directory or retry when \
                     that run finishes"
                ),
            );
        }
    };

    state::spawn_run(Arc::clone(&state), id, run, config, trainer);
    (
        StatusCode::CREATED,
        Json(CreatedRun {
            id,
            events_url: format!("/runs/{id}/events"),
        }),
    )
        .into_response()
}

/// Asks a run to stop after its current step (`202`). The answer does not wait
/// for that: the run's event stream reports it with a `stopped` event, or with
/// `finished` if the last step was already running.
async fn stop_run(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    match state.stop_run(id) {
        StopRequest::Accepted => StatusCode::ACCEPTED.into_response(),
        StopRequest::AlreadyEnded => {
            error_response(StatusCode::CONFLICT, format!("run {id} has already ended"))
        }
        StopRequest::Unknown => error_response(StatusCode::NOT_FOUND, "unknown run id"),
    }
}

/// SSE stream: full replay from event 0, then live tail. Frames carry
/// `id:` = history index and `event:` = the JSON `type` discriminator;
/// keep-alive comment lines flow during long gaps.
async fn run_events(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    let Some(run) = state.get_run(id) else {
        return error_response(StatusCode::NOT_FOUND, "unknown run id");
    };
    let frames = state::subscribe(run);
    let stream = async_stream::stream! {
        let mut frames = std::pin::pin!(frames);
        while let Some(frame) =
            std::future::poll_fn(|cx| frames.as_mut().poll_next(cx)).await
        {
            yield Ok::<_, Infallible>(
                Event::default()
                    .id(frame.index.to_string())
                    .event(frame.kind)
                    .data(frame.json),
            );
        }
    };
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}
