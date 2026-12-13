use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Json,
    },
};
use futures::StreamExt;
use serde_json::Value;
use std::{
    convert::Infallible,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{sync::RwLock, task};
use tokio_stream::wrappers::ReceiverStream;

/// Maximum size for error response bodies to prevent DoS (10KB)
const MAX_ERROR_BODY_SIZE: usize = 10 * 1024;

/// Maximum size for input content to prevent memory exhaustion (5MB)
const MAX_INPUT_CONTENT_SIZE: usize = 5 * 1024 * 1024;
const REALTIME_ITEM_OBJECT: &str = "realtime.item";
use crate::models::{
    App, ChatCompletionChunk, IncompleteDetails, OutputContent, OutputItem, Response,
    ResponseReasoningState, ResponseRequest, StreamEvent, TokenDetails, Usage,
};
use crate::services::{
    build_model_list_content, convert_to_chat_completions, extract_client_key,
    get_available_models, mask_token, model_supports_feature, normalize_model_name, ClientToolName,
    SseEventParser, ToolNames,
};
use crate::utils::{
    dump_backend_chunk, dump_backend_request, dump_request, dump_stream_event,
    extract_xml_tool_calls,
};

/// Track state of a tool call as it streams
#[derive(Debug, Clone)]
struct ToolCallState {
    call_id: String,
    item_id: String,
    type_: String,
    name: Option<String>,
    arguments: String,
    item_added: bool,     // Whether we've sent the output_item.added event
    end_emitted: bool,    // Whether we've emitted output_tool_call.end/legacy done events
    pending_args: String, // Arguments buffered before name arrives
}

/// Helper to assign monotonic event and sequence identifiers
struct EventSequencer {
    next_event_id: u64,
    next_sequence: u32,
}

impl EventSequencer {
    fn new() -> Self {
        Self {
            next_event_id: 0,
            next_sequence: 0,
        }
    }

    fn prepare(
        &mut self,
        mut event: StreamEvent,
        response_id: &str,
    ) -> Result<(String, u32), serde_json::Error> {
        self.next_event_id = self.next_event_id.saturating_add(1);
        self.next_sequence = self.next_sequence.saturating_add(1);

        let event_id = format!("evt_{response_id}_{:016x}", self.next_event_id);
        event.event_id = Some(event_id);
        event.response_id = Some(response_id.to_string());
        event.sequence_number = Some(self.next_sequence);

        let sequence_number = self.next_sequence;
        let json = serde_json::to_string(&event)?;

        Ok((json, sequence_number))
    }
}

/// Helper to serialize, log, and dispatch stream events
async fn dispatch_event(
    tx: &tokio::sync::mpsc::Sender<String>,
    sequencer: &mut EventSequencer,
    response_id: &str,
    request_id: &str,
    event: StreamEvent,
) {
    let event_type = event.type_.clone();
    match sequencer.prepare(event, response_id) {
        Ok((json, sequence_number)) => {
            dump_stream_event(&json, request_id, sequence_number);
            let _ = tx.send(json).await;
        }
        Err(err) => {
            log::error!("❌ Failed to serialize stream event {}: {err}", event_type);
        }
    }
}

async fn emit_tool_call_begin_events(
    tx: &tokio::sync::mpsc::Sender<String>,
    sequencer: &mut EventSequencer,
    response_id: &str,
    request_id: &str,
    item_id: &str,
    call_id: &str,
    tool: &ClientToolName,
    output_index: u32,
) {
    let begin_event = StreamEvent {
        type_: "response.output_tool_call.begin".to_string(),
        response: None,
        event_id: None,
        response_id: None,
        item_id: Some(item_id.to_string()),
        output_index: Some(output_index),
        content_index: None,
        delta: None,
        text: None,
        item: None,
        sequence_number: None,
        call_id: Some(call_id.to_string()),
        name: Some(tool.name.clone()),
        arguments: None,
        error: None,
        part: None,
    };

    dispatch_event(tx, sequencer, response_id, request_id, begin_event).await;

    let legacy_event = StreamEvent {
        type_: "response.output_item.added".to_string(),
        response: None,
        event_id: None,
        response_id: None,
        item_id: Some(item_id.to_string()),
        output_index: Some(output_index),
        content_index: None,
        delta: None,
        text: None,
        item: Some(OutputItem {
            id: item_id.to_string(),
            object: REALTIME_ITEM_OBJECT.to_string(),
            type_: "function_call".to_string(),
            status: "in_progress".to_string(),
            role: None,
            content: None,
            call_id: Some(call_id.to_string()),
            name: Some(tool.name.clone()),
            namespace: tool.namespace.clone(),
            arguments: Some(String::new()),
            output: None,
        }),
        sequence_number: None,
        call_id: Some(call_id.to_string()),
        name: None,
        arguments: None,
        error: None,
        part: None,
    };

    dispatch_event(tx, sequencer, response_id, request_id, legacy_event).await;
}

/// Announce a streamed tool call (output_tool_call.begin and output_item.added) under its
/// client name, then send the arguments that arrived before.
async fn announce_tool_call(
    tx: &tokio::sync::mpsc::Sender<String>,
    sequencer: &mut EventSequencer,
    response_id: &str,
    request_id: &str,
    call_state: &mut ToolCallState,
    output_index: u32,
    tool_names: &ToolNames,
) {
    call_state.item_added = true;
    let backend_name = call_state.name.as_deref().unwrap_or("function_call");
    log::info!("🔧 Tool call started: {backend_name} (output index {output_index})");
    emit_tool_call_begin_events(
        tx,
        sequencer,
        response_id,
        request_id,
        &call_state.item_id,
        &call_state.call_id,
        &tool_names.client_name(backend_name),
        output_index,
    )
    .await;
    if !call_state.pending_args.is_empty() {
        emit_tool_call_delta_events(
            tx,
            sequencer,
            response_id,
            request_id,
            &call_state.item_id,
            &call_state.call_id,
            output_index,
            &call_state.pending_args,
        )
        .await;
        let pending = std::mem::take(&mut call_state.pending_args);
        call_state.arguments.push_str(&pending);
    }
}

async fn emit_tool_call_delta_events(
    tx: &tokio::sync::mpsc::Sender<String>,
    sequencer: &mut EventSequencer,
    response_id: &str,
    request_id: &str,
    item_id: &str,
    call_id: &str,
    output_index: u32,
    delta: &str,
) {
    let delta_string = delta.to_string();

    let modern_event = StreamEvent {
        type_: "response.output_tool_call.delta".to_string(),
        response: None,
        event_id: None,
        response_id: None,
        item_id: Some(item_id.to_string()),
        output_index: Some(output_index),
        content_index: None,
        delta: Some(delta_string.clone()),
        text: None,
        item: None,
        sequence_number: None,
        call_id: Some(call_id.to_string()),
        name: None,
        arguments: None,
        error: None,
        part: None,
    };

    dispatch_event(tx, sequencer, response_id, request_id, modern_event).await;

    let legacy_event = StreamEvent {
        type_: "response.function_call_arguments.delta".to_string(),
        response: None,
        event_id: None,
        response_id: None,
        item_id: Some(item_id.to_string()),
        output_index: Some(output_index),
        content_index: None,
        delta: Some(delta_string),
        text: None,
        item: None,
        sequence_number: None,
        call_id: Some(call_id.to_string()),
        name: None,
        arguments: None,
        error: None,
        part: None,
    };

    dispatch_event(tx, sequencer, response_id, request_id, legacy_event).await;
}

async fn emit_tool_call_end_event(
    tx: &tokio::sync::mpsc::Sender<String>,
    sequencer: &mut EventSequencer,
    response_id: &str,
    request_id: &str,
    item_id: &str,
    call_id: &str,
    output_index: u32,
    function_name: &str,
    arguments: &str,
) {
    let end_event = StreamEvent {
        type_: "response.output_tool_call.end".to_string(),
        response: None,
        event_id: None,
        response_id: None,
        item_id: Some(item_id.to_string()),
        output_index: Some(output_index),
        content_index: None,
        delta: None,
        text: None,
        item: None,
        sequence_number: None,
        call_id: Some(call_id.to_string()),
        name: Some(function_name.to_string()),
        arguments: Some(arguments.to_string()),
        error: None,
        part: None,
    };

    dispatch_event(tx, sequencer, response_id, request_id, end_event).await;
}

/// An `output_text` content part, as `response.content_part.added` and `.done` carry it.
fn output_text_part(text: &str) -> Value {
    serde_json::json!({"type": "output_text", "text": text, "annotations": []})
}

/// Record a circuit breaker failure asynchronously
#[inline]
fn record_circuit_breaker_failure(cb: Arc<RwLock<crate::models::CircuitBreakerState>>) {
    task::spawn(async move {
        cb.write().await.record_failure();
    });
}

fn warn_unsupported_features(req: &ResponseRequest) {
    if let Some(include) = &req.include {
        if !include.is_empty() {
            log::warn!(
                "⚠️  'include' values {:?} are not supported by this proxy and will be ignored",
                include
            );
        }
    }

    if let Some(stream_options) = &req.stream_options {
        if stream_options.include_obfuscation.is_some() {
            log::warn!("⚠️  stream_options.include_obfuscation is not supported");
        }
    }

    if req.conversation.is_some() {
        log::warn!("⚠️  conversation references are ignored (proxy is stateless)");
    }

    if req.previous_response_id.is_some() {
        log::warn!("⚠️  previous_response_id is ignored (proxy is stateless)");
    }

    if let Some(reasoning) = &req.reasoning {
        if reasoning.summary.is_some() || reasoning.generate_summary.is_some() {
            log::warn!("⚠️  reasoning summary preferences are not supported and will be ignored");
        }
    }

    if req.max_tool_calls.is_some() {
        log::warn!("⚠️  max_tool_calls is not enforced");
    }

    if let Some(text) = &req.text {
        if text.verbosity.is_some() {
            log::warn!("⚠️  text.verbosity is not supported");
        }
    }

    if req.safety_identifier.is_some() {
        log::warn!("⚠️  safety_identifier is not forwarded to the backend");
    }

    if req.prompt_cache_key.is_some() {
        log::warn!("⚠️  prompt_cache_key is not forwarded to the backend");
    }

    if req.service_tier.is_some() {
        log::warn!("⚠️  service_tier overrides are not supported");
    }
}

/// `POST /v1/responses`. The proxy's own errors (invalid requests, an unreachable backend) are
/// OpenAI error bodies too, whose `code` names the error.
pub async fn create_response(
    state: State<App>,
    headers: HeaderMap,
    body: String,
) -> axum::response::Response {
    match respond(state, headers, body).await {
        Ok(response) => response,
        Err((status, code)) => openai_error_response(status, &BackendError::named(code)),
    }
}

async fn respond(
    State(app): State<App>,
    headers: HeaderMap,
    body: String,
) -> Result<axum::response::Response, (StatusCode, &'static str)> {
    let request_start = SystemTime::now();
    let request_id = format!(
        "{:x}",
        request_start.duration_since(UNIX_EPOCH).unwrap().as_nanos()
    );

    // Dump full request to logs
    dump_request(&body, &request_id);

    // Log request body for debugging (truncate if too large)
    if log::log_enabled!(log::Level::Debug) {
        let preview = if body.len() > 1000 {
            format!("{}... ({} total bytes)", &body[..1000], body.len())
        } else {
            body.clone()
        };
        log::debug!("📥 [{}] Incoming request body: {}", request_id, preview);
    }

    // Parse request - detect if it's Chat Completions or Responses format
    let is_chat_completions_format = body.contains("\"messages\"") && !body.contains("\"input\"");

    let req: ResponseRequest = match serde_json::from_str(&body) {
        Ok(r) => r,
        Err(e) => {
            log::error!("❌ Failed to parse request: {}", e);
            log::error!(
                "❌ Request body (first 500 chars): {}",
                &body[..body.len().min(500)]
            );
            return Err((StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_format"));
        }
    };

    if is_chat_completions_format {
        log::info!("📨 Detected Chat Completions format request (using messages field)");
    }

    // As in the OpenAI Responses API, a response streams only with `stream: true`; otherwise
    // the final Response object is returned as one JSON body. The backend always streams.
    let client_wants_stream = req.stream.unwrap_or(false);

    if req.store.unwrap_or(false) {
        log::warn!("⚠️  'store' flag requested but persistence is not supported; ignoring");
    }

    if req.background.unwrap_or(false) {
        log::error!("❌ Background responses are not supported by this proxy");
        return Err((StatusCode::BAD_REQUEST, "background_not_supported"));
    }

    if req.prompt.is_some() {
        log::error!("❌ Prompt template references are not supported by this proxy");
        return Err((StatusCode::BAD_REQUEST, "prompt_reference_not_supported"));
    }

    // Circuit breaker check
    {
        let mut cb = app.circuit_breaker.write().await;
        if !cb.should_allow_request() {
            log::error!("🔴 Circuit breaker is open - rejecting request");
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "backend_unavailable_circuit_open",
            ));
        }
    }

    // Request validation
    if let Some(crate::models::ResponseInput::Array(items)) = &req.input {
        if items.len() > 1000 {
            log::warn!(
                "❌ Validation failed: too many input items ({})",
                items.len()
            );
            return Err((StatusCode::BAD_REQUEST, "too_many_messages"));
        }
    }

    // Validate max_output_tokens if provided
    if let Some(max_tokens) = req.max_output_tokens {
        if !(1..=100_000).contains(&max_tokens) {
            log::warn!(
                "❌ Validation failed: max_output_tokens out of range ({})",
                max_tokens
            );
            return Err((StatusCode::BAD_REQUEST, "invalid_max_tokens"));
        }
    }

    // Validate instructions length if provided
    if let Some(ref instructions) = req.instructions {
        if instructions.len() > 100 * 1024 {
            // 100KB limit
            log::warn!(
                "❌ Validation failed: instructions too large ({} bytes)",
                instructions.len()
            );
            return Err((StatusCode::BAD_REQUEST, "instructions_too_large"));
        }
    }

    // Validate input content size to prevent memory exhaustion
    if let Some(ref input) = req.input {
        let input_size = estimate_input_size(input);
        if input_size > MAX_INPUT_CONTENT_SIZE {
            log::warn!(
                "❌ Validation failed: input content too large ({} bytes, max {} bytes)",
                input_size,
                MAX_INPUT_CONTENT_SIZE
            );
            return Err((StatusCode::PAYLOAD_TOO_LARGE, "input_content_too_large"));
        }
    }

    if let Some(top_logprobs) = req.top_logprobs {
        if top_logprobs > 20 {
            log::warn!(
                "❌ Validation failed: top_logprobs out of range ({})",
                top_logprobs
            );
            return Err((StatusCode::BAD_REQUEST, "invalid_top_logprobs"));
        }
    }

    warn_unsupported_features(&req);

    // Extract and validate auth
    let client_key = extract_client_key(&headers);

    if let Some(key) = &client_key {
        log::info!("🔑 Client API Key: Bearer {}", mask_token(key));
    } else {
        log::warn!("❌ No client API key provided");
        return Err((StatusCode::UNAUTHORIZED, "missing_api_key"));
    }

    // Extract and normalize model name
    let requested_model = req
        .model
        .clone()
        .ok_or((StatusCode::BAD_REQUEST, "model_required"))?;

    // Normalize model name (use Arc to avoid string clones for error/metrics)
    let backend_model: Arc<str> = Arc::from(normalize_model_name(&requested_model, &app).await);
    let backend_model_for_error = Arc::clone(&backend_model);
    let backend_model_for_metrics = Arc::clone(&backend_model);

    // Check model capability for tool calling
    let supports_native_tools = model_supports_feature(&backend_model, "tools", &app).await
        || model_supports_feature(&backend_model, "function_calling", &app).await;

    if req.tools.is_some() {
        if !supports_native_tools {
            log::warn!(
                "⚠️ Model '{}' may not support native tool calling - XML tool instruction will be injected",
                backend_model
            );
        } else {
            log::debug!("✅ Model '{}' supports native tool calling", backend_model);
        }
    }

    // Backend names for the functions of namespace tools, used both ways.
    let tool_names = ToolNames::for_request(&req);

    // Convert Responses API request to Chat Completions format
    let chat_req = match convert_to_chat_completions(&req, supports_native_tools, &tool_names) {
        Ok(mut cr) => {
            // Ensure the normalized model name is used in the converted request
            cr.model = backend_model.to_string();
            cr
        }
        Err(e) => {
            log::error!("❌ Request conversion failed: {}", e);
            return Err((StatusCode::BAD_REQUEST, "invalid_request"));
        }
    };

    // Add detailed tool logging for debugging
    if let Some(ref tools) = req.tools {
        log::info!("🔧 Original request contains {} tool(s)", tools.len());
        for tool in tools {
            let func_def = tool.function_def();
            log::debug!("   - Tool type: {}, name: {}", tool.type_(), func_def.name);
        }
    }

    // Log what tools are being sent to backend
    if let Some(ref tools) = chat_req.tools {
        log::info!("🔧 Sending {} tool(s) to backend", tools.len());
        for tool in tools {
            let crate::models::ChatTool::Function { type_, .. } = tool;
            log::debug!("   - Backend tool type: {}", type_);
        }
    } else {
        log::info!("🔧 No tools being sent to backend");
    }

    // Check for non-function tools that might not be supported
    if let Some(ref tools) = req.tools {
        let non_function_tools: Vec<String> = tools
            .iter()
            .filter_map(|tool| match tool {
                crate::models::Tool::Nested { type_, .. } if type_ != "function" => {
                    Some(type_.clone())
                }
                crate::models::Tool::Flat { type_, .. } if type_ != "function" => {
                    Some(type_.clone())
                }
                _ => None,
            })
            .collect();

        if !non_function_tools.is_empty() {
            log::warn!("⚠️ Request contains non-function tools: {} - these may not work with Chat Completions API backends like Chutes.ai", non_function_tools.join(", "));
            log::warn!(
                "💡 For reliable tool calling, use only 'function' type tools with this proxy"
            );
        }
    }

    log::info!(
        "📨 Request: model={}, messages={}, stream={}, backend={}",
        backend_model.as_ref(),
        chat_req.messages.len(),
        chat_req.stream,
        app.backend_url
    );

    // Build the backend request
    let mut backend_req = app
        .client
        .post(&app.backend_url)
        .header("content-type", "application/json");

    // Forward client headers, skipping hop-by-hop and headers we set ourselves
    for (name, value) in headers.iter() {
        match name.as_str() {
            "host" | "connection" | "keep-alive" | "transfer-encoding" | "upgrade"
            | "proxy-authenticate" | "proxy-authorization" | "te" | "trailers"
            | "content-type" | "content-length" => {}
            _ => {
                backend_req = backend_req.header(name, value);
            }
        }
    }

    if let Some(host) = &app.backend_host_header {
        backend_req = backend_req.header("host", host);
    }

    if client_key.is_some() {
        log::info!("🔄 Auth: Forwarding client key to backend");
    }

    // Send request to backend
    log::debug!(
        "🚀 [{}] Sending request to backend with {} messages",
        request_id,
        chat_req.messages.len()
    );

    // Dump backend request
    if let Ok(backend_body) = serde_json::to_string(&chat_req) {
        dump_backend_request(&backend_body, &request_id);
    }

    let res = backend_req.json(&chat_req).send().await.map_err(|e| {
        log::error!("❌ Backend connection failed: {}", e);
        record_circuit_breaker_failure(app.circuit_breaker.clone());
        if e.is_timeout() {
            (StatusCode::GATEWAY_TIMEOUT, "backend_timeout")
        } else {
            (StatusCode::BAD_GATEWAY, "backend_unavailable")
        }
    })?;

    let status = res.status();
    log::debug!("📥 Backend response status: {}", status);

    // Handle non-success responses
    if !status.is_success() {
        // Client errors (bad key, unknown model, balance, per-user rate limits, rejected
        // parameters) say nothing about backend health; only 5xx answers count.
        if status.is_server_error() {
            record_circuit_breaker_failure(app.circuit_breaker.clone());
        }

        let retry_after = res.headers().get(reqwest::header::RETRY_AFTER).cloned();
        let error_body = read_bounded_error(res).await;

        log::error!(
            "❌ Backend returned error: {} {} - {} ({} bytes)",
            status.as_u16(),
            status.canonical_reason().unwrap_or(""),
            &error_body[..error_body.len().min(200)], // Log first 200 chars
            error_body.len()
        );

        // The backend's status and error, as JSON, for streaming requests too: the Responses
        // API answers a request it rejects with an HTTP error before any stream starts.
        let mut error = BackendError::from_body(&error_body);
        if status == StatusCode::NOT_FOUND {
            let models = get_available_models(&app).await;
            if !models.is_empty() {
                error.message = build_model_list_content(&backend_model_for_error, &models);
            }
        }
        let mut response = openai_error_response(status, &error);
        if let Some(retry_after) = retry_after {
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, retry_after);
        }
        return Ok(response);
    }

    log::info!("✅ Backend responded successfully ({})", status);

    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    let model_for_response = Arc::clone(&backend_model);

    // Clone request parameters to echo back in response
    let req_instructions = req.instructions.clone();
    let req_tools = req.tools.clone();
    let req_tool_choice = req.tool_choice.clone();
    let req_parallel_tool_calls = req.parallel_tool_calls;
    let req_temperature = req.temperature;
    let req_top_p = req.top_p;
    let req_max_output_tokens = req.max_output_tokens;
    let req_metadata = req.metadata.clone();
    let req_store = Some(false);
    let req_previous_response_id = req.previous_response_id.clone();
    let req_reasoning_state = req.reasoning.as_ref().map(ResponseReasoningState::from);
    let req_background = req.background;
    let req_max_tool_calls = req.max_tool_calls;
    let req_text = req.text.clone();
    let req_prompt = req.prompt.clone();
    let req_truncation = req.truncation.clone();
    let req_conversation = req.conversation.clone();
    let req_top_logprobs = req.top_logprobs;
    let req_user = req.user.clone();
    let req_safety_identifier = req.safety_identifier.clone();
    let req_prompt_cache_key = req.prompt_cache_key.clone();
    let req_service_tier = req.service_tier.clone();

    // Clone request_id for logging in spawn
    let request_id_clone = request_id.clone();

    // Spawn streaming task
    tokio::spawn(async move {
        let request_id = request_id_clone;
        log::debug!("🎬 Streaming task started");

        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let created_at = timestamp.as_secs();
        let id_seed = format!("{}_{}", request_id, timestamp.as_nanos());
        let response_id = format!("resp_{}", request_id);
        let message_id = format!("msg_{}", id_seed);
        let reasoning_id_seed = format!("reasoning_{}", id_seed);
        let mut sequencer = EventSequencer::new();

        // Send response.created event
        let created_event = StreamEvent {
            type_: "response.created".to_string(),
            response: Some(Response {
                id: response_id.clone(),
                object: "response".to_string(),
                created_at,
                status: "in_progress".to_string(),
                error: None,
                incomplete_details: None,
                model: Some(model_for_response.to_string()),
                output: vec![],
                usage: None,
                metadata: req_metadata.clone(),
                // Echo back request parameters
                instructions: req_instructions.clone(),
                tools: req_tools.clone(),
                tool_choice: req_tool_choice.clone(),
                parallel_tool_calls: req_parallel_tool_calls,
                temperature: req_temperature,
                top_p: req_top_p,
                max_output_tokens: req_max_output_tokens,
                store: req_store,
                previous_response_id: req_previous_response_id.clone(),
                reasoning: req_reasoning_state.clone(),
                background: req_background,
                max_tool_calls: req_max_tool_calls,
                text: req_text.clone(),
                prompt: req_prompt.clone(),
                truncation: req_truncation.clone(),
                conversation: req_conversation.clone(),
                top_logprobs: req_top_logprobs,
                user: req_user.clone(),
                safety_identifier: req_safety_identifier.clone(),
                prompt_cache_key: req_prompt_cache_key.clone(),
                service_tier: req_service_tier.clone(),
            }),
            event_id: None,
            response_id: None,
            item_id: None,
            output_index: None,
            content_index: None,
            delta: None,
            text: None,
            item: None,
            sequence_number: None,
            call_id: None,
            name: None,
            arguments: None,
            error: None,
            part: None,
        };
        let in_progress_event = StreamEvent {
            type_: "response.in_progress".to_string(),
            response: created_event.response.clone(),
            ..StreamEvent::default()
        };
        dispatch_event(
            &tx,
            &mut sequencer,
            &response_id,
            &request_id,
            created_event,
        )
        .await;
        dispatch_event(
            &tx,
            &mut sequencer,
            &response_id,
            &request_id,
            in_progress_event,
        )
        .await;

        // Send output_item.added event
        let item_added_event = StreamEvent {
            type_: "response.output_item.added".to_string(),
            response: None,
            item_id: Some(message_id.clone()),
            output_index: Some(0),
            content_index: None,
            delta: None,
            text: None,
            item: Some(OutputItem {
                id: message_id.clone(),
                object: REALTIME_ITEM_OBJECT.to_string(),
                type_: "message".to_string(),
                status: "in_progress".to_string(),
                role: Some("assistant".to_string()),
                content: Some(vec![]),
                call_id: None,
                name: None,
                namespace: None,
                arguments: None,
                output: None,
            }),
            event_id: None,
            response_id: None,
            sequence_number: None,
            call_id: None,
            name: None,
            arguments: None,
            error: None,
            part: None,
        };
        dispatch_event(
            &tx,
            &mut sequencer,
            &response_id,
            &request_id,
            item_added_event,
        )
        .await;

        // Send content_part.added event
        let content_added_event = StreamEvent {
            type_: "response.content_part.added".to_string(),
            part: Some(output_text_part("")),
            response: None,
            item_id: Some(message_id.clone()),
            output_index: Some(0),
            content_index: Some(0),
            delta: None,
            text: None,
            item: None,
            event_id: None,
            response_id: None,
            sequence_number: None,
            call_id: None,
            name: None,
            arguments: None,
            error: None,
        };
        dispatch_event(
            &tx,
            &mut sequencer,
            &response_id,
            &request_id,
            content_added_event,
        )
        .await;

        let mut bytes_stream = res.bytes_stream();
        let mut sse_parser = SseEventParser::new();
        let mut accumulated_text = String::new();
        let mut accumulated_reasoning = String::new();
        let mut reasoning_started = false;
        let mut reasoning_item_id: Option<String> = None;
        let mut done = false;
        let mut final_status = "completed";
        // Whether the backend sent a finish reason.
        let mut finish_seen = false;
        // Why the response is incomplete, when the backend's finish reason makes it so.
        let mut incomplete_reason: Option<&'static str> = None;
        // Why the backend failed after the stream started, sent as response.failed.
        let mut stream_error: Option<BackendError> = None;
        let mut total_input_tokens = 0u32;
        let mut total_output_tokens = 0u32;
        let mut backend_chunk_num = 0u32;

        // Tool call tracking
        use std::collections::HashMap;
        let mut tool_calls: HashMap<usize, ToolCallState> = HashMap::new();
        let mut next_xml_index: usize = 0; // Track next available index for XML tool calls

        // XML buffering - track if we're waiting for closing tag
        let mut xml_buffering = false;

        // Process streaming response
        while let Some(item) = bytes_stream.next().await {
            let chunk = match item {
                Ok(chunk) => chunk,
                Err(e) => {
                    log::error!("❌ Error reading chunk from stream: {}", e);
                    final_status = "failed";
                    stream_error =
                        Some(BackendError::message("The backend stream was interrupted."));
                    break;
                }
            };

            for payload in sse_parser.push_and_drain_events(&chunk) {
                let data = payload.trim();

                // Dump backend chunk
                backend_chunk_num += 1;
                dump_backend_chunk(data, &request_id, backend_chunk_num);

                if data == "[DONE]" {
                    log::debug!("🏁 [{}] Received [DONE] marker from backend", request_id);
                    done = true;
                    break;
                }
                if data.is_empty() {
                    continue;
                }

                let parsed: Result<ChatCompletionChunk, _> = serde_json::from_str(data);

                let chunk = match parsed {
                    Ok(c) => c,
                    Err(e) => {
                        log::warn!("⚠️  Failed to parse chunk: {}", e);
                        continue;
                    }
                };

                // Handle error in chunk
                if let Some(error) = &chunk.error {
                    log::error!("❌ Backend returned error in chunk: {:?}", error);
                    final_status = "failed";
                    stream_error = Some(BackendError::from_stream(error));
                    done = true;
                    break;
                }

                // Capture usage if provided. With include_usage it arrives in a final chunk
                // with empty choices, so read it before skipping those.
                if let Some(usage) = &chunk.usage {
                    if let Some(prompt) = usage.prompt_tokens {
                        total_input_tokens = prompt;
                    }
                    if let Some(completion) = usage.completion_tokens {
                        total_output_tokens = completion;
                    }
                }

                if chunk.choices.is_empty() {
                    continue;
                }

                let choice = &chunk.choices[0];

                // Update final status based on finish_reason
                if let Some(reason) = &choice.finish_reason {
                    finish_seen = true;
                    final_status = crate::services::translate_finish_reason(Some(reason));
                    incomplete_reason = crate::services::incomplete_reason(reason);
                    log::debug!(
                        "📍 Backend finish_reason: {} → status: {}",
                        reason,
                        final_status
                    );
                }

                // Handle complete message (non-streaming fallback)
                if let Some(message) = &choice.message {
                    if let Some(content) = message.get("content").and_then(|v| v.as_str()) {
                        accumulated_text.push_str(content);

                        // Send delta event
                        let delta_event = StreamEvent {
                            type_: "response.output_text.delta".to_string(),
                            response: None,
                            event_id: None,
                            response_id: None,
                            item_id: Some(message_id.clone()),
                            output_index: Some(0),
                            content_index: Some(0),
                            delta: Some(content.to_string()),
                            text: None,
                            item: None,
                            sequence_number: None,
                            call_id: None,
                            name: None,
                            arguments: None,
                            error: None,
                            part: None,
                        };

                        dispatch_event(&tx, &mut sequencer, &response_id, &request_id, delta_event)
                            .await;
                    }
                    continue;
                }

                // Handle streaming delta
                if let Some(delta) = &choice.delta {
                    // Handle reasoning content (for reasoning models)
                    if let Some(reasoning) = &delta.reasoning_content {
                        if !reasoning.is_empty() {
                            accumulated_reasoning.push_str(reasoning);

                            // Start reasoning item if not started
                            if !reasoning_started {
                                reasoning_item_id = Some(reasoning_id_seed.clone());
                                reasoning_started = true;
                                log::info!(
                                    "🧠 Reasoning content detected, emitting reasoning events"
                                );
                            }

                            // Send reasoning delta event
                            let reasoning_delta_event = StreamEvent {
                                type_: "response.reasoning_text.delta".to_string(),
                                response: None,
                                event_id: None,
                                response_id: None,
                                item_id: reasoning_item_id.clone(),
                                output_index: Some(0),
                                content_index: Some(0),
                                delta: Some(reasoning.clone()),
                                text: None,
                                item: None,
                                sequence_number: None,
                                call_id: None,
                                name: None,
                                arguments: None,
                                error: None,
                                part: None,
                            };

                            dispatch_event(
                                &tx,
                                &mut sequencer,
                                &response_id,
                                &request_id,
                                reasoning_delta_event,
                            )
                            .await;
                        }
                    }

                    // Handle regular text content
                    if let Some(content) = &delta.content {
                        if let Some(content_text) = extract_text_delta(content) {
                            if !content_text.is_empty() {
                                accumulated_text.push_str(&content_text);

                                // Check if we should start XML buffering
                                if !xml_buffering && content_text.contains("<function=") {
                                    xml_buffering = true;
                                    log::debug!(
                                        "🔍 Started XML buffering - detected <function= tag"
                                    );
                                }

                                // If buffering, check if we have the closing tag
                                if xml_buffering {
                                    // Check if we now have a complete XML tool call (has closing tag)
                                    if accumulated_text.contains("</tool_call>")
                                        || accumulated_text.contains("</function>")
                                    {
                                        log::debug!(
                                            "🔍 Found closing tag - extracting XML tool calls"
                                        );

                                        // Extract and convert XML to function calls
                                        let (cleaned, xml_calls) =
                                            extract_xml_tool_calls(&accumulated_text);

                                        if !xml_calls.is_empty() {
                                            log::warn!(
                                                "⚠️ Converted {} XML-style tool call(s) to proper function calls",
                                                xml_calls.len()
                                            );

                                            // Replace accumulated text with cleaned version
                                            accumulated_text = cleaned;

                                            // Convert each XML call to function call events
                                            for xml_call in xml_calls.into_iter() {
                                                // Find next available index to avoid collisions with native tool calls
                                                while tool_calls.contains_key(&next_xml_index) {
                                                    next_xml_index += 1;
                                                }
                                                let call_idx = next_xml_index;
                                                next_xml_index += 1;

                                                let call_id =
                                                    format!("call_xml_{}_{}", request_id, call_idx);
                                                let item_id = call_id.clone();

                                                let call_state = ToolCallState {
                                                    call_id: call_id.clone(),
                                                    item_id: item_id.clone(),
                                                    type_: "function".to_string(),
                                                    name: Some(xml_call.name.clone()),
                                                    arguments: xml_call.arguments.clone(),
                                                    item_added: true,
                                                    end_emitted: false,
                                                    pending_args: String::new(),
                                                };

                                                tool_calls.insert(call_idx, call_state.clone());

                                                let output_idx = (call_idx + 1) as u32;
                                                let tool = tool_names.client_name(&xml_call.name);
                                                emit_tool_call_begin_events(
                                                    &tx,
                                                    &mut sequencer,
                                                    &response_id,
                                                    &request_id,
                                                    &item_id,
                                                    &call_id,
                                                    &tool,
                                                    output_idx,
                                                )
                                                .await;

                                                emit_tool_call_delta_events(
                                                    &tx,
                                                    &mut sequencer,
                                                    &response_id,
                                                    &request_id,
                                                    &item_id,
                                                    &call_id,
                                                    output_idx,
                                                    &xml_call.arguments,
                                                )
                                                .await;

                                                emit_tool_call_end_event(
                                                    &tx,
                                                    &mut sequencer,
                                                    &response_id,
                                                    &request_id,
                                                    &item_id,
                                                    &call_id,
                                                    output_idx,
                                                    &tool.name,
                                                    &xml_call.arguments,
                                                )
                                                .await;

                                                let args_done_event = StreamEvent {
                                                    type_: "response.function_call_arguments.done"
                                                        .to_string(),
                                                    response: None,
                                                    event_id: None,
                                                    response_id: None,
                                                    item_id: Some(item_id.clone()),
                                                    output_index: Some(output_idx),
                                                    content_index: None,
                                                    delta: None,
                                                    text: None,
                                                    item: None,
                                                    sequence_number: None,
                                                    call_id: Some(call_id.clone()),
                                                    name: Some(tool.name.clone()),
                                                    arguments: Some(xml_call.arguments.clone()),
                                                    error: None,
                                                    part: None,
                                                };

                                                dispatch_event(
                                                    &tx,
                                                    &mut sequencer,
                                                    &response_id,
                                                    &request_id,
                                                    args_done_event,
                                                )
                                                .await;

                                                let call_done_event = StreamEvent {
                                                    type_: "response.output_item.done".to_string(),
                                                    response: None,
                                                    event_id: None,
                                                    response_id: None,
                                                    item_id: Some(item_id.clone()),
                                                    output_index: Some(output_idx),
                                                    content_index: None,
                                                    delta: None,
                                                    text: None,
                                                    item: Some(OutputItem {
                                                        id: item_id.clone(),
                                                        object: REALTIME_ITEM_OBJECT.to_string(),
                                                        type_: "function_call".to_string(),
                                                        status: "completed".to_string(),
                                                        role: None,
                                                        content: None,
                                                        call_id: Some(call_id.clone()),
                                                        name: Some(tool.name.clone()),
                                                        namespace: tool.namespace.clone(),
                                                        arguments: Some(xml_call.arguments.clone()),
                                                        output: None,
                                                    }),
                                                    sequence_number: None,
                                                    call_id: Some(call_id.clone()),
                                                    name: None,
                                                    arguments: None,
                                                    error: None,
                                                    part: None,
                                                };

                                                dispatch_event(
                                                    &tx,
                                                    &mut sequencer,
                                                    &response_id,
                                                    &request_id,
                                                    call_done_event,
                                                )
                                                .await;

                                                if let Some(entry) = tool_calls.get_mut(&call_idx) {
                                                    entry.end_emitted = true;
                                                }

                                                log::info!(
                                                    "🔧 Converted XML tool: {}",
                                                    xml_call.name
                                                );
                                            }

                                            // Done buffering
                                            xml_buffering = false;

                                            // Skip emitting the XML as text since we converted it
                                            continue;
                                        } else {
                                            // Had closing tag but parser failed - fall through to emit
                                            log::warn!("Found closing tag but XML parser failed - emitting as text");
                                            xml_buffering = false;
                                        }
                                    } else {
                                        // No closing tag yet - keep buffering, don't emit anything
                                        log::debug!("🔍 Buffering XML ({} bytes) - waiting for </tool_call>", accumulated_text.len());
                                        continue;
                                    }
                                }

                                // Legacy path removed - buffering path above handles all XML conversion

                                // Only emit text delta if we have actual text content AND we're not buffering XML
                                if !content_text.is_empty() && !xml_buffering {
                                    let delta_str = content_text.clone();
                                    let delta_event = StreamEvent {
                                        type_: "response.output_text.delta".to_string(),
                                        response: None,
                                        event_id: None,
                                        response_id: None,
                                        item_id: Some(message_id.clone()),
                                        output_index: Some(0),
                                        content_index: Some(0),
                                        delta: Some(delta_str.clone()),
                                        text: None,
                                        item: None,
                                        sequence_number: None,
                                        call_id: None,
                                        name: None,
                                        arguments: None,
                                        error: None,
                                        part: None,
                                    };

                                    dispatch_event(
                                        &tx,
                                        &mut sequencer,
                                        &response_id,
                                        &request_id,
                                        delta_event,
                                    )
                                    .await;
                                }
                            }
                        } else {
                            log::debug!("⚠️ Unhandled content delta shape: {:?}", content);
                        }
                    }

                    // Handle tool_calls (function calling)
                    if let Some(tool_calls_delta) = &delta.tool_calls {
                        for tc in tool_calls_delta {
                            // Some backends repeat `"id": ""` and `"name": ""` in the
                            // argument deltas that follow the first one; those carry no value.
                            let delta_id = tc.id.as_deref().filter(|id| !id.is_empty());
                            let call_state = tool_calls.entry(tc.index).or_insert_with(|| {
                                let fallback_id = format!("call_{}_{}", request_id, tc.index);
                                let call_id = delta_id.map(str::to_owned).unwrap_or(fallback_id);
                                ToolCallState {
                                    call_id: call_id.clone(),
                                    item_id: call_id,
                                    type_: tc
                                        .type_
                                        .clone()
                                        .unwrap_or_else(|| "function".to_string()),
                                    name: None,
                                    arguments: String::new(),
                                    item_added: false,
                                    end_emitted: false,
                                    pending_args: String::new(),
                                }
                            });

                            // The id may arrive with any delta before the call is announced.
                            // After that it stays, so the call keeps the identity that its
                            // output_item.added gave it.
                            if let Some(id) = delta_id.filter(|_| !call_state.item_added) {
                                call_state.call_id = id.to_owned();
                                call_state.item_id = id.to_owned();
                            }

                            // Update type if provided
                            if let Some(ref type_) = tc.type_ {
                                call_state.type_ = type_.clone();
                            }

                            // Handle function call delta
                            if let Some(ref func) = tc.function {
                                // A backend may split the name over deltas, or repeat it whole
                                // in each one.
                                if let Some(name) = func.name.as_deref().filter(|n| !n.is_empty()) {
                                    match &mut call_state.name {
                                        None => call_state.name = Some(name.to_string()),
                                        Some(current) if current == name => {}
                                        Some(current) if !call_state.item_added => {
                                            current.push_str(name)
                                        }
                                        Some(current) => log::warn!(
                                            "⚠️ Ignoring name delta {:?} after tool call {:?} started",
                                            name,
                                            current
                                        ),
                                    }
                                }

                                // Update arguments if provided
                                if let Some(ref args) = func.arguments {
                                    if call_state.item_added {
                                        // Name already sent, emit delta immediately
                                        call_state.arguments.push_str(args);

                                        let output_idx = tc.index as u32 + 1;

                                        emit_tool_call_delta_events(
                                            &tx,
                                            &mut sequencer,
                                            &response_id,
                                            &request_id,
                                            &call_state.item_id,
                                            &call_state.call_id,
                                            output_idx,
                                            args,
                                        )
                                        .await;
                                    } else {
                                        // Not announced yet: buffer the arguments
                                        call_state.pending_args.push_str(args);
                                        log::debug!(
                                            "🔍 Buffering {} argument bytes for tool index {}",
                                            args.len(),
                                            tc.index
                                        );
                                    }
                                }

                                // Announce the call when its arguments start, by which time
                                // its name is complete.
                                if !call_state.item_added
                                    && call_state.name.is_some()
                                    && !call_state.pending_args.is_empty()
                                {
                                    announce_tool_call(
                                        &tx,
                                        &mut sequencer,
                                        &response_id,
                                        &request_id,
                                        call_state,
                                        tc.index as u32 + 1, // +1 because message is at index 0
                                        &tool_names,
                                    )
                                    .await;
                                }
                            }
                        }
                    }
                }
            }

            if done {
                break;
            }
        }

        // A stream that ended without [DONE]: the Chutes API reports a failure after the stream
        // started as a bare JSON object at its end, with no `data:` prefix; a backend may also
        // end with an event that lacks its blank line. Without an error there, a stream that
        // stopped before a finish reason was cut off.
        if !done && stream_error.is_none() {
            let remainder = sse_parser.finish();
            if remainder.event.as_deref() == Some("[DONE]") {
                done = true;
            }
            let trailing_error = [remainder.event, remainder.text]
                .into_iter()
                .flatten()
                .filter_map(|text| serde_json::from_str::<Value>(&text).ok())
                .find_map(|value| value.get("error").filter(|e| !e.is_null()).cloned());
            if let Some(error) = trailing_error {
                log::error!(
                    "❌ Backend reported an error at the end of the stream: {:?}",
                    error
                );
                final_status = "failed";
                stream_error = Some(BackendError::from_stream(&error));
            } else if !done && !finish_seen {
                log::error!("❌ Backend stream ended before a finish reason or [DONE]");
                final_status = "failed";
                stream_error = Some(BackendError::message(
                    "The backend stream ended before the response was complete.",
                ));
            }
        }

        // Items are finished as completed only when the response completed. An incomplete
        // response finishes its text as incomplete. A failed one finishes nothing: a client
        // could otherwise act on a tool call that the failure cut off.
        let failed = final_status == "failed";
        let item_status = if final_status == "completed" {
            "completed"
        } else {
            "incomplete"
        };

        // Send reasoning.done event if reasoning was emitted
        if reasoning_started && !failed {
            let reasoning_done_event = StreamEvent {
                type_: "response.reasoning_text.done".to_string(),
                response: None,
                event_id: None,
                response_id: None,
                item_id: reasoning_item_id.clone(),
                output_index: Some(0),
                content_index: Some(0),
                delta: None,
                text: Some(accumulated_reasoning.clone()),
                item: None,
                sequence_number: None,
                call_id: None,
                name: None,
                arguments: None,
                error: None,
                part: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                reasoning_done_event,
            )
            .await;

            log::info!(
                "🧠 Reasoning content complete ({} chars)",
                accumulated_reasoning.len()
            );
        }

        // Send output_text.done event only if we have text content
        if !accumulated_text.is_empty() && !failed {
            let text_done_event = StreamEvent {
                type_: "response.output_text.done".to_string(),
                response: None,
                event_id: None,
                response_id: None,
                item_id: Some(message_id.clone()),
                output_index: Some(0),
                content_index: Some(0),
                delta: None,
                text: Some(accumulated_text.clone()),
                item: None,
                sequence_number: None,
                call_id: None,
                name: None,
                arguments: None,
                error: None,
                part: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                text_done_event,
            )
            .await;

            // Send content_part.done event
            let content_done_event = StreamEvent {
                type_: "response.content_part.done".to_string(),
                part: Some(output_text_part(&accumulated_text)),
                response: None,
                event_id: None,
                response_id: None,
                item_id: Some(message_id.clone()),
                output_index: Some(0),
                content_index: Some(0),
                delta: None,
                text: None,
                item: None,
                sequence_number: None,
                call_id: None,
                name: None,
                arguments: None,
                error: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                content_done_event,
            )
            .await;
        }

        // Send output_item.done event for the message (only if we have text)
        if !accumulated_text.is_empty() && !failed {
            let item_done_event = StreamEvent {
                type_: "response.output_item.done".to_string(),
                response: None,
                event_id: None,
                response_id: None,
                item_id: Some(message_id.clone()),
                output_index: Some(0),
                content_index: None,
                delta: None,
                text: None,
                item: Some(OutputItem {
                    id: message_id.clone(),
                    object: REALTIME_ITEM_OBJECT.to_string(),
                    type_: "message".to_string(),
                    status: item_status.to_string(),
                    role: Some("assistant".to_string()),
                    content: Some(vec![OutputContent::OutputText {
                        text: accumulated_text.clone(),
                        annotations: vec![],
                    }]),
                    call_id: None,
                    name: None,
                    namespace: None,
                    arguments: None,
                    output: None,
                }),
                sequence_number: None,
                call_id: None,
                name: None,
                arguments: None,
                error: None,
                part: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                item_done_event,
            )
            .await;
        }

        // Collect and sort tool calls for processing
        let mut sorted_calls: Vec<_> = tool_calls.into_iter().collect();
        sorted_calls.sort_by_key(|(idx, _)| *idx);

        // A call of a completed response that no argument delta announced (it has none) is
        // announced now, before it is finished.
        if final_status == "completed" {
            for (idx, call_state) in sorted_calls.iter_mut() {
                if !call_state.item_added {
                    announce_tool_call(
                        &tx,
                        &mut sequencer,
                        &response_id,
                        &request_id,
                        call_state,
                        *idx as u32 + 1,
                        &tool_names,
                    )
                    .await;
                }
            }
        }

        // Clone tool calls for later use in final response
        let sorted_calls_clone = sorted_calls.clone();

        // Send function_call_arguments.done and output_item.done for each tool call, only when
        // the response completed: the arguments of a call in a failed or length-limited
        // response may be cut off. Tool calls always start at index 1 (message is at index 0)
        for (idx, call_state) in sorted_calls {
            if final_status != "completed" {
                break;
            }
            let output_idx = idx as u32 + 1;
            let tool =
                tool_names.client_name(call_state.name.as_deref().unwrap_or("function_call"));
            let function_name = tool.name.clone();

            if call_state.end_emitted {
                continue;
            }

            emit_tool_call_end_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                &call_state.item_id,
                &call_state.call_id,
                output_idx,
                &function_name,
                &call_state.arguments,
            )
            .await;

            // Send function_call_arguments.done
            let args_done_event = StreamEvent {
                type_: "response.function_call_arguments.done".to_string(),
                response: None,
                event_id: None,
                response_id: None,
                item_id: Some(call_state.item_id.clone()),
                output_index: Some(output_idx),
                content_index: None,
                delta: None,
                text: None,
                item: None,
                sequence_number: None,
                call_id: Some(call_state.call_id.clone()),
                name: Some(function_name.clone()),
                arguments: Some(call_state.arguments.clone()),
                error: None,
                part: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                args_done_event,
            )
            .await;

            log::info!(
                "🔧 Tool call complete: {} - {} bytes of args",
                function_name,
                call_state.arguments.len()
            );

            // Send output_item.done for the function call
            let call_done_event = StreamEvent {
                type_: "response.output_item.done".to_string(),
                response: None,
                event_id: None,
                response_id: None,
                item_id: Some(call_state.item_id.clone()),
                output_index: Some(output_idx),
                content_index: None,
                delta: None,
                text: None,
                item: Some(OutputItem {
                    id: call_state.item_id.clone(),
                    object: REALTIME_ITEM_OBJECT.to_string(),
                    type_: "function_call".to_string(),
                    status: "completed".to_string(),
                    role: None,
                    content: None,
                    call_id: Some(call_state.call_id.clone()),
                    name: Some(function_name.clone()),
                    namespace: tool.namespace.clone(),
                    arguments: Some(call_state.arguments.clone()),
                    output: None,
                }),
                sequence_number: None,
                call_id: Some(call_state.call_id.clone()),
                name: None,
                arguments: None,
                error: None,
                part: None,
            };

            dispatch_event(
                &tx,
                &mut sequencer,
                &response_id,
                &request_id,
                call_done_event,
            )
            .await;
        }

        // Send response.completed/done events
        let mut final_reasoning_state = req_reasoning_state.clone();
        if final_reasoning_state.is_none() && reasoning_started {
            final_reasoning_state = Some(ResponseReasoningState::default());
        }

        let mut output_items = vec![];

        // Add reasoning item if present
        if reasoning_started && !accumulated_reasoning.is_empty() {
            output_items.push(OutputItem {
                id: reasoning_item_id.unwrap_or_else(|| reasoning_id_seed.clone()),
                object: REALTIME_ITEM_OBJECT.to_string(),
                type_: "reasoning".to_string(),
                status: item_status.to_string(),
                role: Some("assistant".to_string()),
                content: Some(vec![OutputContent::Reasoning {
                    text: accumulated_reasoning.clone(),
                }]),
                call_id: None,
                name: None,
                namespace: None,
                arguments: None,
                output: None,
            });
        }

        // Add text message item (always include at index 0 for consistent indices)
        output_items.push(OutputItem {
            id: message_id.clone(),
            object: REALTIME_ITEM_OBJECT.to_string(),
            type_: "message".to_string(),
            status: item_status.to_string(),
            role: Some("assistant".to_string()),
            content: Some(vec![OutputContent::OutputText {
                text: accumulated_text.clone(),
                annotations: vec![],
            }]),
            call_id: None,
            name: None,
            namespace: None,
            arguments: None,
            output: None,
        });

        // Reconstruct the sorted tool calls for the final response
        let mut final_tool_calls: Vec<_> = sorted_calls_clone
            .iter()
            .map(|(_idx, call_state)| {
                let tool = call_state
                    .name
                    .as_deref()
                    .map(|name| tool_names.client_name(name));
                OutputItem {
                    id: call_state.item_id.clone(),
                    object: REALTIME_ITEM_OBJECT.to_string(),
                    type_: "function_call".to_string(),
                    // A call converted from XML text was finished while streaming.
                    status: if call_state.end_emitted {
                        "completed".to_string()
                    } else {
                        item_status.to_string()
                    },
                    role: None,
                    content: None,
                    call_id: Some(call_state.call_id.clone()),
                    name: tool.as_ref().map(|tool| tool.name.clone()),
                    namespace: tool.and_then(|tool| tool.namespace),
                    // A call that was never announced still holds its arguments as pending.
                    arguments: Some(call_state.arguments.clone() + &call_state.pending_args),
                    output: None,
                }
            })
            .collect();

        // Add all tool calls to output
        output_items.append(&mut final_tool_calls);

        // Determine incomplete_details if status is incomplete
        let incomplete_details = if final_status == "incomplete" {
            Some(IncompleteDetails {
                reason: incomplete_reason.unwrap_or("max_output_tokens").to_string(),
            })
        } else {
            None
        };
        // A failed response always says why.
        if failed && stream_error.is_none() {
            stream_error = Some(BackendError::message(
                "The backend failed while generating the response.",
            ));
        }

        let final_response = Response {
            id: response_id.clone(),
            object: "response".to_string(),
            created_at,
            status: final_status.to_string(),
            error: stream_error.map(|error| crate::models::ResponseError {
                code: error.code.unwrap_or_else(|| "server_error".to_string()),
                message: error.message,
            }),
            incomplete_details,
            model: Some(model_for_response.to_string()),
            output: output_items,
            usage: Some(Usage {
                input_tokens: total_input_tokens,
                output_tokens: total_output_tokens,
                total_tokens: total_input_tokens + total_output_tokens,
                input_tokens_details: Some(TokenDetails {
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                }),
                output_tokens_details: Some(TokenDetails {
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                }),
            }),
            metadata: req_metadata.clone(),
            // Echo back request parameters
            instructions: req_instructions.clone(),
            tools: req_tools.clone(),
            tool_choice: req_tool_choice.clone(),
            parallel_tool_calls: req_parallel_tool_calls,
            temperature: req_temperature,
            top_p: req_top_p,
            max_output_tokens: req_max_output_tokens,
            store: req_store,
            previous_response_id: req_previous_response_id.clone(),
            reasoning: final_reasoning_state.clone(),
            background: req_background,
            max_tool_calls: req_max_tool_calls,
            text: req_text.clone(),
            prompt: req_prompt.clone(),
            truncation: req_truncation.clone(),
            conversation: req_conversation.clone(),
            top_logprobs: req_top_logprobs,
            user: req_user.clone(),
            safety_identifier: req_safety_identifier.clone(),
            prompt_cache_key: req_prompt_cache_key.clone(),
            service_tier: req_service_tier.clone(),
        };

        let final_event_type = match final_status {
            "failed" => "response.failed",
            "incomplete" => "response.incomplete",
            _ => "response.completed",
        };
        let completed_event = StreamEvent {
            type_: final_event_type.to_string(),
            event_id: None,
            response_id: None,
            response: Some(final_response.clone()),
            item_id: None,
            output_index: None,
            content_index: None,
            delta: None,
            text: None,
            item: None,
            sequence_number: None,
            call_id: None,
            name: None,
            arguments: None,
            error: None,
            part: None,
        };

        dispatch_event(
            &tx,
            &mut sequencer,
            &response_id,
            &request_id,
            completed_event,
        )
        .await;

        let done_event = StreamEvent {
            type_: "response.done".to_string(),
            event_id: None,
            response_id: None,
            response: Some(final_response),
            item_id: None,
            output_index: None,
            content_index: None,
            delta: None,
            text: None,
            item: None,
            sequence_number: None,
            call_id: None,
            name: None,
            arguments: None,
            error: None,
            part: None,
        };

        // response.failed and response.incomplete are the last event of their streams.
        if final_event_type == "response.completed" {
            dispatch_event(&tx, &mut sequencer, &response_id, &request_id, done_event).await;
        }

        log::debug!("🏁 Streaming task completed");

        // A stream that failed leaves the circuit breaker as it is: it is not a success, and it
        // does not count as a failure either. The breaker covers the whole proxy, while the
        // backend routes requests across many instances, so a few failed streams from one bad
        // instance must not block every request.
        if !failed {
            let cb_clone = app.circuit_breaker.clone();
            tokio::spawn(async move {
                cb_clone.write().await.record_success();
            });
        }

        // Log metrics
        if let Ok(elapsed) = request_start.elapsed() {
            log::info!(target: "metrics",
                "request_completed: model={}, duration_ms={}, status={}",
                backend_model_for_metrics, elapsed.as_millis(), final_status
            );
        }
    });

    let mut out_headers = HeaderMap::new();
    out_headers.insert("cache-control", "no-cache".parse().unwrap());
    out_headers.insert("connection", "keep-alive".parse().unwrap());
    out_headers.insert("x-accel-buffering", "no".parse().unwrap());
    out_headers.insert("content-type", "text/event-stream".parse().unwrap());

    if !client_wants_stream {
        return Ok(collect_final_response(rx).await);
    }
    Ok(sse_response(out_headers, rx))
}

fn sse_response(
    headers: HeaderMap,
    rx: tokio::sync::mpsc::Receiver<String>,
) -> axum::response::Response {
    let stream =
        ReceiverStream::new(rx).map(|json| Ok::<Event, Infallible>(Event::default().data(json)));
    (headers, Sse::new(stream)).into_response()
}

/// An error, in the fields of an OpenAI error object. Clients tell errors apart by `code`
/// (`context_length_exceeded`, `rate_limit_exceeded`, `invalid_prompt`, ...), so a backend's
/// code is passed on.
#[derive(Debug, Default)]
struct BackendError {
    message: String,
    type_: Option<String>,
    code: Option<String>,
    param: Option<Value>,
}

impl BackendError {
    fn message(message: &str) -> Self {
        Self {
            message: message.to_string(),
            ..Self::default()
        }
    }

    /// One of the proxy's own errors, whose code is also its message.
    fn named(code: &str) -> Self {
        Self {
            code: Some(code.to_string()),
            ..Self::message(code)
        }
    }

    /// An error string, or an error object: its `message` (else its `type`), `type`, `code` and
    /// `param`. A `code` that is not a string, such as an inference engine's HTTP status, is
    /// left out.
    fn from_value(value: &Value) -> Option<Self> {
        if let Some(message) = value.as_str().map(str::trim).filter(|m| !m.is_empty()) {
            return Some(Self::message(message));
        }
        let object = value.as_object()?;
        let text = |key: &str| {
            object
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
        };
        Some(Self {
            message: text("message").or_else(|| text("type"))?,
            type_: text("type"),
            code: text("code"),
            param: object
                .get("param")
                .filter(|param| !param.is_null())
                .cloned(),
        })
    }

    /// An error the backend sent after the stream started.
    fn from_stream(error: &Value) -> Self {
        Self::from_value(error).unwrap_or_else(|| Self::message(&error.to_string()))
    }

    /// The error in a backend's error body: OpenAI-style `{"error": {...}}`, the Chutes API's
    /// `{"detail": ...}` (a message, or the inference engine's error object), `{"error": "..."}`
    /// or `{"message": "..."}`; else the body's text.
    fn from_body(raw: &str) -> Self {
        let parsed: Option<Value> = serde_json::from_str(raw).ok();
        parsed
            .as_ref()
            .and_then(|body| {
                [
                    body.get("error").filter(|error| error.is_object()),
                    body.get("detail"),
                    body.get("error"),
                    body.get("message").map(|_| body),
                ]
                .into_iter()
                .flatten()
                .find_map(Self::from_value)
            })
            .unwrap_or_else(|| match raw.trim() {
                "" => Self::message("Unknown backend error"),
                text => Self::message(text),
            })
    }
}

/// OpenAI-style error body, `{"error": {"message", "type", "param", "code"}}`. Without a type,
/// the type follows the status.
fn openai_error_response(status: StatusCode, error: &BackendError) -> axum::response::Response {
    let default_type = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let body = serde_json::json!({
        "error": {
            "message": error.message,
            "type": error.type_.as_deref().unwrap_or(default_type),
            "param": error.param,
            "code": error.code,
        }
    });
    (status, Json(body)).into_response()
}

/// For a request without `stream: true`: wait for the stream to finish and return its final
/// Response object as JSON. A response that failed mid-stream is an error.
async fn collect_final_response(
    mut rx: tokio::sync::mpsc::Receiver<String>,
) -> axum::response::Response {
    let mut final_response: Option<Value> = None;
    while let Some(json) = rx.recv().await {
        if !json.contains("\"response.") {
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(&json) else {
            continue;
        };
        if matches!(
            event.get("type").and_then(Value::as_str),
            Some("response.completed" | "response.failed" | "response.incomplete")
        ) {
            final_response = event.get("response").cloned();
        }
    }

    match final_response {
        Some(response) if response.get("status").and_then(Value::as_str) != Some("failed") => {
            (StatusCode::OK, Json(response)).into_response()
        }
        Some(response) => {
            let text = |pointer: &str| {
                response
                    .pointer(pointer)
                    .and_then(Value::as_str)
                    .map(str::to_string)
            };
            let error = BackendError {
                code: text("/error/code"),
                ..BackendError::message(
                    &text("/error/message")
                        .unwrap_or("The backend failed while generating the response".into()),
                )
            };
            openai_error_response(StatusCode::BAD_GATEWAY, &error)
        }
        None => openai_error_response(
            StatusCode::BAD_GATEWAY,
            &BackendError::message("The backend stream ended without a response"),
        ),
    }
}

/// Estimate size of input content to prevent memory exhaustion
fn estimate_input_size(input: &crate::models::ResponseInput) -> usize {
    use crate::models::{ContentPart, ResponseContent, ResponseInput, ResponseInputItem};

    match input {
        ResponseInput::String(s) => s.len(),
        ResponseInput::Array(items) => items
            .iter()
            .map(|item| match item {
                ResponseInputItem::Message {
                    content,
                    role,
                    attachments,
                    ..
                } => {
                    let content_size = match content {
                        ResponseContent::String(s) => s.len(),
                        ResponseContent::Array(parts) => parts
                            .iter()
                            .map(|p| match p {
                                ContentPart::InputText { text }
                                | ContentPart::OutputText { text } => text.len(),
                                ContentPart::ToolOutput { body, .. } => body.len(),
                                ContentPart::InputImage { image_url } => image_url.url.len(),
                                ContentPart::InputFile {
                                    file_id,
                                    filename,
                                    file_url,
                                    file_data,
                                } => {
                                    file_id.as_ref().map(|s| s.len()).unwrap_or(0)
                                        + filename.as_ref().map(|s| s.len()).unwrap_or(0)
                                        + file_url.as_ref().map(|s| s.len()).unwrap_or(0)
                                        + file_data.as_ref().map(|s| s.len()).unwrap_or(0)
                                }
                                ContentPart::Reasoning {
                                    text,
                                    encrypted_content,
                                } => {
                                    text.len()
                                        + encrypted_content.as_ref().map(|e| e.len()).unwrap_or(0)
                                }
                                ContentPart::EncryptedContent { encrypted_content } => {
                                    encrypted_content.len()
                                }
                            })
                            .sum(),
                    };

                    let attachments_size = attachments
                        .as_ref()
                        .map(|list| {
                            list.iter()
                                .map(|att| {
                                    let tools_len: usize =
                                        att.tools.iter().map(|tool| tool.to_string().len()).sum();
                                    att.file_id.len() + tools_len
                                })
                                .sum()
                        })
                        .unwrap_or(0);

                    role.len() + content_size + attachments_size
                }
                ResponseInputItem::Reasoning {
                    text,
                    encrypted_content,
                } => {
                    text.as_ref().map(|t| t.len()).unwrap_or(0)
                        + encrypted_content.as_ref().map(|e| e.len()).unwrap_or(0)
                }
                ResponseInputItem::ItemReference { id } => id.len(),
                ResponseInputItem::AgentMessage {
                    author,
                    recipient,
                    content,
                } => {
                    let content_size = match content {
                        ResponseContent::String(s) => s.len(),
                        ResponseContent::Array(parts) => parts
                            .iter()
                            .map(|p| match p {
                                ContentPart::InputText { text }
                                | ContentPart::OutputText { text } => text.len(),
                                ContentPart::EncryptedContent { encrypted_content } => {
                                    encrypted_content.len()
                                }
                                _ => 0,
                            })
                            .sum(),
                    };
                    author.as_ref().map(|a| a.len()).unwrap_or(0)
                        + recipient.as_ref().map(|r| r.len()).unwrap_or(0)
                        + content_size
                }
                ResponseInputItem::FunctionCall {
                    call_id,
                    id,
                    name,
                    namespace,
                    arguments,
                } => {
                    call_id.as_ref().map(|c| c.len()).unwrap_or(0)
                        + id.as_ref().map(|i| i.len()).unwrap_or(0)
                        + name.len()
                        + namespace.as_ref().map(|n| n.len()).unwrap_or(0)
                        + arguments.as_ref().map(|a| a.len()).unwrap_or(0)
                }
                ResponseInputItem::FunctionCallOutput {
                    call_id,
                    id,
                    output,
                    name,
                    namespace,
                } => {
                    call_id.as_ref().map(|c| c.len()).unwrap_or(0)
                        + id.as_ref().map(|i| i.len()).unwrap_or(0)
                        + name.as_ref().map(|n| n.len()).unwrap_or(0)
                        + namespace.as_ref().map(|n| n.len()).unwrap_or(0)
                        + match output {
                            Value::String(s) => s.len(),
                            Value::Null => 0,
                            other => other.to_string().len(),
                        }
                }
            })
            .sum(),
    }
}

fn extract_text_delta(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Object(map) => {
            let type_field = map.get("type").and_then(Value::as_str).unwrap_or("");
            if type_field == "text" || type_field == "output_text" {
                map.get("text")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            } else {
                None
            }
        }
        Value::Array(items) => {
            let mut combined = String::new();
            for item in items {
                if let Some(segment) = extract_text_delta(item) {
                    if !combined.is_empty() {
                        combined.push('\n');
                    }
                    combined.push_str(&segment);
                }
            }
            if combined.is_empty() {
                None
            } else {
                Some(combined)
            }
        }
        _ => None,
    }
}

/// Read error response body with size limit to prevent DoS
async fn read_bounded_error(res: reqwest::Response) -> String {
    let mut body = res.bytes_stream();
    let mut bytes = Vec::with_capacity(4096);
    let mut total = 0;

    while let Some(chunk_result) = body.next().await {
        if let Ok(chunk) = chunk_result {
            let remaining = MAX_ERROR_BODY_SIZE.saturating_sub(total);
            if remaining == 0 {
                log::warn!(
                    "⚠️  Error body exceeded {} bytes, truncating",
                    MAX_ERROR_BODY_SIZE
                );
                bytes.extend_from_slice(b"... (truncated)");
                break;
            }
            let to_take = chunk.len().min(remaining);
            bytes.extend_from_slice(&chunk[..to_take]);
            total += to_take;
        }
    }

    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::CircuitBreakerState;
    use axum::{
        body::to_bytes,
        routing::{get, post},
        Router,
    };
    use serde_json::json;
    use std::sync::Arc;
    use tokio::sync::RwLock;

    type Captured = Arc<RwLock<Vec<Value>>>;

    fn sse_body(chunks: &[Value]) -> String {
        chunks
            .iter()
            .map(|chunk| format!("data: {chunk}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n"
    }

    fn chunk(choices: Value, usage: Option<Value>) -> Value {
        let mut c =
            json!({"id": "c", "object": "chat.completion.chunk", "model": "m", "choices": choices});
        if let Some(usage) = usage {
            c["usage"] = usage;
        }
        c
    }

    /// A chunk with one tool-call delta.
    fn tool_call_chunk(id: &str, name: &str, args: &str) -> Value {
        chunk(
            json!([{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": id, "type": "function",
                "function": {"name": name, "arguments": args}}]}}]),
            None,
        )
    }

    fn finish_chunk(reason: &str) -> Value {
        chunk(
            json!([{"index": 0, "delta": {}, "finish_reason": reason}]),
            None,
        )
    }

    /// The backend's answer by model: "ok-model" streams "hello" with usage only in a final
    /// chunk with empty choices (OpenAI semantics); the others fail as named.
    async fn backend(Json(payload): Json<Value>, captured: Captured) -> axum::response::Response {
        captured.write().await.push(payload.clone());
        let error = |status: StatusCode, body: Value| (status, Json(body)).into_response();
        match payload["model"].as_str().unwrap_or_default() {
            "auth-fail" => error(
                StatusCode::UNAUTHORIZED,
                json!({"detail": "Authentication required."}),
            ),
            "bad-request" => error(
                StatusCode::BAD_REQUEST,
                json!({"error": {"message": "rejected parameter", "type": "invalid_request_error"}}),
            ),
            "server-fail" => error(
                StatusCode::BAD_GATEWAY,
                json!({"detail": "upstream failed"}),
            ),
            "missing-model" => error(
                StatusCode::NOT_FOUND,
                json!({"detail": "model not found: missing-model"}),
            ),
            "context-too-long" => error(
                StatusCode::BAD_REQUEST,
                json!({"error": {"message": "Input is too long.", "type": "invalid_request_error",
                                 "param": "input", "code": "context_length_exceeded"}}),
            ),
            "rate-limited" => (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "7")],
                Json(
                    json!({"error": {"message": "Slow down.", "type": "rate_limit_error",
                                      "code": "rate_limit_exceeded"}}),
                ),
            )
                .into_response(),
            // The Chutes API passes an inference engine's error object on as `detail`.
            "detail-object" => error(
                StatusCode::BAD_REQUEST,
                json!({"detail": {"object": "error", "type": "BadRequestError", "param": null,
                                  "message": "This model's maximum context length is 8192 tokens.",
                                  "code": 400}}),
            ),
            "error-without-message" => error(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {"message": null, "type": "overloaded"}}),
            ),
            "slow" => {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                error(StatusCode::OK, json!({}))
            }
            model => {
                let body = if model == "midstream-error" {
                    sse_body(&[json!({"error": {"message": "engine crashed"}})])
                } else if model == "midstream-bare" {
                    // The Chutes API reports a failure after the stream started as a bare
                    // JSON object at the end of the stream, with no `data:` prefix.
                    format!(
                        "data: {}\n\n{}",
                        chunk(
                            json!([{"index": 0, "delta": {"role": "assistant", "content": "par"}}]),
                            None,
                        ),
                        json!({"error": "Unhandled exception during response stream: failed"}),
                    )
                } else if model == "split-tool-call" {
                    // As Kimi-K2.7-Code streams a call: the argument delta repeats
                    // "id": "" and "name": "".
                    sse_body(&[
                        tool_call_chunk("call_abc", "exec_command", ""),
                        tool_call_chunk("", "", "{\"cmd\": \"ls\"}"),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "namespace-call" {
                    // A call to the calc MCP server's `add`, by the name the proxy gave it.
                    sse_body(&[
                        tool_call_chunk("call_ns", "mcp__calc__add", ""),
                        tool_call_chunk("", "", "{\"a\": 2, "),
                        tool_call_chunk("", "", "\"b\": 3}"),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "split-name" {
                    // The name of the call split over two deltas.
                    sse_body(&[
                        tool_call_chunk("call_ns", "mcp__calc__", ""),
                        tool_call_chunk("", "add", "{\"a\": 2, \"b\": 3}"),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "late-id" {
                    // The id arrives after the name.
                    sse_body(&[
                        tool_call_chunk("", "mcp__calc__add", ""),
                        tool_call_chunk("call_real", "", "{\"a\": 2, \"b\": 3}"),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "repeated-name" {
                    // A backend that repeats the whole name in every delta.
                    sse_body(&[
                        tool_call_chunk("call_rep", "mcp__calc__add", "{\"a\": 2, "),
                        tool_call_chunk("", "mcp__calc__add", "\"b\": 3}"),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "name-only-call" {
                    // A call with no argument deltas.
                    sse_body(&[
                        tool_call_chunk("call_list", "mcp__calc__add", ""),
                        finish_chunk("tool_calls"),
                    ])
                } else if model == "namespace-xml-call" {
                    // The same, by a model that writes its calls as XML text.
                    sse_body(&[
                        chunk(
                            json!([{"index": 0, "delta": {"role": "assistant", "content":
                                "<function=mcp__calc__echo>\n<parameter=text>hi</parameter>\n</function>"}}]),
                            None,
                        ),
                        finish_chunk("stop"),
                    ])
                } else if let Some(body) = failing_stream(model) {
                    body
                } else {
                    sse_body(&[
                        chunk(
                            json!([{"index": 0, "delta": {"role": "assistant", "content": "hel"}}]),
                            None,
                        ),
                        chunk(json!([{"index": 0, "delta": {"content": "lo"}}]), None),
                        chunk(
                            json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                            None,
                        ),
                        chunk(
                            json!([]),
                            Some(
                                json!({"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
                            ),
                        ),
                    ])
                };
                ([("content-type", "text/event-stream")], body).into_response()
            }
        }
    }

    async fn test_app(breaker_enabled: bool) -> (App, Captured) {
        let captured: Captured = Arc::new(RwLock::new(Vec::new()));
        let for_route = captured.clone();
        let router = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"data": [{"id": "ok-model", "supported_features": ["tools"]}]}))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |payload: Json<Value>| backend(payload, for_route.clone())),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let app = App {
            client: reqwest::Client::new(),
            backend_url: format!("http://{addr}/v1/chat/completions"),
            backend_host_header: None,
            models_cache: Arc::new(RwLock::new(Some(vec![]))),
            circuit_breaker: Arc::new(RwLock::new(CircuitBreakerState::new(breaker_enabled))),
        };
        (app, captured)
    }

    fn auth() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test".parse().unwrap());
        headers
    }

    /// Streams that fail, or stop short, after the backend answered 200.
    fn failing_stream(model: &str) -> Option<String> {
        let text = |content: &str| {
            chunk(
                json!([{"index": 0, "delta": {"role": "assistant", "content": content}}]),
                None,
            )
        };
        let engine_crashed = json!({"error": {"message": "engine crashed"}});
        Some(match model {
            // A tool call whose arguments are cut off by a backend error.
            "midstream-tool-error" => sse_body(&[
                tool_call_chunk("call_abc", "exec_command", "{\"cmd\": \"rm -rf"),
                engine_crashed,
            ]),
            "length-limited" => sse_body(&[text("hel"), finish_chunk("length")]),
            "content-filtered" => sse_body(&[text("no"), finish_chunk("content_filter")]),
            "length-tool-call" => sse_body(&[
                tool_call_chunk("call_abc", "exec_command", "{\"cmd\": \"l"),
                finish_chunk("length"),
            ]),
            // The connection closes cleanly with no finish reason and no [DONE].
            "eof-no-finish" => format!("data: {}\n\n", text("par")),
            // The Chutes API's trailing bare JSON error, ended by a line break.
            "midstream-bare-newline" => format!(
                "data: {}\n\n{}\n",
                text("par"),
                json!({"error": "Unhandled exception during response stream: failed"})
            ),
            // An error event that the stream ends before its blank line, or its line break.
            "midstream-data-unterminated" => {
                format!("data: {}\n\ndata: {engine_crashed}\n", text("par"))
            }
            "midstream-data-no-newline" => {
                format!("data: {}\n\ndata: {engine_crashed}", text("par"))
            }
            "midstream-coded" => sse_body(&[
                text("par"),
                json!({"error": {"message": "The prompt was rejected.",
                                 "type": "invalid_request_error", "code": "invalid_prompt"}}),
            ]),
            "midstream-null-message" => sse_body(&[
                text("par"),
                json!({"error": {"message": null, "type": "overloaded"}}),
            ]),
            // Streams that did finish.
            "trailing-error-null" => format!(
                "data: {}\n\ndata: {}\n\n{}",
                text("hello"),
                finish_chunk("stop"),
                json!({"error": null})
            ),
            "done-without-blank-line" => format!("data: {}\n\ndata: [DONE]\n", text("hello")),
            _ => return None,
        })
    }

    fn events(body: &str) -> Vec<Value> {
        body.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|data| serde_json::from_str(data).ok())
            .collect()
    }

    fn event_types(body: &str) -> Vec<String> {
        events(body)
            .iter()
            .map(|e| e["type"].as_str().unwrap_or_default().to_string())
            .collect()
    }

    async fn call_response(app: &App, body: Value) -> axum::response::Response {
        create_response(State(app.clone()), auth(), body.to_string())
            .await
            .into_response()
    }

    async fn call(app: &App, body: Value) -> (StatusCode, String, String) {
        let response = call_response(app, body).await;
        let status = response.status();
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (
            status,
            content_type,
            String::from_utf8(bytes.to_vec()).unwrap(),
        )
    }

    #[tokio::test]
    async fn non_streaming_request_gets_one_json_response() {
        let (app, captured) = test_app(false).await;
        for body in [
            json!({"model": "ok-model", "input": "hi", "stream": false}),
            json!({"model": "ok-model", "input": "hi"}),
        ] {
            let (status, content_type, body) = call(&app, body).await;
            assert_eq!(status, StatusCode::OK);
            assert!(
                content_type.starts_with("application/json"),
                "{content_type}"
            );
            let response: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(response["object"], "response");
            assert_eq!(response["status"], "completed");
            assert_eq!(response["output"][0]["content"][0]["text"], "hello");
            assert_eq!(response["usage"]["input_tokens"], 11);
            assert_eq!(response["usage"]["output_tokens"], 7);
        }
        // The backend is always asked to stream, with usage in the final chunk.
        for sent in captured.read().await.iter() {
            assert_eq!(sent["stream"], true);
            assert_eq!(sent["stream_options"], json!({"include_usage": true}));
        }
    }

    #[tokio::test]
    async fn streaming_request_still_gets_server_sent_events() {
        let (app, _) = test_app(false).await;
        let (status, content_type, body) = call(
            &app,
            json!({"model": "ok-model", "input": "hi", "stream": true}),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert!(
            content_type.starts_with("text/event-stream"),
            "{content_type}"
        );
        let completed = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|data| serde_json::from_str::<Value>(data).ok())
            .find(|event| event["type"] == "response.completed")
            .expect("response.completed event");
        assert_eq!(completed["response"]["usage"]["output_tokens"], 7);
    }

    #[tokio::test]
    async fn non_streaming_backend_errors_keep_their_status() {
        let (app, _) = test_app(false).await;
        for (model, status, message) in [
            (
                "auth-fail",
                StatusCode::UNAUTHORIZED,
                "Authentication required.",
            ),
            ("bad-request", StatusCode::BAD_REQUEST, "rejected parameter"),
            ("server-fail", StatusCode::BAD_GATEWAY, "upstream failed"),
        ] {
            let (got, content_type, body) = call(
                &app,
                json!({"model": model, "input": "hi", "stream": false}),
            )
            .await;
            assert_eq!(got, status, "{model}");
            assert!(content_type.starts_with("application/json"));
            let error: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(error["error"]["message"], message);
        }
    }

    #[tokio::test]
    async fn streaming_backend_errors_keep_their_status() {
        let (app, _) = test_app(false).await;
        for (model, status, message) in [
            (
                "auth-fail",
                StatusCode::UNAUTHORIZED,
                "Authentication required.",
            ),
            ("bad-request", StatusCode::BAD_REQUEST, "rejected parameter"),
            (
                "missing-model",
                StatusCode::NOT_FOUND,
                "model not found: missing-model",
            ),
            ("server-fail", StatusCode::BAD_GATEWAY, "upstream failed"),
        ] {
            let (got, content_type, body) =
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;
            assert_eq!(got, status, "{model}");
            assert!(content_type.starts_with("application/json"), "{model}");
            let error: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(error["error"]["message"], message, "{model}");
        }
    }

    fn final_event(body: &str) -> Value {
        let events: Vec<Value> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|data| serde_json::from_str(data).ok())
            .collect();
        events
            .into_iter()
            .rfind(|event| {
                matches!(
                    event["type"].as_str(),
                    Some("response.completed" | "response.failed" | "response.incomplete")
                )
            })
            .expect("a final response event")
    }

    #[tokio::test]
    async fn streaming_midstream_failure_is_a_response_failed_event() {
        let (app, _) = test_app(false).await;
        for (model, message) in [
            ("midstream-error", "engine crashed"),
            (
                "midstream-bare",
                "Unhandled exception during response stream: failed",
            ),
            (
                "eof-no-finish",
                "The backend stream ended before the response was complete.",
            ),
            (
                "midstream-bare-newline",
                "Unhandled exception during response stream: failed",
            ),
            ("midstream-data-unterminated", "engine crashed"),
            ("midstream-data-no-newline", "engine crashed"),
        ] {
            let (status, content_type, body) =
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;

            assert_eq!(status, StatusCode::OK, "{model}");
            assert!(content_type.starts_with("text/event-stream"), "{model}");
            assert!(!body.contains("\"type\":\"response.completed\""), "{model}");
            // response.failed is the last event, and nothing was finished before it.
            let types = event_types(&body);
            assert_eq!(
                types.last().map(String::as_str),
                Some("response.failed"),
                "{model}: {types:?}"
            );
            for done in [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ] {
                assert!(!types.iter().any(|t| t == done), "{model}: {types:?}");
            }
            let failed = final_event(&body);
            assert_eq!(failed["type"], "response.failed", "{model}");
            for item in failed["response"]["output"].as_array().unwrap() {
                assert_eq!(item["status"], "incomplete", "{model}: {item}");
            }
            assert_eq!(failed["response"]["status"], "failed", "{model}");
            assert_eq!(
                failed["response"]["error"]["code"], "server_error",
                "{model}"
            );
            assert_eq!(failed["response"]["error"]["message"], message, "{model}");
        }
    }

    #[tokio::test]
    async fn non_streaming_midstream_failure_is_an_error() {
        let (app, _) = test_app(false).await;
        for (model, message) in [
            ("midstream-error", "engine crashed"),
            (
                "midstream-bare",
                "Unhandled exception during response stream: failed",
            ),
            (
                "eof-no-finish",
                "The backend stream ended before the response was complete.",
            ),
            (
                "midstream-bare-newline",
                "Unhandled exception during response stream: failed",
            ),
            ("midstream-data-unterminated", "engine crashed"),
            ("midstream-data-no-newline", "engine crashed"),
        ] {
            let (status, _, body) = call(
                &app,
                json!({"model": model, "input": "hi", "stream": false}),
            )
            .await;

            assert_eq!(status, StatusCode::BAD_GATEWAY, "{model}");
            let error: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(error["error"]["type"], "server_error", "{model}");
            assert_eq!(error["error"]["message"], message, "{model}");
        }
    }

    #[tokio::test]
    async fn client_errors_do_not_open_the_circuit_breaker() {
        let (app, _) = test_app(true).await;
        for _ in 0..7 {
            let (status, _, _) = call(
                &app,
                json!({"model": "bad-request", "input": "hi", "stream": true}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!app.circuit_breaker.read().await.is_open);

        for _ in 0..5 {
            call(
                &app,
                json!({"model": "server-fail", "input": "hi", "stream": true}),
            )
            .await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(app.circuit_breaker.read().await.is_open);
    }

    #[tokio::test]
    async fn empty_id_and_name_in_later_tool_call_deltas_are_ignored() {
        let (app, _) = test_app(false).await;
        let (status, _, body) = call(
            &app,
            json!({"model": "split-tool-call", "input": "list files", "stream": false}),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        let response: Value = serde_json::from_str(&body).unwrap();
        let call = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("function_call output item");
        assert_eq!(call["name"], "exec_command");
        assert_eq!(call["call_id"], "call_abc");
        assert_eq!(call["arguments"], "{\"cmd\": \"ls\"}");
    }

    #[tokio::test]
    async fn codex_developer_message_reaches_the_backend_as_system() {
        let (app, captured) = test_app(false).await;
        call(
            &app,
            json!({
                "model": "ok-model",
                "instructions": "You are a coding agent.",
                "input": [
                    {"type": "message", "role": "developer",
                     "content": [{"type": "input_text", "text": "Sandbox: workspace-write."}]},
                    {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "Fix the bug."}]}
                ],
                "stream": true
            }),
        )
        .await;

        let sent = captured.read().await;
        let messages = sent[0]["messages"].as_array().unwrap();
        let roles: Vec<_> = messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["system", "user"]);
        let system = messages[0]["content"].as_str().unwrap();
        assert!(system.starts_with("You are a coding agent."));
        assert!(system.ends_with("Sandbox: workspace-write."));
    }

    /// Codex CLI 0.177.0's first request in a session with the stdio MCP server `calc`, whose
    /// tools arrive as namespace `mcp__calc` (the recording holds the second request; the first
    /// is the same without its last two input items).
    fn codex_mcp_request(model: &str, stream: bool) -> Value {
        let mut body: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/codex-0.177.0-mcp-request.json"
        ))
        .unwrap();
        let input = body["input"].as_array_mut().unwrap();
        input.truncate(input.len() - 2);
        body["model"] = json!(model);
        body["stream"] = json!(stream);
        body
    }

    fn function_calls(response: &Value) -> Vec<Value> {
        response["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .cloned()
            .collect()
    }

    #[tokio::test]
    async fn a_namespaced_call_reaches_the_client_with_its_namespace() {
        let (app, captured) = test_app(false).await;
        let (status, _, body) = call(&app, codex_mcp_request("namespace-call", false)).await;

        assert_eq!(status, StatusCode::OK);
        let calls = function_calls(&serde_json::from_str(&body).unwrap());
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["namespace"], "mcp__calc");
        assert_eq!(calls[0]["name"], "add");
        assert_eq!(calls[0]["call_id"], "call_ns");
        assert_eq!(calls[0]["arguments"], "{\"a\": 2, \"b\": 3}");

        let sent = captured.read().await;
        let offered: Vec<_> = sent[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert!(offered.contains(&"mcp__calc__add"), "{offered:?}");
    }

    #[tokio::test]
    async fn a_streamed_namespaced_call_carries_its_namespace_in_every_item() {
        let (app, _) = test_app(false).await;
        let (status, _, body) = call(&app, codex_mcp_request("namespace-call", true)).await;

        assert_eq!(status, StatusCode::OK);
        let events = events(&body);
        let call_items: Vec<&Value> = events
            .iter()
            .filter(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("response.output_item.added" | "response.output_item.done")
                ) && e["item"]["type"] == "function_call"
            })
            .collect();
        assert_eq!(call_items.len(), 2, "{body}");
        for event in &call_items {
            assert_eq!(event["item"]["namespace"], "mcp__calc", "{event}");
            assert_eq!(event["item"]["name"], "add", "{event}");
            assert_eq!(event["item"]["call_id"], "call_ns", "{event}");
        }
        assert_eq!(call_items[1]["item"]["arguments"], "{\"a\": 2, \"b\": 3}");

        let args_done = events
            .iter()
            .find(|e| e["type"] == "response.function_call_arguments.done")
            .unwrap();
        assert_eq!(args_done["name"], "add");

        let completed = final_event(&body);
        assert_eq!(completed["type"], "response.completed");
        let calls = function_calls(&completed["response"]);
        assert_eq!(calls[0]["namespace"], "mcp__calc");
        assert_eq!(calls[0]["name"], "add");
    }

    #[tokio::test]
    async fn a_call_to_a_plain_function_has_no_namespace() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(&app, codex_mcp_request("split-tool-call", true)).await;

        let done = events(&body)
            .into_iter()
            .find(|e| {
                e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call"
            })
            .unwrap();
        assert_eq!(done["item"]["name"], "exec_command");
        assert!(done["item"].get("namespace").is_none(), "{done}");
        let calls = function_calls(&final_event(&body)["response"]);
        assert!(calls[0].get("namespace").is_none());
    }

    #[tokio::test]
    async fn a_namespaced_call_written_as_xml_gets_its_namespace() {
        let (app, _) = test_app(false).await;
        let (status, _, body) = call(&app, codex_mcp_request("namespace-xml-call", false)).await;

        assert_eq!(status, StatusCode::OK);
        let calls = function_calls(&serde_json::from_str(&body).unwrap());
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["namespace"], "mcp__calc");
        assert_eq!(calls[0]["name"], "echo");
        assert_eq!(calls[0]["arguments"], "{\"text\":\"hi\"}");
    }

    #[tokio::test]
    async fn a_tool_call_cut_off_by_a_failure_is_not_finished() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(
            &app,
            json!({"model": "midstream-tool-error", "input": "hi", "stream": true}),
        )
        .await;

        let types = event_types(&body);
        assert!(
            types.contains(&"response.output_item.added".to_string()),
            "{types:?}"
        );
        for finished in [
            "response.output_tool_call.end",
            "response.function_call_arguments.done",
            "response.output_item.done",
        ] {
            assert!(!types.iter().any(|t| t == finished), "{types:?}");
        }
        assert_eq!(types.last().unwrap(), "response.failed");
        let failed = final_event(&body);
        let call = failed["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("the cut-off call");
        assert_eq!(call["status"], "incomplete");
    }

    #[tokio::test]
    async fn a_length_limited_response_is_a_response_incomplete_event() {
        let (app, _) = test_app(false).await;
        for (model, reason) in [
            ("length-limited", "max_output_tokens"),
            ("content-filtered", "content_filter"),
        ] {
            let (_, _, body) =
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;

            let types = event_types(&body);
            assert_eq!(
                types.last().map(String::as_str),
                Some("response.incomplete"),
                "{model}: {types:?}"
            );
            assert!(
                !types
                    .iter()
                    .any(|t| t == "response.completed" || t == "response.failed"),
                "{model}: {types:?}"
            );
            let incomplete = final_event(&body);
            assert_eq!(incomplete["response"]["status"], "incomplete", "{model}");
            assert_eq!(
                incomplete["response"]["incomplete_details"]["reason"], reason,
                "{model}"
            );
            assert!(incomplete["response"].get("error").is_none(), "{model}");
            // The partial message is finished, as incomplete.
            let message_done = events(&body)
                .into_iter()
                .find(|e| e["type"] == "response.output_item.done")
                .expect("output_item.done for the message");
            assert_eq!(message_done["item"]["status"], "incomplete", "{model}");

            let (status, _, body) = call(
                &app,
                json!({"model": model, "input": "hi", "stream": false}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{model}");
            let response: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(response["status"], "incomplete", "{model}");
        }
    }

    #[tokio::test]
    async fn a_tool_call_cut_off_by_the_length_limit_is_not_finished() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(
            &app,
            json!({"model": "length-tool-call", "input": "hi", "stream": true}),
        )
        .await;

        let types = event_types(&body);
        assert!(
            !types
                .iter()
                .any(|t| t == "response.function_call_arguments.done"),
            "{types:?}"
        );
        assert!(
            !events(&body)
                .iter()
                .any(|e| e["type"] == "response.output_item.done"
                    && e["item"]["type"] == "function_call"),
            "{types:?}"
        );
        assert_eq!(types.last().unwrap(), "response.incomplete");
        let call = final_event(&body)["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .cloned()
            .expect("the cut-off call");
        assert_eq!(call["status"], "incomplete");
    }

    #[tokio::test]
    async fn a_completed_response_ends_with_response_completed_and_response_done() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(
            &app,
            json!({"model": "ok-model", "input": "hi", "stream": true}),
        )
        .await;
        let types = event_types(&body);
        assert_eq!(
            types[types.len() - 2..],
            ["response.completed", "response.done"]
        );
    }

    #[tokio::test]
    async fn a_stream_that_finished_is_not_failed_by_what_follows() {
        let (app, _) = test_app(false).await;
        for model in ["trailing-error-null", "done-without-blank-line"] {
            let (_, _, body) =
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;
            let types = event_types(&body);
            assert_eq!(
                types[types.len() - 2..],
                ["response.completed", "response.done"],
                "{model}"
            );
            assert_eq!(final_event(&body)["response"]["status"], "completed");
        }
    }

    #[tokio::test]
    async fn backend_error_code_type_param_and_retry_after_are_kept() {
        let (app, _) = test_app(false).await;
        for stream in [true, false] {
            for (model, status, message, type_, code, param) in [
                (
                    "context-too-long",
                    StatusCode::BAD_REQUEST,
                    "Input is too long.",
                    json!("invalid_request_error"),
                    json!("context_length_exceeded"),
                    json!("input"),
                ),
                (
                    "rate-limited",
                    StatusCode::TOO_MANY_REQUESTS,
                    "Slow down.",
                    json!("rate_limit_error"),
                    json!("rate_limit_exceeded"),
                    Value::Null,
                ),
                // A code that is not a string (the engine's HTTP status) is left out.
                (
                    "detail-object",
                    StatusCode::BAD_REQUEST,
                    "This model's maximum context length is 8192 tokens.",
                    json!("BadRequestError"),
                    Value::Null,
                    Value::Null,
                ),
                (
                    "error-without-message",
                    StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded",
                    json!("overloaded"),
                    Value::Null,
                    Value::Null,
                ),
            ] {
                let response = call_response(
                    &app,
                    json!({"model": model, "input": "hi", "stream": stream}),
                )
                .await;
                assert_eq!(response.status(), status, "{model}");
                let retry_after = response.headers().get("retry-after").cloned();
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let error: Value = serde_json::from_slice(&bytes).unwrap();
                let error = &error["error"];
                assert_eq!(error["message"], message, "{model}");
                assert_eq!(error["type"], type_, "{model}");
                assert_eq!(error["code"], code, "{model}");
                assert_eq!(error["param"], param, "{model}");
                if model == "rate-limited" {
                    assert_eq!(retry_after.unwrap(), "7");
                }
            }
        }
    }

    #[tokio::test]
    async fn a_midstream_error_keeps_its_code() {
        let (app, _) = test_app(false).await;
        for (model, code, message) in [
            (
                "midstream-coded",
                "invalid_prompt",
                "The prompt was rejected.",
            ),
            ("midstream-null-message", "server_error", "overloaded"),
        ] {
            let (_, _, body) =
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;
            let failed = final_event(&body);
            assert_eq!(failed["type"], "response.failed", "{model}");
            assert_eq!(failed["response"]["error"]["code"], code, "{model}");
            assert_eq!(failed["response"]["error"]["message"], message, "{model}");

            let (status, _, body) = call(
                &app,
                json!({"model": model, "input": "hi", "stream": false}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{model}");
            let error: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(error["error"]["code"], code, "{model}");
            assert_eq!(error["error"]["message"], message, "{model}");
        }
    }

    #[tokio::test]
    async fn the_proxys_own_errors_are_openai_error_bodies() {
        let (app, _) = test_app(false).await;
        let mut unreachable = app.clone();
        unreachable.backend_url = "http://127.0.0.1:1/v1/chat/completions".to_string();
        let mut impatient = app.clone();
        impatient.client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(100))
            .build()
            .unwrap();
        for (app, body, status, code) in [
            (
                &app,
                json!({"model": "ok-model", "input": "hi", "background": true}),
                StatusCode::BAD_REQUEST,
                "background_not_supported",
            ),
            (
                &unreachable,
                json!({"model": "ok-model", "input": "hi", "stream": true}),
                StatusCode::BAD_GATEWAY,
                "backend_unavailable",
            ),
            (
                &impatient,
                json!({"model": "slow", "input": "hi", "stream": true}),
                StatusCode::GATEWAY_TIMEOUT,
                "backend_timeout",
            ),
        ] {
            let (got, content_type, body) = call(app, body).await;
            assert_eq!(got, status, "{code}");
            assert!(content_type.starts_with("application/json"), "{code}");
            let error: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(error["error"]["code"], code);
            assert_eq!(error["error"]["message"], code);
        }
    }

    #[tokio::test]
    async fn the_stream_starts_with_response_created_and_response_in_progress() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(
            &app,
            json!({"model": "ok-model", "input": "hi", "stream": true}),
        )
        .await;
        let events = events(&body);
        assert_eq!(events[0]["type"], "response.created");
        assert_eq!(events[1]["type"], "response.in_progress");
        assert_eq!(events[1]["response"]["status"], "in_progress");
        assert_eq!(events[1]["response"]["id"], events[0]["response"]["id"]);
        let sequence: Vec<u64> = events
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert!(
            sequence.windows(2).all(|w| w[1] == w[0] + 1),
            "{sequence:?}"
        );
    }

    #[tokio::test]
    async fn content_part_events_carry_their_part() {
        let (app, _) = test_app(false).await;
        let (_, _, body) = call(
            &app,
            json!({"model": "ok-model", "input": "hi", "stream": true}),
        )
        .await;
        let part = |type_: &str| {
            events(&body)
                .into_iter()
                .find(|e| e["type"] == type_)
                .unwrap_or_else(|| panic!("{type_}"))["part"]
                .clone()
        };
        assert_eq!(
            part("response.content_part.added"),
            json!({"type": "output_text", "text": "", "annotations": []})
        );
        assert_eq!(
            part("response.content_part.done"),
            json!({"type": "output_text", "text": "hello", "annotations": []})
        );
    }

    #[tokio::test]
    async fn a_stream_that_fails_midway_neither_opens_nor_resets_the_breaker() {
        let (app, _) = test_app(true).await;
        let send = |model: &'static str| {
            let app = app.clone();
            async move {
                call(&app, json!({"model": model, "input": "hi", "stream": true})).await;
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        };
        for _ in 0..4 {
            send("server-fail").await;
        }
        // Five failed streams after four failed requests: not counted, so the breaker stays
        // closed, and not a success, so the four failures still count.
        for _ in 0..5 {
            send("midstream-error").await;
        }
        assert!(!app.circuit_breaker.read().await.is_open);
        send("server-fail").await;
        assert!(app.circuit_breaker.read().await.is_open);
    }

    #[tokio::test]
    async fn a_call_streamed_in_pieces_is_announced_and_finished_as_one_call() {
        let (app, _) = test_app(false).await;
        for (model, call_id, arguments) in [
            ("split-name", "call_ns", "{\"a\": 2, \"b\": 3}"),
            ("late-id", "call_real", "{\"a\": 2, \"b\": 3}"),
            ("repeated-name", "call_rep", "{\"a\": 2, \"b\": 3}"),
            ("name-only-call", "call_list", ""),
        ] {
            let (_, _, body) = call(&app, codex_mcp_request(model, true)).await;
            let items: Vec<Value> = events(&body)
                .into_iter()
                .filter(|e| {
                    matches!(
                        e["type"].as_str(),
                        Some("response.output_item.added" | "response.output_item.done")
                    ) && e["item"]["type"] == "function_call"
                })
                .collect();
            assert_eq!(items.len(), 2, "{model}: {body}");
            for event in &items {
                assert_eq!(event["item"]["namespace"], "mcp__calc", "{model}: {event}");
                assert_eq!(event["item"]["name"], "add", "{model}: {event}");
                assert_eq!(event["item"]["call_id"], call_id, "{model}: {event}");
                assert_eq!(event["item"]["id"], items[0]["item"]["id"], "{model}");
            }
            assert_eq!(items[1]["item"]["arguments"], arguments, "{model}");
            let calls = function_calls(&final_event(&body)["response"]);
            assert_eq!(calls[0]["name"], "add", "{model}");
            assert_eq!(calls[0]["call_id"], call_id, "{model}");
            assert_eq!(calls[0]["arguments"], arguments, "{model}");
        }
    }
}
