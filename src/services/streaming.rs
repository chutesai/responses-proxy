/// Maximum buffer size before clearing (1MB)
const MAX_BUFFER_SIZE: usize = 1_048_576;

/// Simple SSE event parser that accumulates lines until a blank line, then yields the combined `data:` payload.
/// This follows the SSE spec: multiple `data:` lines per event are joined by `\n`.
pub struct SseEventParser {
    buf: String,
    // Accumulates data: lines for the current event until blank line.
    cur_data_lines: Vec<String>,
    // The last line that is not an SSE field, as long as no SSE field has followed it.
    trailing_text: Option<String>,
}

/// What a stream ended with besides complete events.
#[derive(Debug, Default, PartialEq)]
pub struct StreamRemainder {
    /// The data of an event that the stream ended before its blank line.
    pub event: Option<String>,
    /// Text after the last SSE field that is not one itself, such as the bare JSON error the
    /// Chutes API ends a failed stream with.
    pub text: Option<String>,
}

/// Whether a line is an SSE field (`data`, `event`, `id`, `retry`) or a comment.
fn is_sse_field(line: &str) -> bool {
    line.starts_with(':')
        || ["data", "event", "id", "retry"].iter().any(|field| {
            line.strip_prefix(field)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(':'))
        })
}

impl SseEventParser {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(16 * 1024),
            cur_data_lines: Vec::with_capacity(4),
            trailing_text: None,
        }
    }

    /// Feed bytes and extract zero or more complete SSE event payloads (already joined).
    pub fn push_and_drain_events(&mut self, chunk: &[u8]) -> Vec<String> {
        let s = String::from_utf8_lossy(chunk);

        // Check buffer size limit to prevent unbounded growth
        if self.buf.len() + s.len() > MAX_BUFFER_SIZE {
            log::warn!(
                "⚠️  SSE buffer exceeded {}MB limit (current: {} bytes, incoming: {} bytes). Clearing buffer to prevent memory exhaustion.",
                MAX_BUFFER_SIZE / 1_048_576,
                self.buf.len(),
                s.len()
            );
            // Clear buffer and start fresh with new chunk
            self.buf.clear();
            self.cur_data_lines.clear();
        }

        self.buf.push_str(&s);
        let mut out = Vec::new();

        loop {
            // Find next newline
            let Some(pos) = self.buf.find('\n') else {
                break;
            };
            // Take one line (retain possible preceding \r, we'll trim)
            let mut line = self.buf.drain(..=pos).collect::<String>();
            if line.ends_with('\n') {
                line.pop();
            }
            if line.ends_with('\r') {
                line.pop();
            }
            let trimmed = line.as_str();

            // Blank line => event terminator
            if trimmed.is_empty() {
                if !self.cur_data_lines.is_empty() {
                    let payload = self.cur_data_lines.join("\n");
                    self.cur_data_lines.clear();
                    out.push(payload);
                }
                continue;
            }

            // Only collect `data:` lines, ignore other fields (e.g., `event:`/`id:`). Keep the
            // last line that is not a field, in case the stream ends with it.
            if let Some(rest) = trimmed.strip_prefix("data:") {
                self.cur_data_lines.push(rest.trim_start().to_string());
                self.trailing_text = None;
            } else if is_sse_field(trimmed) {
                self.trailing_text = None;
            } else {
                self.trailing_text = Some(trimmed.to_string());
            }
        }

        out
    }

    /// At the end of the stream: the event the stream ended before its blank line, and the
    /// text it ended with that is not an SSE field, whether or not the last line was terminated.
    pub fn finish(&mut self) -> StreamRemainder {
        let mut data = std::mem::take(&mut self.cur_data_lines);
        let mut text = self.trailing_text.take();
        let rest = std::mem::take(&mut self.buf);
        let rest = rest.trim();
        if let Some(value) = rest.strip_prefix("data:") {
            data.push(value.trim_start().to_string());
        } else if !rest.is_empty() && !is_sse_field(rest) {
            text = Some(rest.to_string());
        }
        StreamRemainder {
            event: (!data.is_empty()).then(|| data.join("\n")),
            text,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finish(stream: &str) -> (Vec<String>, StreamRemainder) {
        let mut parser = SseEventParser::new();
        let events = parser.push_and_drain_events(stream.as_bytes());
        (events, parser.finish())
    }

    #[test]
    fn a_complete_stream_leaves_nothing() {
        let (events, rest) = finish("data: a\n\n: comment\nevent: x\ndata: b\n\n");
        assert_eq!(events, ["a", "b"]);
        assert_eq!(rest, StreamRemainder::default());
    }

    #[test]
    fn trailing_text_is_kept_with_or_without_a_line_break() {
        for stream in [
            "data: a\n\n{\"error\": \"x\"}",
            "data: a\n\n{\"error\": \"x\"}\r\n",
        ] {
            let (_, rest) = finish(stream);
            assert_eq!(
                rest.text.as_deref(),
                Some("{\"error\": \"x\"}"),
                "{stream:?}"
            );
            assert_eq!(rest.event, None);
        }
    }

    #[test]
    fn text_followed_by_an_event_is_not_trailing() {
        let (events, rest) = finish("oops\ndata: a\n\n");
        assert_eq!(events, ["a"]);
        assert_eq!(rest, StreamRemainder::default());
    }

    #[test]
    fn an_event_without_its_blank_line_is_returned() {
        for stream in ["data: a\n\ndata: b\n", "data: a\n\ndata: b"] {
            let (events, rest) = finish(stream);
            assert_eq!(events, ["a"]);
            assert_eq!(rest.event.as_deref(), Some("b"), "{stream:?}");
            assert_eq!(rest.text, None);
        }
    }
}
