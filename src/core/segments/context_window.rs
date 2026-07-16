use super::{Segment, SegmentData};
use crate::config::{InputData, ModelConfig, SegmentId, TranscriptEntry};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ContextTokenSource {
    #[default]
    Auto,
    Usage,
    Native,
}

impl ContextTokenSource {
    fn from_value(value: &str) -> Self {
        match value.to_ascii_lowercase().as_str() {
            "usage" | "transcript" => Self::Usage,
            "native" | "telemetry" => Self::Native,
            _ => Self::Auto,
        }
    }
}

#[derive(Default)]
pub struct ContextWindowSegment {
    token_source: ContextTokenSource,
    show_compaction_count: bool,
}

impl ContextWindowSegment {
    pub fn new() -> Self {
        let token_source = env::var("CCLINE_CONTEXT_TOKEN_SOURCE")
            .map(|value| ContextTokenSource::from_value(&value))
            .unwrap_or_default();
        Self {
            token_source,
            show_compaction_count: false,
        }
    }

    pub fn with_options(token_source: Option<&str>, show_compaction_count: bool) -> Self {
        let mut segment = Self::new();
        if let Some(source) = token_source {
            segment.token_source = ContextTokenSource::from_value(source);
        }
        segment.show_compaction_count = show_compaction_count;
        segment
    }

    fn context_limit_for_model(model_id: &str) -> u32 {
        ModelConfig::load().get_context_limit(model_id)
    }

    fn context_tokens(&self, input: &InputData) -> (Option<u32>, &'static str, Option<u32>) {
        let native = || native_context_tokens(input);
        let usage = || parse_transcript_usage(&input.transcript_path);

        match self.token_source {
            ContextTokenSource::Auto => native()
                .map(|(tokens, limit)| (Some(tokens), "native", Some(limit)))
                .unwrap_or_else(|| (usage(), "usage", None)),
            ContextTokenSource::Native => native()
                .map(|(tokens, limit)| (Some(tokens), "native", Some(limit)))
                .unwrap_or((None, "native", None)),
            ContextTokenSource::Usage => (usage(), "usage", None),
        }
    }
}

impl Segment for ContextWindowSegment {
    fn collect(&self, input: &InputData) -> Option<SegmentData> {
        let context_limit = Self::context_limit_for_model(&input.model.id);
        let (context_tokens, token_source, native_limit) = self.context_tokens(input);

        let mut metadata = HashMap::new();
        metadata.insert("limit".to_string(), context_limit.to_string());
        metadata.insert("effective_limit".to_string(), context_limit.to_string());
        metadata.insert("model".to_string(), input.model.id.clone());
        metadata.insert("token_source".to_string(), token_source.to_string());
        if let Some(limit) = native_limit {
            metadata.insert("native_limit".to_string(), limit.to_string());
        }

        let primary = if let Some(tokens) = context_tokens {
            let used = tokens as f64 / context_limit as f64 * 100.0;
            let left = (100.0 - used).max(0.0);
            metadata.insert("tokens".to_string(), tokens.to_string());
            metadata.insert("percentage".to_string(), used.to_string());
            metadata.insert("left_percentage".to_string(), left.to_string());

            format!(
                "Ctx {} / {} · {} used · {} left",
                format_tokens(tokens),
                format_tokens(context_limit),
                format_percentage(used),
                format_percentage(left)
            )
        } else {
            metadata.insert("tokens".to_string(), "-".to_string());
            metadata.insert("percentage".to_string(), "-".to_string());
            metadata.insert("left_percentage".to_string(), "-".to_string());
            format!("Ctx - / {} · - used · - left", format_tokens(context_limit))
        };

        let compaction_count = if self.show_compaction_count {
            compaction_count(input.session_id.as_deref())
        } else {
            0
        };
        metadata.insert("compaction_count".to_string(), compaction_count.to_string());

        Some(SegmentData {
            primary: if compaction_count > 0 {
                format!("{} · compact ×{}", primary, compaction_count)
            } else {
                primary
            },
            secondary: String::new(),
            metadata,
        })
    }

    fn id(&self) -> SegmentId {
        SegmentId::ContextWindow
    }
}

fn native_context_tokens(input: &InputData) -> Option<(u32, u32)> {
    let telemetry = input.context_window.as_ref()?;
    let native_limit = telemetry.context_window_size?;
    let used_percentage = telemetry.used_percentage?;
    if !native_limit.is_finite()
        || !used_percentage.is_finite()
        || native_limit <= 0.0
        || used_percentage < 0.0
        || native_limit > u32::MAX as f64
    {
        return None;
    }

    let tokens = native_limit * used_percentage / 100.0;
    if !tokens.is_finite() || tokens < 0.0 || tokens > u32::MAX as f64 {
        return None;
    }

    Some((tokens.round() as u32, native_limit.round() as u32))
}

fn format_tokens(tokens: u32) -> String {
    if tokens < 1_000 {
        return tokens.to_string();
    }
    let thousands = tokens as f64 / 1_000.0;
    if thousands.fract() == 0.0 {
        format!("{thousands:.0}k")
    } else {
        format!("{thousands:.1}k")
    }
}

fn format_percentage(percentage: f64) -> String {
    if percentage.fract().abs() < f64::EPSILON {
        format!("{percentage:.0}%")
    } else {
        format!("{percentage:.1}%")
    }
}

fn compaction_count(session_id: Option<&str>) -> usize {
    let session_id = match session_id.filter(|id| !id.is_empty()) {
        Some(id) => id,
        None => return 0,
    };
    let state_dir = env::var_os("CCLINE_COMPACTION_STATE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            dirs::home_dir().map(|home| {
                home.join(".claude")
                    .join("ccline")
                    .join("state")
                    .join("compactions")
            })
        });
    let state_dir = match state_dir {
        Some(path) => path,
        None => return 0,
    };
    compaction_count_in_dir(session_id, &state_dir)
}

fn compaction_count_in_dir(session_id: &str, state_dir: &Path) -> usize {
    let key = format!("{:x}", Sha256::digest(session_id.as_bytes()));
    let file = match fs::File::open(state_dir.join(format!("{key}.jsonl"))) {
        Ok(file) => file,
        Err(_) => return 0,
    };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty())
        .count()
}

fn parse_transcript_usage<P: AsRef<Path>>(transcript_path: P) -> Option<u32> {
    let path = transcript_path.as_ref();

    // Try to parse from current transcript file
    if let Some(usage) = try_parse_transcript_file(path) {
        return Some(usage);
    }

    // If file doesn't exist, try to find usage from project history
    if !path.exists() {
        if let Some(usage) = try_find_usage_from_project_history(path) {
            return Some(usage);
        }
    }

    None
}

fn try_parse_transcript_file(path: &Path) -> Option<u32> {
    let file = fs::File::open(path).ok()?;
    let reader = BufReader::new(file);
    let lines: Vec<String> = reader
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_default();

    if lines.is_empty() {
        return None;
    }

    // Check if the last line is a summary
    let last_line = lines.last()?.trim();
    if let Ok(entry) = serde_json::from_str::<TranscriptEntry>(last_line) {
        if entry.r#type.as_deref() == Some("summary") {
            // Handle summary case: find usage by leafUuid
            if let Some(leaf_uuid) = &entry.leaf_uuid {
                let project_dir = path.parent()?;
                return find_usage_by_leaf_uuid(leaf_uuid, project_dir);
            }
        }
    }

    // Normal case: find the last assistant message in current file
    for line in lines.iter().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if let Ok(entry) = serde_json::from_str::<TranscriptEntry>(line) {
            if entry.r#type.as_deref() == Some("assistant") {
                if let Some(message) = &entry.message {
                    if let Some(raw_usage) = &message.usage {
                        let normalized = raw_usage.clone().normalize();
                        return Some(normalized.display_tokens());
                    }
                }
            }
        }
    }

    None
}

fn find_usage_by_leaf_uuid(leaf_uuid: &str, project_dir: &Path) -> Option<u32> {
    // Search for the leafUuid across all session files in the project directory
    let entries = fs::read_dir(project_dir).ok()?;

    for entry in entries {
        let entry = entry.ok()?;
        let path = entry.path();

        if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }

        if let Some(usage) = search_uuid_in_file(&path, leaf_uuid) {
            return Some(usage);
        }
    }

    None
}

fn search_uuid_in_file(path: &Path, target_uuid: &str) -> Option<u32> {
    let file = fs::File::open(path).ok()?;
    let reader = BufReader::new(file);
    let lines: Vec<String> = reader
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_default();

    // Find the message with target_uuid
    for line in &lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if let Ok(entry) = serde_json::from_str::<TranscriptEntry>(line) {
            if let Some(uuid) = &entry.uuid {
                if uuid == target_uuid {
                    // Found the target message, check its type
                    if entry.r#type.as_deref() == Some("assistant") {
                        // Direct assistant message with usage
                        if let Some(message) = &entry.message {
                            if let Some(raw_usage) = &message.usage {
                                let normalized = raw_usage.clone().normalize();
                                return Some(normalized.display_tokens());
                            }
                        }
                    } else if entry.r#type.as_deref() == Some("user") {
                        // User message, need to find the parent assistant message
                        if let Some(parent_uuid) = &entry.parent_uuid {
                            return find_assistant_message_by_uuid(&lines, parent_uuid);
                        }
                    }
                    break;
                }
            }
        }
    }

    None
}

fn find_assistant_message_by_uuid(lines: &[String], target_uuid: &str) -> Option<u32> {
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if let Ok(entry) = serde_json::from_str::<TranscriptEntry>(line) {
            if let Some(uuid) = &entry.uuid {
                if uuid == target_uuid && entry.r#type.as_deref() == Some("assistant") {
                    if let Some(message) = &entry.message {
                        if let Some(raw_usage) = &message.usage {
                            let normalized = raw_usage.clone().normalize();
                            return Some(normalized.display_tokens());
                        }
                    }
                }
            }
        }
    }

    None
}

fn try_find_usage_from_project_history(transcript_path: &Path) -> Option<u32> {
    let project_dir = transcript_path.parent()?;

    // Find the most recent session file in the project directory
    let mut session_files: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(project_dir).ok()?;

    for entry in entries {
        let entry = entry.ok()?;
        let path = entry.path();

        if path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            session_files.push(path);
        }
    }

    if session_files.is_empty() {
        return None;
    }

    // Sort by modification time (most recent first)
    session_files.sort_by_key(|path| {
        fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH)
    });
    session_files.reverse();

    // Try to find usage from the most recent session
    for session_path in &session_files {
        if let Some(usage) = try_parse_transcript_file(session_path) {
            return Some(usage);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ContextWindowTelemetry, Model, Workspace};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn input(telemetry: Option<ContextWindowTelemetry>) -> InputData {
        InputData {
            model: Model {
                id: "claude-opus-4-8[1m]".into(),
                display_name: "Opus 4.8".into(),
            },
            workspace: Workspace {
                current_dir: "/tmp".into(),
            },
            transcript_path: "/missing/transcript.jsonl".into(),
            session_id: Some("session-test".into()),
            context_window: telemetry,
            cost: None,
            output_style: None,
        }
    }

    #[test]
    fn native_telemetry_restores_active_tokens() {
        let input = input(Some(ContextWindowTelemetry {
            context_window_size: Some(1_000_000.0),
            used_percentage: Some(4.0),
        }));
        assert_eq!(native_context_tokens(&input), Some((40_000, 1_000_000)));
        assert_eq!(format_percentage(40_000.0 / 272_000.0 * 100.0), "14.7%");
    }

    #[test]
    fn invalid_native_telemetry_is_rejected() {
        for percentage in [f64::NAN, f64::INFINITY, -1.0] {
            let input = input(Some(ContextWindowTelemetry {
                context_window_size: Some(1_000_000.0),
                used_percentage: Some(percentage),
            }));
            assert_eq!(native_context_tokens(&input), None);
        }
    }

    #[test]
    fn auto_falls_back_to_usage_when_native_is_invalid() {
        let input = input(Some(ContextWindowTelemetry {
            context_window_size: Some(0.0),
            used_percentage: Some(10.0),
        }));
        let segment = ContextWindowSegment::with_options(Some("auto"), false);
        let (tokens, source, native_limit) = segment.context_tokens(&input);
        assert_eq!(tokens, None);
        assert_eq!(source, "usage");
        assert_eq!(native_limit, None);
    }

    #[test]
    fn context_segment_recalculates_native_telemetry_against_effective_limit() {
        let input = input(Some(ContextWindowTelemetry {
            context_window_size: Some(1_000_000.0),
            used_percentage: Some(4.0),
        }));
        let segment = ContextWindowSegment::with_options(Some("native"), false);
        let data = segment.collect(&input).unwrap();
        assert_eq!(data.primary, "Ctx 40k / 272k · 14.7% used · 85.3% left");
        assert_eq!(data.metadata.get("native_limit"), Some(&"1000000".into()));
        assert_eq!(data.metadata.get("effective_limit"), Some(&"272000".into()));
    }

    #[test]
    fn usage_source_does_not_consume_native_telemetry() {
        let input = input(Some(ContextWindowTelemetry {
            context_window_size: Some(1_000_000.0),
            used_percentage: Some(4.0),
        }));
        let segment = ContextWindowSegment::with_options(Some("usage"), false);
        let (tokens, source, native_limit) = segment.context_tokens(&input);
        assert_eq!(tokens, None);
        assert_eq!(source, "usage");
        assert_eq!(native_limit, None);
    }

    #[test]
    fn compaction_count_ignores_blank_lines_and_missing_files() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let state_dir = env::temp_dir().join(format!("ccline-compaction-test-{unique}"));
        fs::create_dir_all(&state_dir).unwrap();
        let key = format!("{:x}", Sha256::digest(b"session-test"));
        fs::write(
            state_dir.join(format!("{key}.jsonl")),
            "{\"trigger\":\"auto\"}\n\n  \n{\"trigger\":\"manual\"}\n",
        )
        .unwrap();

        assert_eq!(compaction_count_in_dir("session-test", &state_dir), 2);
        assert_eq!(compaction_count_in_dir("missing-session", &state_dir), 0);
        fs::remove_dir_all(state_dir).unwrap();
    }
}
