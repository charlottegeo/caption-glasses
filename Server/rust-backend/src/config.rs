use serde::{Deserialize, Serialize};
use std::str::FromStr;

use crate::events::SessionSettingsPatch;

#[derive(Debug, Clone)]
pub enum AudioSourceType {
    Mic,
    System,
    WebSocket,
    File(String),
}

///Startup configuration loaded from environment variables
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub audio_source: AudioSourceType,
    pub ws_port: u16,
    //If set, connect to this url instead of running a local server
    pub ws_url: Option<String>,
    pub zipformer_dir: String,
    pub zipformer_threads: i32,
    pub parakeet_dir: String,
    pub parakeet_threads: i32,
    pub sfx_model_dir: String,
    pub sfx_threads: i32,
    pub sfx_categories_path: Option<String>,
    pub sfx_ignore_labels: Vec<String>,
    pub diarize_enabled: bool,
    pub pyannote_seg_dir: String,
    pub speaker_model_path: String,
    pub diarize_threads: i32,
    pub diarize_match_threshold: f32,
    pub diarize_debug: bool,
    pub profanity_filter_default: bool,
    pub blacklist_words: Vec<String>,
    pub whitelist_words: Vec<String>,

    pub default_session: SessionSettings,
}

impl AppConfig {
    pub fn load() -> anyhow::Result<Self> {
        dotenvy::dotenv().ok();

        let audio_source = parse_audio_source(&env_or("AUDIO_SOURCE", "mic"))?;

        let mut default_session = SessionSettings {
            profanity_filter: env_parsed("PROFANITY_FILTER").unwrap_or(false),
            phrase_timeout_sec: env_parsed("PHRASE_TIMEOUT_SEC").unwrap_or(0.55),
            max_utterance_sec: env_parsed("MAX_UTTERANCE_SEC").unwrap_or(5.0),
            speaker_reset_sec: env_parsed("SPEAKER_RESET_SEC").unwrap_or(45.0),
            ..SessionSettings::default()
        };
        if env_or("CONTENT_MODE", "speech") == "lyrics" {
            default_session.apply_mode("lyrics");
        }

        Ok(Self {
            audio_source,
            ws_port: env_parsed("WS_PORT").unwrap_or(8080),
            ws_url: env_non_empty("WS_URL"),

            zipformer_dir: env_or(
                "ZIPFORMER_MODEL_DIR",
                "models/sherpa-onnx-streaming-zipformer-en-2023-06-26",
            ),
            zipformer_threads: env_parsed("ZIPFORMER_THREADS").unwrap_or(2),
            parakeet_dir: env_or(
                "PARAKEET_MODEL_DIR",
                "models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            ),
            parakeet_threads: env_parsed("PARAKEET_THREADS").unwrap_or(4),
            sfx_model_dir: env_or(
                "SFX_MODEL_DIR",
                "models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19",
            ),
            sfx_threads: env_parsed("SFX_THREADS").unwrap_or(1),
            sfx_categories_path: env_non_empty("SFX_CATEGORIES_PATH"),
            sfx_ignore_labels: env_csv("SFX_IGNORE_LABELS"),
            diarize_enabled: env_parsed("DIARIZE_ENABLED").unwrap_or(true),
            pyannote_seg_dir: env_or(
                "PYANNOTE_SEG_DIR",
                "models/sherpa-onnx-pyannote-segmentation-3-0",
            ),
            speaker_model_path: env_or(
                "SPEAKER_MODEL_PATH",
                "models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
            ),
            diarize_threads: env_parsed("DIARIZE_THREADS").unwrap_or(1),
            diarize_match_threshold: env_parsed("DIARIZE_MATCH_THRESHOLD").unwrap_or(0.40),
            diarize_debug: env_parsed("DIARIZE_DEBUG").unwrap_or(false),

            profanity_filter_default: env_parsed("PROFANITY_FILTER_DEFAULT").unwrap_or(false),
            blacklist_words: env_csv("BLACKLIST_WORDS"),
            whitelist_words: env_csv("WHITELIST_WORDS"),

            default_session,
        })
    }
}

///Per-connection runtime settings for websocket clients
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionSettings {
    pub content_mode: String, //"speech" or "lyrics"
    pub profanity_filter: bool,
    pub translation_mode: bool,

    pub phrase_timeout_sec: f32,
    pub max_utterance_sec: f32,
    pub vad_sensitivity_boost: f32,
    pub speaker_reset_sec: f32,
    pub telemetry_enabled: bool,
}

impl Default for SessionSettings {
    fn default() -> Self {
        Self {
            content_mode: "speech".into(),
            profanity_filter: false,
            translation_mode: false,
            phrase_timeout_sec: 0.55,
            max_utterance_sec: 5.0,
            vad_sensitivity_boost: 0.0,
            speaker_reset_sec: 45.0,
            telemetry_enabled: false,
        }
    }
}

impl SessionSettings {
    pub fn apply_patch(&mut self, patch: SessionSettingsPatch) {
        if let Some(v) = patch.content_mode {
            self.content_mode = v;
        }
        if let Some(v) = patch.profanity_filter {
            self.profanity_filter = v;
        }
        if let Some(v) = patch.translation_mode {
            self.translation_mode = v;
        }
        if let Some(v) = patch.phrase_timeout_sec {
            self.phrase_timeout_sec = v.clamp(0.2, 5.0);
        }
        if let Some(v) = patch.max_utterance_sec {
            self.max_utterance_sec = v.clamp(0.2, 20.0);
        }
        if let Some(v) = patch.vad_sensitivity_boost {
            self.vad_sensitivity_boost = v.clamp(-0.3, 0.3);
        }
        if let Some(v) = patch.speaker_reset_sec {
            self.speaker_reset_sec = v.clamp(5.0, 600.0);
        }
    }

    pub fn apply_mode(&mut self, mode: &str) {
        match mode {
            "balanced" => {
                self.content_mode = "speech".into();
                self.phrase_timeout_sec = 0.55;
                self.max_utterance_sec = 5.0;
                self.vad_sensitivity_boost = 0.0;
            }
            "lyrics" => {
                self.content_mode = "lyrics".into();
                self.phrase_timeout_sec = 1.5;
                self.max_utterance_sec = 14.0;
                self.vad_sensitivity_boost = 0.14;
            }
            _ => {}
        }
    }
}

fn parse_audio_source(s: &str) -> anyhow::Result<AudioSourceType> {
    let lower = s.trim().to_ascii_lowercase();
    if let Some(path) = s.trim().strip_prefix("file:") {
        return Ok(AudioSourceType::File(path.trim().to_string()));
    }
    match lower.as_str() {
        "mic" | "microphone" | "input" => Ok(AudioSourceType::Mic),
        "system" | "loopback" | "desktop" | "wasapi" => Ok(AudioSourceType::System),
        "ws" | "websocket" => Ok(AudioSourceType::WebSocket),
        _ => anyhow::bail!("unknown AUDIO_SOURCE={s:?}; expected mic, system, ws, or file:path"),
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn env_or(key: &str, default: &str) -> String {
    env_non_empty(key).unwrap_or_else(|| default.to_string())
}

fn env_parsed<T: FromStr>(key: &str) -> Option<T> {
    env_non_empty(key).and_then(|v| v.parse().ok())
}

fn env_csv(key: &str) -> Vec<String> {
    env_non_empty(key)
        .map(|raw| {
            raw.split(',')
                .map(|w| w.trim().to_lowercase())
                .filter(|w| !w.is_empty())
                .collect()
        })
        .unwrap_or_default()
}
