use serde::{Deserialize, Serialize};

use crate::config::SessionSettings;

///Events produced by the server and sent to clients
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Partial {
        epoch: u64,
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        speaker: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        language: Option<String>,
    },
    Final {
        epoch: u64,
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        speaker: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        language: Option<String>,
        #[serde(skip_serializing_if = "is_false")]
        revise: bool,
    },
    Sound {
        text: String,
        labels: Vec<SoundLabel>,
        speaker: String,
    },
    Settings {
        settings: SessionSettings,
    },
    Telemetry {
        speech_prob: f32,
        input_rms: f32,
        noise_score: f32,
        vad_threshold: f32,
        capturing: bool,
        content_mode: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundLabel {
    pub label: String,
    pub category: String,
    pub score: f32,
    #[serde(default)]
    pub transient: bool,
}

///JSON commands received from WebSocket clients
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientCommand {
    SetTask { value: String },
    SetProfanityFilter { value: bool },
    SetSfxCategories { value: Option<Vec<String>> },
    SetCaptionTelemetry { value: bool },
    SetMode { value: String },
    SetSettings { value: SessionSettingsPatch },
    GetSettings,
    ResetSpeakers,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionSettingsPatch {
    pub content_mode: Option<String>,
    pub profanity_filter: Option<bool>,
    pub translation_mode: Option<bool>,
    pub phrase_timeout_sec: Option<f32>,
    pub max_utterance_sec: Option<f32>,
    pub vad_sensitivity_boost: Option<f32>,
    pub speaker_reset_sec: Option<f32>,
}

fn is_false(v: &bool) -> bool {
    !*v
}
