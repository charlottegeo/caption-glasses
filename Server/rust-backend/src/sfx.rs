use sherpa_onnx::{AudioTagging, AudioTaggingConfig, AudioTaggingModelConfig};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use crate::SAMPLE_RATE;

const TOP_K: usize = 12;
const SPECIFIC_MIN_PROB: f32 = 0.22;
const TRANSIENT_INSTANT_PROB: f32 = 0.75;
const EMA_DECAY: f32 = 0.65;
const EMA_BLEND: f32 = 0.55;
const MIN_STREAK: usize = 2;

const AMBIENT_NOISE_LABELS: &[&str] = &[
    "Chatter",
    "Crowd",
    "Hubbub, speech noise, speech babble",
    "Traffic noise, roadway noise",
    "Wind",
    "Wind noise (microphone)",
    "Rain",
    "Rain on surface",
    "Air conditioning",
    "Hum",
    "Mains hum",
    "Static",
    "White noise",
    "Pink noise",
];

const SPEECH_FILLER_LABELS: &[&str] = &[
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
];

const GENERIC_PARENT_LABELS: &[&str] = &[
    "Music",
    "Musical instrument",
    "Animal",
    "Domestic animals, pets",
    "Vehicle",
    "Sound effect",
    "Inside, small room",
];

#[derive(Default)]
struct LabelTracker {
    ema_scores: HashMap<String, f32>,
    streak_label: Option<String>,
    streak_count: usize,
}

pub struct SfxClassifier {
    tagger: AudioTagging,
    category_map: HashMap<String, String>,
    music_labels: HashSet<String>,
    ignore_labels: HashSet<String>,
    tracker: Mutex<LabelTracker>,
}

pub struct Detection {
    pub label: String,
    pub category: String,
    pub score: f32,
}

#[derive(Default)]
pub struct AnalyzeResult {
    pub detection: Option<Detection>,
    pub is_music: bool,
    pub ambient_noise: f32,
}

impl SfxClassifier {
    pub fn load(
        model_dir: &str,
        num_threads: i32,
        categories_path: Option<&str>,
        ignore_labels: &[String],
    ) -> anyhow::Result<Self> {
        let model_path = first_existing(model_dir, &["model.int8.onnx", "model.onnx"]);
        let labels_path = format!("{model_dir}/class_labels_indices.csv");
        if !Path::new(&model_path).exists() {
            anyhow::bail!("SFX model file missing: {model_path}");
        }
        if !Path::new(&labels_path).exists() {
            anyhow::bail!("SFX labels file missing: {labels_path}");
        }

        let music_labels = parse_music_labels(&labels_path)?;

        let config = AudioTaggingConfig {
            model: AudioTaggingModelConfig {
                ced: Some(model_path),
                num_threads,
                debug: false,
                provider: Some("cpu".into()),
                ..Default::default()
            },
            labels: Some(labels_path),
            top_k: TOP_K as i32,
        };

        let tagger = AudioTagging::create(&config)
            .ok_or_else(|| anyhow::anyhow!("failed to create CED AudioTagging model"))?;

        let category_map = load_category_map(categories_path)?;
        let mut ignored: HashSet<String> = ignore_labels.iter().map(|s| s.to_lowercase()).collect();
        for label in SPEECH_FILLER_LABELS {
            ignored.insert(label.to_lowercase());
        }

        eprintln!("[sfx] CED AudioTagging ready ({num_threads} threads)");
        Ok(Self {
            tagger,
            category_map,
            music_labels,
            ignore_labels: ignored,
            tracker: Mutex::new(LabelTracker::default()),
        })
    }

    pub fn analyze(
        &self,
        pcm: &[f32],
        sfx_threshold: f32,
        music_threshold: f32,
    ) -> AnalyzeResult {
        let stream = self.tagger.create_stream();
        stream.accept_waveform(SAMPLE_RATE as i32, pcm);
        let events = self.tagger.compute(&stream, TOP_K as i32);

        let is_music = events
            .iter()
            .any(|e| e.prob >= music_threshold && self.category_for(&e.name) == "music");

        let mut ambient_noise = 0.0_f32;
        for ev in &events {
            let clean = normalize_label(&ev.name);
            if is_ambient_noise_label(&clean) {
                ambient_noise = ambient_noise.max(ev.prob);
            }
        }

        let mut tracker = self.tracker.lock().unwrap();

        for score in tracker.ema_scores.values_mut() {
            *score *= EMA_DECAY;
        }
        tracker.ema_scores.retain(|_, v| *v >= 0.05);

        let mut raw_probs: HashMap<String, f32> = HashMap::new();
        for ev in events {
            let name = normalize_label(&ev.name);
            if self.ignore_labels.contains(&name.to_lowercase()) {
                continue;
            }
            let prev = tracker.ema_scores.get(&name).copied().unwrap_or(0.0);
            let smoothed = EMA_BLEND * ev.prob + (1.0 - EMA_BLEND) * prev;
            tracker.ema_scores.insert(name.clone(), smoothed);
            raw_probs.insert(name, ev.prob);
        }

        let best_specific = tracker
            .ema_scores
            .iter()
            .filter(|(name, score)| !is_generic_parent(name) && **score >= SPECIFIC_MIN_PROB)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(name, &score)| (name.clone(), score));

        let best_generic = tracker
            .ema_scores
            .iter()
            .filter(|(_, score)| **score >= sfx_threshold)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(name, &score)| (name.clone(), score));
        let Some((winner, smoothed_score)) = best_specific.or(best_generic) else {
            tracker.streak_label = None;
            tracker.streak_count = 0;
            return AnalyzeResult {
                detection: None,
                is_music,
                ambient_noise,
            };
        };

        let raw_prob = raw_probs.get(&winner).copied().unwrap_or(0.0);
        if raw_prob < SPECIFIC_MIN_PROB {
            return AnalyzeResult {
                detection: None,
                is_music,
                ambient_noise,
            };
        }

        if tracker.streak_label.as_deref() == Some(&winner) {
            tracker.streak_count += 1;
        } else {
            tracker.streak_label = Some(winner.clone());
            tracker.streak_count = 1;
        }

        if tracker.streak_count < MIN_STREAK && raw_prob < TRANSIENT_INSTANT_PROB {
            return AnalyzeResult {
                detection: None,
                is_music,
                ambient_noise,
            };
        }

        let detection = Detection {
            category: self.category_for(&winner),
            label: winner,
            score: raw_prob.max(smoothed_score),
        };
        AnalyzeResult {
            detection: Some(detection),
            is_music,
            ambient_noise,
        }
    }

    fn category_for(&self, label: &str) -> String {
        let clean = normalize_label(label);
        if let Some(cat) = self
            .category_map
            .get(&clean)
            .or_else(|| self.category_map.get(label))
        {
            return cat.clone();
        }
        if self.music_labels.contains(&clean.to_lowercase()) {
            "music".into()
        } else {
            "ambient".into()
        }
    }
}

fn parse_music_labels(path: &str) -> anyhow::Result<HashSet<String>> {
    let raw = std::fs::read_to_string(path)?;
    let mut labels = HashSet::new();

    let mut record = String::new();
    let mut in_quotes = false;
    for line in raw.lines() {
        if !record.is_empty() {
            record.push(' ');
        }
        record.push_str(line);
        let quotes = line.bytes().filter(|&b| b == b'"').count();
        if quotes % 2 == 1 {
            in_quotes = !in_quotes;
        }
        if in_quotes {
            continue;
        }

        if let Some((idx_str, rest)) = record.split_once(',') {
            if let Ok(idx) = idx_str.trim().parse::<usize>() {
                if let Some((_, raw_name)) = rest.split_once(',') {
                    let is_music_range = (27..=37).contains(&idx)
                        || (137..=199).contains(&idx)
                        || (208..=282).contains(&idx);
                    if is_music_range {
                        let clean = normalize_label(raw_name.trim().trim_matches('"'));
                        labels.insert(clean.to_lowercase());
                    }
                }
            }
        }
        record.clear();
    }
    Ok(labels)
}

fn normalize_label(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_generic_parent(label: &str) -> bool {
    GENERIC_PARENT_LABELS
        .iter()
        .any(|p| p.eq_ignore_ascii_case(label))
}

fn is_ambient_noise_label(label: &str) -> bool {
    AMBIENT_NOISE_LABELS
        .iter()
        .any(|n| n.eq_ignore_ascii_case(label))
}

fn load_category_map(path: Option<&str>) -> anyhow::Result<HashMap<String, String>> {
    let Some(path) = path else {
        return Ok(HashMap::new());
    };
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

fn first_existing(dir: &str, names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("{dir}/{name}"))
        .find(|p| Path::new(p).exists())
        .unwrap_or_else(|| format!("{dir}/{}", names[0]))
}
