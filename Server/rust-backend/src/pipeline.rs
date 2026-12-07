use crate::config::SessionSettings;
use crate::events::{ServerEvent, SoundLabel};
use crate::music::MusicWindower;
use crate::partial::PartialMsg;
use crate::sfx::SfxClassifier;
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering},
    mpsc as std_mpsc,
};
use tokio::sync::broadcast;

const VAD_CHUNK_SAMPLES: usize = 512;
const MIN_VOICED_CHUNKS: usize = 7;
const NOISY_MIN_VOICED_CHUNKS: usize = 10;
const PARTIAL_EVERY_CHUNKS: usize = 2;
const INTERIM_EVERY_CHUNKS: usize = 56;
const MIN_INTERIM_SAMPLES: usize = crate::SAMPLE_RATE as usize * 2;
const PRE_ROLL_CHUNKS: usize = 10;
const ROLLING_OVERLAP_SAMPLES: usize = (crate::SAMPLE_RATE as usize * 2) / 5;
const SFX_WINDOW_SAMPLES: usize = (crate::SAMPLE_RATE as usize * 5) / 2;
const SFX_HOP_SAMPLES: usize = crate::SAMPLE_RATE as usize * 2;
const SFX_THRESHOLD: f32 = 0.4;
const MUSIC_GATE_THRESHOLD: f32 = 0.4;
const NOISE_WINDOW_CHUNKS: usize = 250;
const NOISE_UPDATE_EVERY: usize = 16;
const MUSIC_HOLD_HOPS: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct AmbientContext {
    pub music_active: bool,
    pub ambient_noise: f32,
}

struct SharedAmbient {
    music_hold: AtomicU8,
    ambient_noise_bits: AtomicU32,
}

impl SharedAmbient {
    fn new() -> Self {
        Self {
            music_hold: AtomicU8::new(0),
            ambient_noise_bits: AtomicU32::new(0.0_f32.to_bits()),
        }
    }

    fn snapshot(&self) -> AmbientContext {
        AmbientContext {
            music_active: self.music_hold.load(Ordering::Relaxed) > 0,
            ambient_noise: f32::from_bits(self.ambient_noise_bits.load(Ordering::Relaxed)),
        }
    }

    fn update(&self, is_music: bool, raw_ambient_noise: f32) {
        if is_music {
            self.music_hold.store(MUSIC_HOLD_HOPS, Ordering::Relaxed);
        } else {
            let _ = self.music_hold.fetch_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |v| Some(v.saturating_sub(1)),
            );
        }

        let prev = f32::from_bits(self.ambient_noise_bits.load(Ordering::Relaxed));
        let smoothed = 0.5 * raw_ambient_noise + 0.5 * prev;
        self.ambient_noise_bits
            .store(smoothed.to_bits(), Ordering::Relaxed);
    }
}

pub struct AcousticsTracker {
    pub noise_rms_ema: f32,
    pub noise_score: f32,
    pub last_rms: f32,
    pub snr_db: f32,
    pub effective_threshold: f32,
    rms_history: VecDeque<f32>,
    chunks_since_floor: usize,
}

impl AcousticsTracker {
    pub fn new() -> Self {
        Self {
            noise_rms_ema: 0.005,
            noise_score: 0.0,
            last_rms: 0.0,
            snr_db: 0.0,
            effective_threshold: 0.50,
            rms_history: VecDeque::with_capacity(NOISE_WINDOW_CHUNKS + 1),
            chunks_since_floor: 0,
        }
    }

    pub fn update(
        &mut self,
        chunk: &[f32],
        probability: f32,
        speaking: bool,
        settings: &SessionSettings,
        ambient: AmbientContext,
    ) -> bool {
        let rms = chunk_rms(chunk);
        self.last_rms = rms;

        self.rms_history.push_back(rms);
        if self.rms_history.len() > NOISE_WINDOW_CHUNKS {
            self.rms_history.pop_front();
        }
        self.chunks_since_floor += 1;

        if self.chunks_since_floor >= NOISE_UPDATE_EVERY && self.rms_history.len() >= 32 {
            self.chunks_since_floor = 0;
            let mut sorted: Vec<f32> = self.rms_history.iter().copied().collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let floor = sorted[(sorted.len() * 15) / 100];

            let alpha = if floor < self.noise_rms_ema { 0.25 } else { 0.08 };
            self.noise_rms_ema = (1.0 - alpha) * self.noise_rms_ema + alpha * floor;
        }

        self.noise_score = ((self.noise_rms_ema - 0.002) / 0.048).clamp(0.0, 1.0);
        self.snr_db = 20.0 * (rms / self.noise_rms_ema.max(1e-5)).max(1e-3).log10();

        if settings.content_mode == "lyrics" {
            let enter = (0.30 - settings.vad_sensitivity_boost).clamp(0.12, 0.70);
            let exit = (enter - 0.14).max(0.08);
            self.effective_threshold = if speaking { exit } else { enter };
            let has_vocal_energy = rms > (self.noise_rms_ema * 1.4).max(0.002);
            if speaking {
                probability >= exit || has_vocal_energy
            } else {
                probability >= enter || (has_vocal_energy && probability >= 0.12)
            }
        } else {
            let quiet_bonus = if self.noise_score < 0.20 && self.snr_db > 8.0 {
                0.08
            } else {
                0.0
            };
            let noise_offset = 0.10 * (self.noise_score - 0.35).max(0.0);
            let music_offset = if ambient.music_active { 0.02 } else { 0.0 };
            let ambient_tag_offset = 0.06 * (ambient.ambient_noise - 0.30).max(0.0);

            let enter = (0.50 - settings.vad_sensitivity_boost
                + noise_offset
                + music_offset
                + ambient_tag_offset
                - quiet_bonus)
                .clamp(0.20, 0.85);
            let exit = (enter - 0.10).max(0.20);
            self.effective_threshold = if speaking { exit } else { enter };

            if speaking {
                probability >= exit
            } else {
                let above_floor = self.noise_score < 0.40 || self.snr_db >= 1.5;
                probability >= enter && above_floor
            }
        }
    }
}

pub struct FinishedUtterance {
    pub epoch: u64,
    pub audio: Vec<f32>,
    pub reply_rx: std_mpsc::Receiver<String>,
    pub is_rolling: bool,
}

#[derive(Default)]
pub struct SegmenterOutput {
    pub finished: Option<FinishedUtterance>,
    pub interim: Option<(u64, Vec<f32>)>,
}

pub struct SpeechSegmenter {
    utterance_audio: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    pub speaking: bool,
    silence_chunks: usize,
    voiced_chunks: usize,
    chunks_since_partial: usize,
    chunks_since_interim: usize,
    epoch: u64,
}

impl SpeechSegmenter {
    pub fn new() -> Self {
        Self {
            utterance_audio: Vec::with_capacity(crate::SAMPLE_RATE as usize * 10),
            pre_roll: VecDeque::with_capacity(PRE_ROLL_CHUNKS),
            speaking: false,
            silence_chunks: 0,
            voiced_chunks: 0,
            chunks_since_partial: 0,
            chunks_since_interim: 0,
            epoch: 0,
        }
    }

    pub fn ingest(
        &mut self,
        partial_tx: &std_mpsc::Sender<PartialMsg>,
        chunk: Vec<f32>,
        is_speech: bool,
        settings: &SessionSettings,
        ambient: AmbientContext,
    ) -> SegmenterOutput {
        let emit_partial = is_speech && self.partial_due();

        if is_speech && !self.speaking {
            self.epoch = self.epoch.saturating_add(1);
            for pre in self.pre_roll.drain(..) {
                self.utterance_audio.extend_from_slice(&pre);
                send_to_partial(partial_tx, &pre, false, self.epoch);
            }
        }

        if is_speech || self.speaking {
            self.utterance_audio.extend_from_slice(&chunk);
            send_to_partial(partial_tx, &chunk, emit_partial, self.epoch);
        } else {
            if self.pre_roll.len() == PRE_ROLL_CHUNKS {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(chunk);
        }

        let noisy_room = ambient.ambient_noise >= 0.35;
        let effective_phrase_timeout = if noisy_room {
            (settings.phrase_timeout_sec * 0.82).max(0.38)
        } else {
            settings.phrase_timeout_sec
        };
        let min_voiced_chunks = if noisy_room {
            NOISY_MIN_VOICED_CHUNKS
        } else {
            MIN_VOICED_CHUNKS
        };

        let max_samples = (settings.max_utterance_sec * crate::SAMPLE_RATE as f32).round() as usize;
        let hard_max_samples = max_samples + crate::SAMPLE_RATE as usize * 2;
        let soft_split_samples = (crate::SAMPLE_RATE as f32 * 1.6) as usize;
        let end_silence_chunks = ((effective_phrase_timeout * crate::SAMPLE_RATE as f32)
            / VAD_CHUNK_SAMPLES as f32)
            .round()
            .max(1.0) as usize;
        let soft_silence_chunks = (end_silence_chunks / 3).max(5);

        if is_speech {
            self.speaking = true;
            self.silence_chunks = 0;
            self.voiced_chunks += 1;
            if self.utterance_audio.len() >= hard_max_samples {
                return SegmenterOutput {
                    finished: Some(self.roll_utterance(partial_tx)),
                    interim: None,
                };
            }
            return SegmenterOutput {
                finished: None,
                interim: self.maybe_interim(),
            };
        }

        if !self.speaking {
            return SegmenterOutput::default();
        }

        self.silence_chunks += 1;

        let past_soft_max = self.utterance_audio.len() >= max_samples && self.silence_chunks >= 2;
        let past_breath_dip = self.utterance_audio.len() >= soft_split_samples
            && self.silence_chunks >= soft_silence_chunks;

        if past_soft_max || past_breath_dip {
            return SegmenterOutput {
                finished: Some(self.roll_utterance(partial_tx)),
                interim: None,
            };
        }

        if self.silence_chunks < end_silence_chunks {
            return SegmenterOutput {
                finished: None,
                interim: self.maybe_interim(),
            };
        }

        self.speaking = false;
        self.silence_chunks = 0;
        self.chunks_since_partial = 0;
        self.chunks_since_interim = 0;
        let voiced = std::mem::take(&mut self.voiced_chunks);
        let mut audio = std::mem::take(&mut self.utterance_audio);
        if voiced < min_voiced_chunks {
            audio.clear();
        }
        let (epoch, reply_rx) = finish_utterance(partial_tx, self.epoch);
        SegmenterOutput {
            finished: Some(FinishedUtterance {
                epoch,
                audio,
                reply_rx,
                is_rolling: false,
            }),
            interim: None,
        }
    }

    fn roll_utterance(&mut self, partial_tx: &std_mpsc::Sender<PartialMsg>) -> FinishedUtterance {
        let finished_epoch = self.epoch;
        self.epoch = self.epoch.saturating_add(1);
        self.silence_chunks = 0;
        self.voiced_chunks = 0;
        self.chunks_since_partial = 0;
        self.chunks_since_interim = 0;

        let audio = std::mem::take(&mut self.utterance_audio);
        let tail_start = audio.len().saturating_sub(ROLLING_OVERLAP_SAMPLES);
        let tail = &audio[tail_start..];
        self.utterance_audio.extend_from_slice(tail);

        let (_, reply_rx) = finish_utterance(partial_tx, finished_epoch);
        send_to_partial(partial_tx, tail, false, self.epoch);
        FinishedUtterance {
            epoch: finished_epoch,
            audio,
            reply_rx,
            is_rolling: true,
        }
    }

    fn maybe_interim(&mut self) -> Option<(u64, Vec<f32>)> {
        self.chunks_since_interim += 1;
        if self.utterance_audio.len() >= MIN_INTERIM_SAMPLES
            && self.chunks_since_interim >= INTERIM_EVERY_CHUNKS
        {
            self.chunks_since_interim = 0;
            Some((self.epoch, self.utterance_audio.clone()))
        } else {
            None
        }
    }

    fn partial_due(&mut self) -> bool {
        self.chunks_since_partial += 1;
        if self.chunks_since_partial >= PARTIAL_EVERY_CHUNKS {
            self.chunks_since_partial = 0;
            true
        } else {
            false
        }
    }
}

fn chunk_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

fn finish_utterance(
    partial_tx: &std_mpsc::Sender<PartialMsg>,
    epoch: u64,
) -> (u64, std_mpsc::Receiver<String>) {
    let (reply_tx, reply_rx) = std_mpsc::channel();
    let _ = partial_tx.send(PartialMsg::Reset(reply_tx));
    (epoch, reply_rx)
}

fn send_to_partial(
    partial_tx: &std_mpsc::Sender<PartialMsg>,
    chunk: &[f32],
    emit: bool,
    epoch: u64,
) {
    let _ = partial_tx.send(PartialMsg::AudioF32(
        chunk.to_vec(),
        emit,
        std::time::Instant::now(),
        epoch,
    ));
}

pub struct SfxWindower {
    ring: VecDeque<f32>,
    samples_since_hop: usize,
    inflight: Arc<AtomicBool>,
    last_label: Arc<Mutex<String>>,
    music: MusicWindower,
    ambient: Arc<SharedAmbient>,
    event_tx: broadcast::Sender<ServerEvent>,
}

impl SfxWindower {
    pub fn new(event_tx: broadcast::Sender<ServerEvent>) -> Self {
        Self {
            ring: VecDeque::with_capacity(SFX_WINDOW_SAMPLES + VAD_CHUNK_SAMPLES),
            samples_since_hop: 0,
            inflight: Arc::new(AtomicBool::new(false)),
            last_label: Arc::new(Mutex::new(String::new())),
            music: MusicWindower::new(event_tx.clone()),
            ambient: Arc::new(SharedAmbient::new()),
            event_tx,
        }
    }

    pub fn ambient_context(&self) -> AmbientContext {
        self.ambient.snapshot()
    }

    pub fn ingest(&mut self, sfx: &Arc<SfxClassifier>, chunk: &[f32]) {
        self.music.feed_audio(chunk);
        self.ring.extend(chunk.iter().copied());
        while self.ring.len() > SFX_WINDOW_SAMPLES {
            self.ring.pop_front();
        }
        self.samples_since_hop += chunk.len();

        if self.ring.len() >= SFX_WINDOW_SAMPLES
            && self.samples_since_hop >= SFX_HOP_SAMPLES
            && !self.inflight.swap(true, Ordering::Relaxed)
        {
            self.samples_since_hop = 0;
            let window: Vec<f32> = self.ring.iter().copied().collect();
            spawn_sfx(
                sfx.clone(),
                window,
                self.inflight.clone(),
                self.last_label.clone(),
                self.music.clone(),
                self.ambient.clone(),
                self.event_tx.clone(),
            );
        }
    }
}

fn spawn_sfx(
    sfx: Arc<SfxClassifier>,
    window: Vec<f32>,
    inflight: Arc<AtomicBool>,
    last_label: Arc<Mutex<String>>,
    music: MusicWindower,
    ambient: Arc<SharedAmbient>,
    event_tx: broadcast::Sender<ServerEvent>,
) {
    tokio::spawn(async move {
        let result = tokio::task::spawn_blocking(move || {
            sfx.analyze(&window, SFX_THRESHOLD, MUSIC_GATE_THRESHOLD)
        })
        .await
        .unwrap_or_default();
        inflight.store(false, Ordering::Relaxed);

        ambient.update(result.is_music, result.ambient_noise);
        music.maybe_recognize(result.is_music);

        if let Some(detection) = result.detection {
            let mut last = last_label.lock().unwrap();
            if *last != detection.label {
                let _ = event_tx.send(ServerEvent::Sound {
                    text: detection.label.clone(),
                    labels: vec![SoundLabel {
                        label: detection.label.clone(),
                        category: detection.category.to_string(),
                        score: detection.score,
                        transient: false,
                    }],
                    speaker: String::new(),
                });
                *last = detection.label;
            }
        }
    });
}

pub fn dedupe_overlap(prev: &str, next: &str) -> String {
    let norm = |w: &str| {
        w.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    };
    let prev_words: Vec<&str> = prev.split_whitespace().collect();
    let next_words: Vec<&str> = next.split_whitespace().collect();
    let max_k = prev_words.len().min(next_words.len()).min(3);

    for k in (1..=max_k).rev() {
        let p_tail = prev_words[prev_words.len() - k..].iter().map(|w| norm(w));
        let n_head = next_words[..k].iter().map(|w| norm(w));
        if p_tail.eq(n_head) {
            return next_words[k..].join(" ");
        }
    }
    next.to_string()
}
