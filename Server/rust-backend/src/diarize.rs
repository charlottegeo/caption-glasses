use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use sherpa_onnx::{
    OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig, SpeakerEmbeddingExtractor,
    SpeakerEmbeddingExtractorConfig,
};

use crate::SAMPLE_RATE;

const QUEUE_CAPACITY: usize = 2;
const MIN_DIARIZE_SAMPLES: usize = (SAMPLE_RATE as usize * 17) / 20;
const MIN_FIRST_SPEAKER_SAMPLES: usize = (SAMPLE_RATE as usize * 6) / 5;
const MIN_SEGMENT_EMBED_SAMPLES: usize = (SAMPLE_RATE as usize * 9) / 20;
const STRONG_NEW_SPEAKER_SAMPLES: usize = (SAMPLE_RATE as usize * 37) / 20;
const SOFT_MATCH_THRESHOLD: f32 = 0.24;
const NEW_SPEAKER_CEILING: f32 = 0.26;
const DISJOINT_PAIR_MAX_SIM: f32 = 0.30;
const VERY_DISTINCT_SIM: f32 = 0.16;
const VERY_DISTINCT_MIN_SAMPLES: usize = (SAMPLE_RATE as usize * 37) / 20;
const CENTROID_UPDATE_THRESHOLD: f32 = 0.45;
const CENTROID_EMA_ALPHA: f32 = 0.15;
const PENDING_MATCH_THRESHOLD: f32 = 0.34;
const PENDING_WINDOW: Duration = Duration::from_secs(20);
const SPEAKER_TTL: Duration = Duration::from_secs(600);
const MAX_SPEAKERS: usize = 8;

#[derive(Debug, Clone)]
pub struct SpeakerSpan {
    pub start_sec: f32,
    pub end_sec: f32,
    pub speaker: String,
}

enum DiarizeMsg {
    Label {
        audio: Vec<f32>,
        reset_after_sec: f32,
        reply: oneshot::Sender<Vec<SpeakerSpan>>,
    },
    Reset,
}

#[derive(Clone)]
pub struct DiarizerHandle {
    tx: mpsc::Sender<DiarizeMsg>,
}

impl DiarizerHandle {
    pub fn spawn(
        seg_dir: &str,
        embedding_model_path: &str,
        num_threads: i32,
        match_threshold: f32,
        debug: bool,
    ) -> anyhow::Result<Self> {
        let (tx, mut rx) = mpsc::channel::<DiarizeMsg>(QUEUE_CAPACITY);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();
        let seg_dir = seg_dir.to_string();
        let embedding_model_path = embedding_model_path.to_string();

        std::thread::Builder::new()
            .name("diarize".into())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let loaded = load_models(&seg_dir, &embedding_model_path, num_threads);
                let (diarizer, extractor) = match loaded {
                    Ok(pair) => {
                        let _ = ready_tx.send(Ok(()));
                        pair
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };

                let mut tracker = SpeakerTracker::new(match_threshold, debug);

                while let Some(msg) = rx.blocking_recv() {
                    match msg {
                        DiarizeMsg::Reset => tracker.reset(),
                        DiarizeMsg::Label {
                            audio,
                            reset_after_sec,
                            reply,
                        } => {
                            let spans = tracker.label_utterance(
                                &diarizer,
                                &extractor,
                                &audio,
                                reset_after_sec,
                            );
                            let _ = reply.send(spans);
                        }
                    }
                }
            })?;

        ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("diarizer worker exited before it was ready"))??;

        Ok(Self { tx })
    }

    pub fn try_label(
        &self,
        audio: &[f32],
        reset_after_sec: f32,
    ) -> Option<oneshot::Receiver<Vec<SpeakerSpan>>> {
        if audio.len() < MIN_DIARIZE_SAMPLES {
            return None;
        }
        let permit = self.tx.try_reserve().ok()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        permit.send(DiarizeMsg::Label {
            audio: audio.to_vec(),
            reset_after_sec,
            reply: reply_tx,
        });
        Some(reply_rx)
    }

    #[allow(dead_code)]
    pub fn reset(&self) {
        let _ = self.tx.try_send(DiarizeMsg::Reset);
    }
}

fn load_models(
    seg_dir: &str,
    embedding_model_path: &str,
    num_threads: i32,
) -> anyhow::Result<(OfflineSpeakerDiarization, SpeakerEmbeddingExtractor)> {
    let pyannote_path = first_existing(seg_dir, &["model.int8.onnx", "model.onnx"]);
    if !Path::new(&pyannote_path).exists() {
        anyhow::bail!("pyannote segmentation model missing: {pyannote_path}");
    }

    let mut sd_config = OfflineSpeakerDiarizationConfig::default();
    sd_config.segmentation.pyannote.model = Some(pyannote_path.clone());
    sd_config.segmentation.num_threads = num_threads;
    sd_config.segmentation.provider = Some("cpu".to_string());
    sd_config.embedding.model = Some(embedding_model_path.to_string());
    sd_config.embedding.num_threads = num_threads;
    sd_config.embedding.provider = Some("cpu".to_string());
    sd_config.clustering.num_clusters = -1;
    sd_config.clustering.threshold = 0.35;
    sd_config.min_duration_on = 0.30;
    sd_config.min_duration_off = 0.05;

    let sd = OfflineSpeakerDiarization::create(&sd_config)
        .ok_or_else(|| anyhow::anyhow!("failed to create OfflineSpeakerDiarization"))?;

    let emb_config = SpeakerEmbeddingExtractorConfig {
        model: Some(embedding_model_path.to_string()),
        num_threads,
        debug: false,
        provider: Some("cpu".to_string()),
    };
    let extractor = SpeakerEmbeddingExtractor::create(&emb_config)
        .ok_or_else(|| anyhow::anyhow!("failed to create SpeakerEmbeddingExtractor"))?;

    eprintln!(
        "[diarize] pyannote={pyannote_path} + {} (dim={}, {num_threads} thread)",
        embedding_model_path,
        extractor.dim()
    );
    Ok((sd, extractor))
}

struct SpeakerCluster {
    id: String,
    centroid: Vec<f32>,
    last_seen: Instant,
}

struct SpeakerTracker {
    match_threshold: f32,
    debug: bool,
    clusters: Vec<SpeakerCluster>,
    pending: Option<(Vec<f32>, Instant)>,
    last_speech: Option<Instant>,
    next_id: usize,
}

impl SpeakerTracker {
    fn new(match_threshold: f32, debug: bool) -> Self {
        Self {
            match_threshold,
            debug,
            clusters: Vec::new(),
            pending: None,
            last_speech: None,
            next_id: 1,
        }
    }

    fn reset(&mut self) {
        self.clusters.clear();
        self.pending = None;
        self.last_speech = None;
        self.next_id = 1;
    }

    fn label_utterance(
        &mut self,
        diarizer: &OfflineSpeakerDiarization,
        extractor: &SpeakerEmbeddingExtractor,
        audio: &[f32],
        reset_after_sec: f32,
    ) -> Vec<SpeakerSpan> {
        let now = Instant::now();
        if let Some(prev) = self.last_speech {
            if now.duration_since(prev).as_secs_f32() >= reset_after_sec {
                self.reset();
            }
        }
        self.last_speech = Some(now);
        self.prune_stale(now);

        let segments = diarizer
            .process(audio)
            .map(|r| r.sort_by_start_time())
            .unwrap_or_default();

        if segments.is_empty() {
            return self.fallback_whole_clip(extractor, audio, now);
        }
        let mut local_audio: BTreeMap<i32, Vec<f32>> = BTreeMap::new();
        for seg in &segments {
            let start = ((seg.start.max(0.0)) * SAMPLE_RATE as f32) as usize;
            let end = ((seg.end.max(0.0)) * SAMPLE_RATE as f32) as usize;
            let start = start.min(audio.len());
            let end = end.min(audio.len());
            if end > start {
                local_audio
                    .entry(seg.speaker)
                    .or_default()
                    .extend_from_slice(&audio[start..end]);
            }
        }

        let mut candidates: Vec<(i32, usize, Vec<f32>)> = Vec::new();
        for (local_id, slice) in local_audio {
            if slice.len() < MIN_SEGMENT_EMBED_SAMPLES {
                continue;
            }
            if let Some(emb) = compute_embedding(extractor, &slice) {
                candidates.push((local_id, slice.len(), emb));
            }
        }
        candidates.sort_by(|a, b| {
            let sim_a = best_cluster_match(&self.clusters, &a.2)
                .map(|(_, s)| s)
                .unwrap_or(0.0);
            let sim_b = best_cluster_match(&self.clusters, &b.2)
                .map(|(_, s)| s)
                .unwrap_or(0.0);
            sim_b.total_cmp(&sim_a).then_with(|| b.1.cmp(&a.1))
        });

        let mut claimed_in_utterance: Vec<(String, Vec<f32>)> = Vec::new();
        let mut local_to_global: HashMap<i32, String> = HashMap::new();
        for (local_id, clip_len, emb) in candidates {
            if let Some(global_id) =
                self.assign_embedding_disjoint(emb.clone(), clip_len, now, &claimed_in_utterance)
            {
                claimed_in_utterance.push((global_id.clone(), emb));
                local_to_global.insert(local_id, global_id);
            }
        }

        if local_to_global.is_empty() {
            return self.fallback_whole_clip(extractor, audio, now);
        }

        let mut spans: Vec<SpeakerSpan> = Vec::new();
        for seg in segments {
            let Some(speaker) = local_to_global.get(&seg.speaker).cloned() else {
                continue;
            };
            if let Some(last) = spans.last_mut() {
                if last.speaker == speaker {
                    last.end_sec = last.end_sec.max(seg.end);
                    continue;
                }
            }
            spans.push(SpeakerSpan {
                start_sec: seg.start,
                end_sec: seg.end,
                speaker,
            });
        }
        spans
    }

    fn fallback_whole_clip(
        &mut self,
        extractor: &SpeakerEmbeddingExtractor,
        audio: &[f32],
        now: Instant,
    ) -> Vec<SpeakerSpan> {
        let Some(emb) = compute_embedding(extractor, audio) else {
            return Vec::new();
        };
        let Some(speaker) = self.assign_embedding(emb, audio.len(), now) else {
            return Vec::new();
        };
        vec![SpeakerSpan {
            start_sec: 0.0,
            end_sec: audio.len() as f32 / SAMPLE_RATE as f32,
            speaker,
        }]
    }

    fn prune_stale(&mut self, now: Instant) {
        self.clusters
            .retain(|c| now.duration_since(c.last_seen) <= SPEAKER_TTL);
        if let Some((_, ts)) = self.pending {
            if now.duration_since(ts) > PENDING_WINDOW {
                self.pending = None;
            }
        }
    }

    fn assign_embedding(&mut self, emb: Vec<f32>, clip_len: usize, now: Instant) -> Option<String> {
        self.assign_embedding_disjoint(emb, clip_len, now, &[])
    }

    fn assign_embedding_disjoint(
        &mut self,
        emb: Vec<f32>,
        clip_len: usize,
        now: Instant,
        claimed_in_utterance: &[(String, Vec<f32>)],
    ) -> Option<String> {
        if self.clusters.is_empty() {
            if clip_len < MIN_FIRST_SPEAKER_SAMPLES {
                return None;
            }
            return Some(self.mint_speaker(emb, now));
        }

        let (best_idx, best_sim) = best_cluster_match(&self.clusters, &emb)?;
        let pending_sim = self
            .pending
            .as_ref()
            .map(|(cand, _)| cosine_similarity(cand, &emb));
        if self.debug {
            crate::display::log_stderr(&format!(
                "[diarize] best={} sim={best_sim:.3} pending_sim={pending_sim:?} len={:.2}s",
                self.clusters[best_idx].id,
                clip_len as f32 / SAMPLE_RATE as f32
            ));
        }

        let claimed_conflict = claimed_in_utterance.iter().any(|(id, prev_emb)| {
            *id == self.clusters[best_idx].id
                && cosine_similarity(prev_emb, &emb) < DISJOINT_PAIR_MAX_SIM
        });

        if best_sim >= self.match_threshold && !claimed_conflict {
            let cluster = &mut self.clusters[best_idx];
            cluster.last_seen = now;
            if best_sim >= CENTROID_UPDATE_THRESHOLD {
                blend_normalized(&mut cluster.centroid, &emb, CENTROID_EMA_ALPHA);
            }
            self.pending = None;
            return Some(cluster.id.clone());
        }

        let confirmed_by_pending = self.pending.as_ref().is_some_and(|(cand, ts)| {
            *ts < now && cosine_similarity(cand, &emb) >= PENDING_MATCH_THRESHOLD
        });
        let clearly_distinct =
            best_sim < VERY_DISTINCT_SIM && clip_len >= VERY_DISTINCT_MIN_SAMPLES;

        if (best_sim < NEW_SPEAKER_CEILING || claimed_conflict)
            && (clip_len >= STRONG_NEW_SPEAKER_SAMPLES || clearly_distinct || confirmed_by_pending)
        {
            self.pending = None;
            return Some(self.mint_speaker(emb, now));
        }

        if best_sim >= SOFT_MATCH_THRESHOLD && !claimed_conflict {
            self.clusters[best_idx].last_seen = now;
            return Some(self.clusters[best_idx].id.clone());
        }

        self.pending = Some((emb, now));
        None
    }

    fn mint_speaker(&mut self, centroid: Vec<f32>, now: Instant) -> String {
        if self.clusters.len() >= MAX_SPEAKERS {
            if let Some((oldest_idx, _)) = self
                .clusters
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.last_seen)
            {
                self.clusters.swap_remove(oldest_idx);
            }
        }
        let id = format!("SPEAKER_{:02}", self.next_id);
        self.next_id += 1;
        self.clusters.push(SpeakerCluster {
            id: id.clone(),
            centroid,
            last_seen: now,
        });
        id
    }
}

fn compute_embedding(extractor: &SpeakerEmbeddingExtractor, audio: &[f32]) -> Option<Vec<f32>> {
    let stream = extractor.create_stream()?;
    stream.accept_waveform(SAMPLE_RATE as i32, audio);
    if !extractor.is_ready(&stream) {
        return None;
    }
    let mut emb = extractor.compute(&stream)?;
    normalize_l2(&mut emb);
    Some(emb)
}

fn best_cluster_match(clusters: &[SpeakerCluster], emb: &[f32]) -> Option<(usize, f32)> {
    clusters
        .iter()
        .enumerate()
        .map(|(idx, c)| (idx, cosine_similarity(&c.centroid, emb)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

fn normalize_l2(vec: &mut [f32]) {
    let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in vec {
            *x /= norm;
        }
    }
}

fn blend_normalized(dst: &mut [f32], src: &[f32], alpha: f32) {
    let keep = 1.0 - alpha;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = keep * *d + alpha * s;
    }
    normalize_l2(dst);
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn first_existing(dir: &str, names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("{dir}/{name}"))
        .find(|p| Path::new(p).exists())
        .unwrap_or_else(|| format!("{dir}/{}", names[0]))
}
