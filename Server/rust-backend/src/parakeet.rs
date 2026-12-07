use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::SAMPLE_RATE;

const QUEUE_CAPACITY: usize = 4;
const MIN_UTTERANCE_SAMPLES: usize = SAMPLE_RATE as usize / 2;
const BACKLOG_WARN_THRESHOLD: Duration = Duration::from_millis(1500);

pub struct ParakeetPaths {
    pub encoder: String,
    pub decoder: String,
    pub joiner: String,
    pub tokens: String,
}

impl ParakeetPaths {
    pub fn from_dir(dir: &str) -> Self {
        Self {
            encoder: first_existing(dir, &["encoder.int8.onnx", "encoder.onnx"]),
            decoder: first_existing(dir, &["decoder.int8.onnx", "decoder.onnx"]),
            joiner: first_existing(dir, &["joiner.int8.onnx", "joiner.onnx"]),
            tokens: format!("{dir}/tokens.txt"),
        }
    }
}

#[derive(Default)]
pub struct ParakeetResult {
    pub text: String,
    pub tokens: Vec<String>,
    pub timestamps: Vec<f32>,
}

struct ParakeetJob {
    audio: Vec<f32>,
    queued_at: Instant,
    reply: oneshot::Sender<ParakeetResult>,
}

#[derive(Clone)]
pub struct ParakeetHandle {
    tx: mpsc::Sender<ParakeetJob>,
}

impl ParakeetHandle {
    pub fn spawn(paths: ParakeetPaths, num_threads: i32) -> anyhow::Result<Self> {
        let (tx, mut rx) = mpsc::channel::<ParakeetJob>(QUEUE_CAPACITY);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();

        std::thread::Builder::new()
            .name("parakeet".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                let loaded = load_recognizer(paths, num_threads);
                let recognizer = match loaded {
                    Ok(r) => {
                        let _ = ready_tx.send(Ok(()));
                        r
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };

                while let Some(job) = rx.blocking_recv() {
                    let wait = job.queued_at.elapsed();
                    if wait >= BACKLOG_WARN_THRESHOLD {
                        eprintln!(
                            "\n[parakeet] falling behind real time: queued {:.0}ms",
                            wait.as_secs_f64() * 1000.0
                        );
                    }

                    let stream = recognizer.create_stream();
                    stream.accept_waveform(SAMPLE_RATE as i32, &job.audio);
                    recognizer.decode(&stream);

                    let result = stream
                        .get_result()
                        .map(|r| ParakeetResult {
                            text: r.text.trim().to_string(),
                            tokens: r.tokens,
                            timestamps: r.timestamps.unwrap_or_default(),
                        })
                        .unwrap_or_default();
                    let _ = job.reply.send(result);
                }
            })?;

        ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("Parakeet worker exited before it was ready"))??;

        Ok(Self { tx })
    }

    pub async fn transcribe(&self, audio: Vec<f32>) -> ParakeetResult {
        let Some((job, reply_rx)) = build_job(audio) else {
            return ParakeetResult::default();
        };
        if self.tx.send(job).await.is_err() {
            return ParakeetResult::default();
        }
        reply_rx.await.unwrap_or_default()
    }
    pub fn try_transcribe(&self, audio: Vec<f32>) -> Option<oneshot::Receiver<ParakeetResult>> {
        let (job, reply_rx) = build_job(audio)?;
        self.tx.try_send(job).ok().map(|()| reply_rx)
    }
}

fn build_job(audio: Vec<f32>) -> Option<(ParakeetJob, oneshot::Receiver<ParakeetResult>)> {
    if audio.len() < MIN_UTTERANCE_SAMPLES {
        return None;
    }
    let (reply_tx, reply_rx) = oneshot::channel();
    let job = ParakeetJob {
        audio,
        queued_at: Instant::now(),
        reply: reply_tx,
    };
    Some((job, reply_rx))
}

fn load_recognizer(
    paths: ParakeetPaths,
    num_threads: i32,
) -> anyhow::Result<sherpa_onnx::OfflineRecognizer> {
    use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig};

    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(paths.encoder),
        decoder: Some(paths.decoder),
        joiner: Some(paths.joiner),
    };
    config.model_config.tokens = Some(paths.tokens);
    config.model_config.num_threads = num_threads;
    config.model_config.provider = Some("cpu".to_string());
    config.model_config.model_type = Some("nemo_transducer".to_string());

    let recognizer = OfflineRecognizer::create(&config)
        .ok_or_else(|| anyhow::anyhow!("Failed to create Parakeet OfflineRecognizer"))?;
    eprintln!("[parakeet] TDT v3 model ready ({num_threads} threads)");
    Ok(recognizer)
}

fn first_existing(dir: &str, names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("{dir}/{name}"))
        .find(|p| Path::new(p).exists())
        .unwrap_or_else(|| format!("{dir}/{}", names[0]))
}
