use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

use crate::SAMPLE_RATE;
use crate::context::LastPartial;
use crate::events::ServerEvent;

const BACKLOG_WARN_THRESHOLD: Duration = Duration::from_millis(300);
const BACKLOG_WARN_COOLDOWN: Duration = Duration::from_secs(10);

pub enum PartialMsg {
    AudioF32(Vec<f32>, bool, Instant, u64),
    Reset(std_mpsc::Sender<String>),
}

pub struct ZipformerPaths {
    pub encoder: String,
    pub decoder: String,
    pub joiner: String,
    pub tokens: String,
}

pub fn spawn_partial_worker(
    paths: ZipformerPaths,
    last_partial: LastPartial,
    num_threads: i32,
    event_tx: broadcast::Sender<ServerEvent>,
) -> anyhow::Result<std_mpsc::Sender<PartialMsg>> {
    let (tx, rx) = std_mpsc::channel::<PartialMsg>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<anyhow::Result<()>>();
    std::thread::Builder::new()
        .name("zipformer".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let started = (|| -> anyhow::Result<_> {
                use sherpa_onnx::{
                    OnlineRecognizer, OnlineRecognizerConfig, OnlineTransducerModelConfig,
                };

                let mut config = OnlineRecognizerConfig::default();
                config.model_config.transducer = OnlineTransducerModelConfig {
                    encoder: Some(paths.encoder),
                    decoder: Some(paths.decoder),
                    joiner: Some(paths.joiner),
                };
                config.model_config.tokens = Some(paths.tokens);
                config.model_config.num_threads = num_threads;
                config.model_config.provider = Some("cpu".to_string());
                config.enable_endpoint = false;
                config.decoding_method = Some("greedy_search".to_string());

                let recognizer = OnlineRecognizer::create(&config).ok_or_else(|| {
                    anyhow::anyhow!("failed to create streaming zipformer recognizer")
                })?;
                let threads = if num_threads == 1 {
                    "thread"
                } else {
                    "threads"
                };
                eprintln!("[zipformer] streaming caption model ready ({num_threads} {threads})");
                Ok(recognizer)
            })();

            let recognizer = match started {
                Ok(recognizer) => {
                    let _ = ready_tx.send(Ok(()));
                    recognizer
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(anyhow::anyhow!(err.to_string())));
                    return;
                }
            };
            let stream = recognizer.create_stream();

            let mut last_words: Vec<String> = Vec::new();
            let mut last_backlog_warning = Instant::now() - BACKLOG_WARN_COOLDOWN;

            for msg in rx {
                match msg {
                    PartialMsg::AudioF32(samples, emit, sent_at, epoch) => {
                        let queued_for = sent_at.elapsed();
                        if queued_for >= BACKLOG_WARN_THRESHOLD
                            && last_backlog_warning.elapsed() >= BACKLOG_WARN_COOLDOWN
                        {
                            eprintln!(
                                "\n[zipformer] falling behind real time: chunk queued {:.0}ms",
                                queued_for.as_secs_f64() * 1000.0
                            );
                            last_backlog_warning = Instant::now();
                        }
                        process_zipformer_chunk(
                            &recognizer,
                            &stream,
                            &samples,
                            emit,
                            &mut last_words,
                            &last_partial,
                            epoch,
                            &event_tx,
                        );
                    }
                    PartialMsg::Reset(reply) => {
                        let text = recognizer
                            .get_result(&stream)
                            .map(|r| r.text.trim().to_string())
                            .unwrap_or_default();
                        if !text.is_empty() {
                            last_partial.set(text.clone());
                        }
                        let _ = reply.send(text);
                        recognizer.reset(&stream);
                        last_words.clear();
                    }
                }
            }
        })
        .expect("spawn zipformer thread");

    ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("zipformer worker exited before it was ready"))??;
    Ok(tx)
}

fn process_zipformer_chunk(
    recognizer: &sherpa_onnx::OnlineRecognizer,
    stream: &sherpa_onnx::OnlineStream,
    samples: &[f32],
    emit: bool,
    last_words: &mut Vec<String>,
    last_partial: &LastPartial,
    epoch: u64,
    event_tx: &broadcast::Sender<ServerEvent>,
) {
    stream.accept_waveform(SAMPLE_RATE as i32, samples);
    while recognizer.is_ready(stream) {
        recognizer.decode(stream);
    }
    if emit {
        print_partial_zipformer(
            recognizer,
            stream,
            last_words,
            last_partial,
            epoch,
            event_tx,
        );
    }
}

fn print_partial_zipformer(
    recognizer: &sherpa_onnx::OnlineRecognizer,
    stream: &sherpa_onnx::OnlineStream,
    last_words: &mut Vec<String>,
    last_partial: &LastPartial,
    epoch: u64,
    event_tx: &broadcast::Sender<ServerEvent>,
) {
    let Some(result) = recognizer.get_result(stream) else {
        return;
    };
    let text = result.text.trim().to_string();
    if text.is_empty() {
        return;
    }
    let words: Vec<String> = text.split_whitespace().map(|w| w.to_lowercase()).collect();
    if *last_words == words {
        return;
    }

    let line = words.join(" ");
    let _ = event_tx.send(ServerEvent::Partial {
        epoch,
        text: line.clone(),
        speaker: None,
        language: None,
    });
    last_partial.set(line);
    *last_words = words;
}

pub fn f32_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
        .collect()
}
