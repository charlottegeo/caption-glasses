mod audio;
mod config;
mod context;
mod diarize;
mod display;
mod events;
mod models;
mod music;
mod parakeet;
mod partial;
mod pipeline;
mod sfx;

use audio::VadChunk;
use context::LastPartial;
use diarize::{DiarizerHandle, SpeakerSpan};
use parakeet::{ParakeetHandle, ParakeetPaths};
use pipeline::{
    AcousticsTracker, FinishedUtterance, SegmenterOutput, SfxWindower, SpeechSegmenter,
};
use sfx::SfxClassifier;
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;

const SAMPLE_RATE: u32 = 16_000;

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    let cfg = config::AppConfig::load()?;
    let (event_tx, _) = broadcast::channel::<events::ServerEvent>(128);
    display::spawn_terminal_display(event_tx.subscribe());

    let last_partial = LastPartial::new();
    let (partial_tx, parakeet, sfx, diarizer) =
        load_models(last_partial.clone(), &cfg, event_tx.clone()).await?;

    let mut vad_stream = audio::spawn_vad_stream(cfg.audio_source.clone())?;
    let mut acoustics = AcousticsTracker::new();
    let mut segmenter = SpeechSegmenter::new();
    let mut sfx_windower = SfxWindower::new(event_tx.clone());
    let settings = cfg.default_session.clone();
    let prev_rolling_final: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let mut chunk_counter: u64 = 0;

    while let Some(VadChunk {
        samples: chunk,
        probability,
    }) = vad_stream.recv().await
    {
        chunk_counter += 1;
        let ambient = sfx_windower.ambient_context();
        let is_speech =
            acoustics.update(&chunk, probability, segmenter.speaking, &settings, ambient);
        sfx_windower.ingest(&sfx, &chunk);

        if settings.telemetry_enabled && chunk_counter % 4 == 0 {
            let _ = event_tx.send(events::ServerEvent::Telemetry {
                speech_prob: probability,
                input_rms: acoustics.last_rms,
                noise_score: acoustics.noise_score,
                vad_threshold: acoustics.effective_threshold,
                capturing: is_speech,
                content_mode: settings.content_mode.clone(),
            });
        }

        let SegmenterOutput { finished, interim } =
            segmenter.ingest(&partial_tx, chunk, is_speech, &settings, ambient);

        if let Some((epoch, interim_audio)) = interim {
            if let Some(reply_rx) = parakeet.try_transcribe(interim_audio) {
                let event_tx = event_tx.clone();
                let prev_rolling_final = prev_rolling_final.clone();
                let last_partial = last_partial.clone();
                tokio::spawn(async move {
                    let raw = reply_rx.await.unwrap_or_default();
                    let text = strip_rolling_prefix(&prev_rolling_final, raw.text.trim());
                    if !text.is_empty() {
                        last_partial.set(text.clone());
                        let _ = event_tx.send(events::ServerEvent::Partial {
                            epoch,
                            text,
                            speaker: None,
                            language: None,
                        });
                    }
                });
            }
        }

        if let Some(FinishedUtterance {
            epoch,
            audio,
            reply_rx,
            is_rolling,
        }) = finished
        {
            let parakeet = parakeet.clone();
            let event_tx = event_tx.clone();
            let last_partial = last_partial.clone();
            let prev_rolling_final = prev_rolling_final.clone();
            let diarizer = diarizer.clone();
            let speaker_reset_sec = settings.speaker_reset_sec;

            tokio::spawn(async move {
                let _ = tokio::task::spawn_blocking(move || reply_rx.recv()).await;
                last_partial.clear();

                let diarize_audio = if diarizer.is_some() {
                    Some(audio.clone())
                } else {
                    None
                };

                let parakeet_res = parakeet.transcribe(audio).await;
                let (prev_overlap, text) =
                    update_rolling_final(&prev_rolling_final, &parakeet_res.text, is_rolling);

                if text.is_empty() {
                    let _ = event_tx.send(events::ServerEvent::Partial {
                        epoch,
                        text: String::new(),
                        speaker: None,
                        language: None,
                    });
                    return;
                }

                let initial_speaker = if diarizer.is_some() {
                    Some(String::new())
                } else {
                    None
                };
                let _ = event_tx.send(events::ServerEvent::Final {
                    epoch,
                    text: text.clone(),
                    speaker: initial_speaker,
                    language: None,
                    revise: false,
                });

                if let Some(diarizer) = diarizer {
                    let mut spans = Vec::new();
                    if let Some(audio) = diarize_audio {
                        if let Some(rx) = diarizer.try_label(&audio, speaker_reset_sec) {
                            if let Ok(resolved) = rx.await {
                                spans = resolved;
                            }
                        }
                    }

                    if spans.is_empty() {
                        let _ = event_tx.send(events::ServerEvent::Final {
                            epoch,
                            text,
                            speaker: None,
                            language: None,
                            revise: true,
                        });
                        return;
                    }

                    let turns = align_tokens_to_spans(
                        &parakeet_res.tokens,
                        &parakeet_res.timestamps,
                        &spans,
                    );

                    if turns.len() > 1 {
                        let mut emitted_first = false;
                        for (spk, raw_turn) in turns {
                            let turn_text = if !emitted_first {
                                match prev_overlap.as_deref() {
                                    Some(p) => pipeline::dedupe_overlap(p, &raw_turn),
                                    None => raw_turn,
                                }
                            } else {
                                raw_turn
                            };
                            if turn_text.is_empty() {
                                continue;
                            }
                            let revise = !emitted_first;
                            emitted_first = true;
                            let _ = event_tx.send(events::ServerEvent::Final {
                                epoch,
                                text: turn_text,
                                speaker: Some(spk),
                                language: None,
                                revise,
                            });
                        }
                        if !emitted_first {
                            let _ = event_tx.send(events::ServerEvent::Final {
                                epoch,
                                text,
                                speaker: None,
                                language: None,
                                revise: true,
                            });
                        }
                    } else if let Some(resolved) = turns
                        .into_iter()
                        .next()
                        .map(|(s, _)| s)
                        .or_else(|| spans.last().map(|s| s.speaker.clone()))
                    {
                        let _ = event_tx.send(events::ServerEvent::Final {
                            epoch,
                            text,
                            speaker: Some(resolved),
                            language: None,
                            revise: true,
                        });
                    }
                }
            });
        }
    }

    Ok(())
}

fn strip_rolling_prefix(prev_rolling_final: &Mutex<Option<String>>, text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let prev = prev_rolling_final.lock().unwrap();
    match prev.as_deref() {
        Some(p) => pipeline::dedupe_overlap(p, text),
        None => text.to_string(),
    }
}

fn update_rolling_final(
    prev_rolling_final: &Mutex<Option<String>>,
    raw_text: &str,
    is_rolling: bool,
) -> (Option<String>, String) {
    let trimmed = raw_text.trim();
    let mut prev = prev_rolling_final.lock().unwrap();
    let prev_before = prev.clone();
    let deduped = match prev_before.as_deref() {
        Some(p) if !trimmed.is_empty() => pipeline::dedupe_overlap(p, trimmed),
        _ => trimmed.to_string(),
    };
    if is_rolling {
        if !deduped.is_empty() {
            *prev = Some(deduped.clone());
        }
    } else {
        *prev = None;
    }
    (prev_before, deduped)
}

fn align_tokens_to_spans(
    tokens: &[String],
    timestamps: &[f32],
    spans: &[SpeakerSpan],
) -> Vec<(String, String)> {
    if spans.len() <= 1 || tokens.is_empty() || tokens.len() != timestamps.len() {
        return Vec::new();
    }

    let mut words: Vec<(f32, String)> = Vec::new();
    for (tok, &t) in tokens.iter().zip(timestamps.iter()) {
        let starts_word = tok.starts_with(' ') || tok.starts_with('▁');
        if starts_word || words.is_empty() {
            words.push((t, tok.clone()));
        } else if let Some((_, buf)) = words.last_mut() {
            buf.push_str(tok);
        }
    }

    let mut groups: Vec<(String, String)> = Vec::new();
    for (t, word) in words {
        let Some(span) = nearest_span(spans, t) else {
            continue;
        };
        if let Some((last_spk, buf)) = groups.last_mut() {
            if *last_spk == span.speaker {
                buf.push_str(&word);
                continue;
            }
        }
        groups.push((span.speaker.clone(), word));
    }

    let mut turns: Vec<(String, String)> = groups
        .into_iter()
        .map(|(spk, raw)| (spk, raw.replace('▁', " ").trim().to_string()))
        .filter(|(_, text)| !text.is_empty())
        .collect();

    let mut i = 1;
    while i + 1 < turns.len() {
        let same_neighbors = turns[i - 1].0 == turns[i + 1].0;
        let short_middle = turns[i].1.split_whitespace().count() <= 3;
        if same_neighbors && short_middle {
            let mid = turns.remove(i).1;
            let tail = turns.remove(i).1;
            turns[i - 1].1 = format!("{} {} {}", turns[i - 1].1, mid, tail);
        } else {
            i += 1;
        }
    }

    if turns.len() >= 2 && turns[0].1.split_whitespace().count() <= 2 && !ends_sentence(&turns[0].1)
    {
        let head = turns.remove(0).1;
        turns[0].1 = format!("{head} {}", turns[0].1);
    }
    while turns.len() >= 2 {
        let last = turns.len() - 1;
        if turns[last].1.split_whitespace().count() <= 2 && !ends_sentence(&turns[last - 1].1) {
            let tail = turns.pop().unwrap().1;
            turns[last - 1].1 = format!("{} {tail}", turns[last - 1].1);
        } else {
            break;
        }
    }

    let mut j = 0;
    while j + 1 < turns.len() {
        if let Some((clean_head, spillover)) = split_trailing_spillover(&turns[j].1) {
            turns[j].1 = clean_head;
            turns[j + 1].1 = format!("{spillover} {}", turns[j + 1].1);
        }
        j += 1;
    }

    let mut merged: Vec<(String, String)> = Vec::with_capacity(turns.len());
    for (spk, txt) in turns {
        if let Some((last_spk, last_txt)) = merged.last_mut() {
            if *last_spk == spk {
                last_txt.push(' ');
                last_txt.push_str(&txt);
                continue;
            }
        }
        merged.push((spk, txt));
    }
    merged
}

fn ends_sentence(text: &str) -> bool {
    let trimmed = text.trim_end();
    trimmed.ends_with('.') || trimmed.ends_with('?') || trimmed.ends_with('!')
}

fn split_trailing_spillover(text: &str) -> Option<(String, String)> {
    let idx = text
        .match_indices(". ")
        .chain(text.match_indices("? "))
        .chain(text.match_indices("! "))
        .map(|(i, _)| i + 1)
        .max()?;
    let head = text[..idx].trim_end();
    let tail = text[idx..].trim();
    if head.is_empty() || tail.is_empty() || ends_sentence(tail) {
        return None;
    }
    if tail.split_whitespace().count() <= 2 {
        Some((head.to_string(), tail.to_string()))
    } else {
        None
    }
}

fn nearest_span(spans: &[SpeakerSpan], t: f32) -> Option<&SpeakerSpan> {
    spans
        .iter()
        .filter(|s| t >= s.start_sec && t <= s.end_sec)
        .min_by(|a, b| {
            let mid_a = (a.start_sec + a.end_sec) * 0.5;
            let mid_b = (b.start_sec + b.end_sec) * 0.5;
            (t - mid_a).abs().total_cmp(&(t - mid_b).abs())
        })
        .or_else(|| {
            spans.iter().min_by(|a, b| {
                let da = (t - a.start_sec).abs().min((t - a.end_sec).abs());
                let db = (t - b.start_sec).abs().min((t - b.end_sec).abs());
                da.total_cmp(&db)
            })
        })
}

async fn load_models(
    last_partial: LastPartial,
    config: &config::AppConfig,
    event_tx: broadcast::Sender<events::ServerEvent>,
) -> anyhow::Result<(
    std::sync::mpsc::Sender<partial::PartialMsg>,
    ParakeetHandle,
    Arc<SfxClassifier>,
    Option<DiarizerHandle>,
)> {
    let config = config.clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        std::thread::scope(|s| {
            let zipformer_handle = s.spawn(|| {
                let zipformer_dir = &config.zipformer_dir;
                models::check_for_model_archive(zipformer_dir)?;
                let zipformer_paths = partial::ZipformerPaths {
                    encoder: first_existing(
                        zipformer_dir,
                        &[
                            "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                            "encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
                            "encoder-epoch-99-avg-1.int8.onnx",
                            "encoder-epoch-99-avg-1.onnx",
                        ],
                    ),
                    decoder: first_existing(
                        zipformer_dir,
                        &[
                            "decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
                            "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                            "decoder-epoch-99-avg-1.onnx",
                            "decoder-epoch-99-avg-1.int8.onnx",
                        ],
                    ),
                    joiner: first_existing(
                        zipformer_dir,
                        &[
                            "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                            "joiner-epoch-99-avg-1-chunk-16-left-128.onnx",
                            "joiner-epoch-99-avg-1.int8.onnx",
                            "joiner-epoch-99-avg-1.onnx",
                        ],
                    ),
                    tokens: format!("{zipformer_dir}/tokens.txt"),
                };
                eprintln!("[zipformer] model dir {zipformer_dir}");
                partial::spawn_partial_worker(
                    zipformer_paths,
                    last_partial,
                    config.zipformer_threads,
                    event_tx,
                )
            });

            let parakeet_handle = s.spawn(|| {
                models::check_for_model_archive(&config.parakeet_dir)?;
                ParakeetHandle::spawn(
                    ParakeetPaths::from_dir(&config.parakeet_dir),
                    config.parakeet_threads,
                )
            });

            let sfx_handle = s.spawn(|| {
                models::check_for_model_archive(&config.sfx_model_dir)?;
                Ok::<_, anyhow::Error>(Arc::new(SfxClassifier::load(
                    &config.sfx_model_dir,
                    config.sfx_threads,
                    config.sfx_categories_path.as_deref(),
                    &config.sfx_ignore_labels,
                )?))
            });

            let diarize_handle = s.spawn(|| {
                if !config.diarize_enabled {
                    return Ok::<_, anyhow::Error>(None);
                }
                std::thread::scope(|ds| {
                    let seg =
                        ds.spawn(|| models::check_for_model_archive(&config.pyannote_seg_dir));
                    let emb = ds.spawn(|| models::check_for_model(&config.speaker_model_path));
                    seg.join()
                        .map_err(|_| anyhow::anyhow!("pyannote download thread panicked"))??;
                    emb.join()
                        .map_err(|_| anyhow::anyhow!("3dspeaker download thread panicked"))??;
                    Ok::<_, anyhow::Error>(())
                })?;
                Ok(Some(DiarizerHandle::spawn(
                    &config.pyannote_seg_dir,
                    &config.speaker_model_path,
                    config.diarize_threads,
                    config.diarize_match_threshold,
                    config.diarize_debug,
                )?))
            });

            let partial_tx = zipformer_handle
                .join()
                .map_err(|_| anyhow::anyhow!("zipformer loader thread panicked"))??;
            let parakeet = parakeet_handle
                .join()
                .map_err(|_| anyhow::anyhow!("parakeet loader thread panicked"))??;
            let sfx = sfx_handle
                .join()
                .map_err(|_| anyhow::anyhow!("sfx loader thread panicked"))??;
            let diarizer = diarize_handle
                .join()
                .map_err(|_| anyhow::anyhow!("diarizer loader thread panicked"))??;

            Ok((partial_tx, parakeet, sfx, diarizer))
        })
    })
    .await?
}

fn first_existing(dir: &str, names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("{dir}/{name}"))
        .find(|path| std::path::Path::new(path).exists())
        .unwrap_or_else(|| format!("{dir}/{}", names[0]))
}
