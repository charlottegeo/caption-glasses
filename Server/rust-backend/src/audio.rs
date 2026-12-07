use audioadapter_buffers::direct::{InterleavedSlice, SequentialSliceOfVecs};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use std::sync::mpsc as std_mpsc;
use tokio::sync::mpsc as tokio_mpsc;
use voice_activity_detector::VoiceActivityDetector;

use crate::SAMPLE_RATE;
use crate::config::AudioSourceType;

const VAD_CHUNK_SAMPLES: usize = 512;

pub struct VadChunk {
    pub samples: Vec<f32>,
    pub probability: f32,
}

pub fn spawn_vad_stream(
    source: AudioSourceType,
) -> anyhow::Result<tokio_mpsc::UnboundedReceiver<VadChunk>> {
    match source {
        AudioSourceType::Mic => spawn_mic_vad_stream(),
        AudioSourceType::System => spawn_system_loopback_vad_stream(),
        AudioSourceType::WebSocket | AudioSourceType::File(_) => {
            anyhow::bail!("AUDIO_SOURCE={source:?} is not supported yet")
        }
    }
}

pub fn spawn_mic_vad_stream() -> anyhow::Result<tokio_mpsc::UnboundedReceiver<VadChunk>> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow::anyhow!("no default input device"))?;
    let config = device.default_input_config()?;
    let sample_format = config.sample_format();
    let channels = config.channels() as usize;
    let native_rate = config.sample_rate().0;
    let stream_config: cpal::StreamConfig = config.into();
    eprintln!(
        "[mic] device={:?} format={sample_format:?} channels={channels} native_rate={native_rate}",
        device.name().unwrap_or_else(|_| "<unknown>".into()),
    );

    let (raw_tx, raw_rx) = std_mpsc::channel::<Vec<f32>>();
    let err_fn = |err| eprintln!("[mic] stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _| {
                let _ = raw_tx.send(downmix(data, channels));
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &stream_config,
            move |data: &[i16], _| {
                let samples: Vec<f32> = data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                let _ = raw_tx.send(downmix(&samples, channels));
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            &stream_config,
            move |data: &[u16], _| {
                let samples: Vec<f32> = data
                    .iter()
                    .map(|&s| (s as f32 - 32768.0) / 32768.0)
                    .collect();
                let _ = raw_tx.send(downmix(&samples, channels));
            },
            err_fn,
            None,
        )?,
        other => anyhow::bail!("unsupported mic sample format: {other:?}"),
    };
    stream.play()?;
    std::mem::forget(stream);

    Ok(spawn_vad_worker(raw_rx, native_rate))
}

#[cfg(windows)]
pub fn spawn_system_loopback_vad_stream() -> anyhow::Result<tokio_mpsc::UnboundedReceiver<VadChunk>>
{
    use std::collections::VecDeque;
    use std::time::Duration;
    use wasapi::*;

    let (raw_tx, raw_rx) = std_mpsc::channel::<Vec<f32>>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<anyhow::Result<(u32, u16, String)>>();

    std::thread::Builder::new()
        .name("wasapi-loopback".into())
        .spawn(move || {
            let result = (|| -> anyhow::Result<()> {
                initialize_mta()
                    .ok()
                    .map_err(|e| anyhow::anyhow!("COM init failed: {e}"))?;

                let enumerator = DeviceEnumerator::new()
                    .map_err(|e| anyhow::anyhow!("DeviceEnumerator: {e}"))?;
                let device = enumerator
                    .get_default_device(Direction::Render)
                    .map_err(|e| anyhow::anyhow!("default render device: {e}"))?;
                let device_name = device
                    .get_friendlyname()
                    .unwrap_or_else(|_| "<unknown>".into());

                let mut audio_client = device
                    .get_iaudioclient()
                    .map_err(|e| anyhow::anyhow!("get_iaudioclient: {e}"))?;
                let mix = audio_client
                    .get_mixformat()
                    .map_err(|e| anyhow::anyhow!("get_mixformat: {e}"))?;

                let channels = mix.get_nchannels();
                let sample_rate = mix.get_samplespersec();
                let desired = WaveFormat::new(
                    32,
                    32,
                    SampleType::Float,
                    sample_rate as usize,
                    channels as usize,
                    None,
                );

                let (_def_time, min_time) = audio_client
                    .get_device_period()
                    .map_err(|e| anyhow::anyhow!("get_device_period: {e}"))?;
                let buffer_duration_hns = (min_time * 4).max(2_000_000);
                let mode = StreamMode::PollingShared {
                    autoconvert: true,
                    buffer_duration_hns,
                };

                audio_client
                    .initialize_client(&desired, Direction::Capture, mode, None)
                    .map_err(|e| anyhow::anyhow!("initialize loopback client: {e}"))?;

                let capture = audio_client
                    .get_audiocaptureclient()
                    .map_err(|e| anyhow::anyhow!("get_audiocaptureclient: {e}"))?;
                let block_align = desired.get_blockalign() as usize;

                audio_client
                    .start_stream()
                    .map_err(|e| anyhow::anyhow!("start_stream: {e}"))?;

                let _ = ready_tx.send(Ok((sample_rate, channels, device_name)));

                let mut byte_queue: VecDeque<u8> = VecDeque::with_capacity(block_align * 8192);

                loop {
                    loop {
                        match capture.get_next_packet_size() {
                            Ok(Some(0)) | Ok(None) => break,
                            Ok(Some(_)) => {
                                if let Err(err) = capture.read_from_device_to_deque(&mut byte_queue)
                                {
                                    eprintln!("[system] read error: {err}");
                                    break;
                                }
                            }
                            Err(err) => {
                                eprintln!("[system] packet size error: {err}");
                                break;
                            }
                        }
                    }

                    while byte_queue.len() >= block_align {
                        let take = (byte_queue.len() / block_align) * block_align;
                        let mut chunk = vec![0u8; take];
                        for b in &mut chunk {
                            *b = byte_queue.pop_front().unwrap();
                        }
                        let mono = interleaved_f32_le_to_mono(&chunk, channels as usize);
                        if raw_tx.send(mono).is_err() {
                            return Ok(());
                        }
                    }

                    std::thread::sleep(Duration::from_millis(5));
                }
            })();

            if let Err(err) = result {
                let _ = ready_tx.send(Err(err));
            }
        })
        .expect("failed to spawn wasapi-loopback thread");

    let (sample_rate, channels, device_name) = ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("system audio capture thread exited before ready"))??;

    eprintln!(
        "[system] loopback device={device_name:?} format=F32 channels={channels} native_rate={sample_rate}"
    );

    Ok(spawn_vad_worker(raw_rx, sample_rate))
}

#[cfg(not(windows))]
pub fn spawn_system_loopback_vad_stream() -> anyhow::Result<tokio_mpsc::UnboundedReceiver<VadChunk>>
{
    anyhow::bail!("AUDIO_SOURCE=system (WASAPI loopback) is only supported on Windows")
}

pub fn spawn_vad_worker(
    raw_rx: std_mpsc::Receiver<Vec<f32>>,
    native_rate: u32,
) -> tokio_mpsc::UnboundedReceiver<VadChunk> {
    let (vad_tx, vad_rx) = tokio_mpsc::unbounded_channel();
    std::thread::spawn(move || {
        let mut vad = VoiceActivityDetector::builder()
            .sample_rate(SAMPLE_RATE as i64)
            .chunk_size(VAD_CHUNK_SAMPLES)
            .build()
            .expect("failed to build VAD model");
        let mut resampler = Resampler16k::new(native_rate);
        let mut pending: Vec<f32> = Vec::with_capacity(VAD_CHUNK_SAMPLES * 4);

        for raw in raw_rx {
            resampler.push_into(&raw, &mut pending);
            while pending.len() >= VAD_CHUNK_SAMPLES {
                let chunk: Vec<f32> = pending.drain(..VAD_CHUNK_SAMPLES).collect();
                let probability = vad.predict(chunk.iter().copied());
                if vad_tx
                    .send(VadChunk {
                        samples: chunk,
                        probability,
                    })
                    .is_err()
                {
                    return;
                }
            }
        }
    });
    vad_rx
}

fn interleaved_f32_le_to_mono(bytes: &[u8], channels: usize) -> Vec<f32> {
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    downmix(&samples, channels)
}

fn downmix(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

struct Resampler16k {
    inner: Option<Async<f32>>,
    chunk_size: usize,
    pending_in: Vec<f32>,
    out_vecs: Vec<Vec<f32>>,
    out_frames_max: usize,
}

impl Resampler16k {
    fn new(native_rate: u32) -> Self {
        if native_rate == SAMPLE_RATE {
            return Self {
                inner: None,
                chunk_size: 0,
                pending_in: Vec::new(),
                out_vecs: Vec::new(),
                out_frames_max: 0,
            };
        }

        let chunk_size = 1024;
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: Some(0.92),
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let resampler = Async::<f32>::new_sinc(
            SAMPLE_RATE as f64 / native_rate as f64,
            1.1,
            &params,
            chunk_size,
            1,
            FixedAsync::Input,
        )
        .expect("failed to build 16 kHz resampler");

        let out_frames_max = resampler.output_frames_max();

        Self {
            inner: Some(resampler),
            chunk_size,
            pending_in: Vec::with_capacity(chunk_size * 2),
            out_vecs: vec![vec![0.0; out_frames_max]],
            out_frames_max,
        }
    }

    fn push_into(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        let Some(resampler) = &mut self.inner else {
            out.extend_from_slice(samples);
            return;
        };

        self.pending_in.extend_from_slice(samples);
        while self.pending_in.len() >= self.chunk_size {
            if let Ok(input_buf) =
                InterleavedSlice::new(&self.pending_in[..self.chunk_size], 1, self.chunk_size)
            {
                if let Ok(mut output_buf) =
                    SequentialSliceOfVecs::new_mut(&mut self.out_vecs, 1, self.out_frames_max)
                {
                    if let Ok((_, nbr_out)) =
                        resampler.process_into_buffer(&input_buf, &mut output_buf, None)
                    {
                        out.extend_from_slice(&self.out_vecs[0][..nbr_out]);
                    }
                }
            }
            self.pending_in.drain(..self.chunk_size);
        }
    }
}
