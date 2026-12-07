use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const KNOWN_MODELS: &[(&str, &str)] = &[
    (
        "models/yamnet_class_map.csv",
        "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv",
    ),
    (
        "models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
    ),
];

const KNOWN_MODEL_ARCHIVES: &[(&str, &str)] = &[
    (
        "models/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
    ),
    (
        "models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
    ),
    (
        "models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    ),
    (
        "models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2",
    ),
    (
        "models/sherpa-onnx-pyannote-segmentation-3-0",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    ),
];

pub fn check_for_model(path: &str) -> anyhow::Result<()> {
    if Path::new(path).exists() {
        return Ok(());
    }
    let url = find_url(KNOWN_MODELS, path)
        .ok_or_else(|| anyhow::anyhow!("Model file '{path}' not found and not in known models"))?;
    download_file(url, path)
}

pub fn check_for_model_archive(dir_path: &str) -> anyhow::Result<()> {
    if Path::new(dir_path).exists() {
        let _ = flatten_nested_archive_dir(dir_path);
        return Ok(());
    }
    let url = find_url(KNOWN_MODEL_ARCHIVES, dir_path).ok_or_else(|| {
        anyhow::anyhow!("Model archive '{dir_path}' not found and not in known model archives")
    })?;
    download_and_extract_tar_bz2(url, dir_path)
}

fn find_url<'a>(table: &'a [(&str, &str)], path: &str) -> Option<&'a str> {
    let normalized = path.replace('\\', "/");
    table
        .iter()
        .find(|(known, _)| *known == normalized)
        .map(|(_, url)| *url)
}

fn download_and_extract_tar_bz2(url: &str, dest_dir: &str) -> anyhow::Result<()> {
    eprintln!("[models] {dest_dir} not found, downloading from {url}");

    let response = ureq::get(url).call()?;
    let tmp_dir = format!("{dest_dir}.part");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;

    let decoder = bzip2::read::BzDecoder::new(response.into_reader());
    let mut archive = tar::Archive::new(decoder);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let relative = strip_archive_root(&path);
        if relative.as_os_str().is_empty() {
            continue;
        }
        let out_path = Path::new(&tmp_dir).join(relative);
        if entry.header().entry_type().is_dir() {
            std::fs::create_dir_all(&out_path)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        entry.unpack(&out_path)?;
    }

    flatten_nested_archive_dir(&tmp_dir)?;
    std::fs::rename(&tmp_dir, dest_dir)?;
    eprintln!("[models] extracted to {dest_dir}");
    Ok(())
}

fn strip_archive_root(path: &Path) -> PathBuf {
    let mut components = path.components().peekable();
    while let Some(std::path::Component::CurDir) = components.peek() {
        components.next();
    }
    if components.clone().count() > 1 {
        let _ = components.next();
    }
    components.collect()
}

fn flatten_nested_archive_dir(dir: &str) -> anyhow::Result<()> {
    let dir = Path::new(dir);
    let mut kids: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    if kids.len() != 1 || !kids[0].is_dir() {
        return Ok(());
    }
    let nested = kids.pop().unwrap();
    for entry in std::fs::read_dir(&nested)? {
        let entry = entry?;
        std::fs::rename(entry.path(), dir.join(entry.file_name()))?;
    }
    std::fs::remove_dir_all(nested)?;
    Ok(())
}

fn download_file(url: &str, dest: &str) -> anyhow::Result<()> {
    eprintln!("[models] {dest} not found, downloading from {url}");
    if let Some(parent) = Path::new(dest).parent() {
        std::fs::create_dir_all(parent)?;
    }

    let response = ureq::get(url).call()?;
    let total_bytes: Option<u64> = response
        .header("Content-Length")
        .and_then(|len| len.parse().ok());

    let tmp_dest = format!("{dest}.part");
    let mut file = File::create(&tmp_dest)?;
    let mut reader = response.into_reader();
    let mut buf = [0u8; 256 * 1024];
    let mut downloaded: u64 = 0;
    let mut next_update: u64 = 10 * 1024 * 1024;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if downloaded >= next_update {
            match total_bytes {
                Some(total) if total > 0 => eprintln!(
                    "[models] {dest}: {:.0}%",
                    100.0 * downloaded as f64 / total as f64
                ),
                _ => eprintln!("[models] {dest}: {} MB", downloaded / (1024 * 1024)),
            }
            next_update += 10 * 1024 * 1024;
        }
    }
    file.flush()?;
    drop(file);
    std::fs::rename(&tmp_dest, dest)?;
    eprintln!("[models] saved {dest} ({} MB)", downloaded / (1024 * 1024));
    Ok(())
}
