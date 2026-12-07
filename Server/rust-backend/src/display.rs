use std::io::Write;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::broadcast;
use tokio::time::Instant;

use crate::events::ServerEvent;

const PENDING_REVISE_TIMEOUT: Duration = Duration::from_millis(2000);

const ANSI_RESET: &str = "\x1b[0m";

struct PendingFinal {
    epoch: u64,
    text: String,
    deadline: Instant,
}

struct TerminalState {
    live_line: Option<String>,
    live_drawn: bool,
    partial_closed: u64,
    pending_final: Option<PendingFinal>,
}

impl TerminalState {
    const fn new() -> Self {
        Self {
            live_line: None,
            live_drawn: false,
            partial_closed: 0,
            pending_final: None,
        }
    }
}

static STDOUT: Mutex<TerminalState> = Mutex::new(TerminalState::new());

pub fn spawn_terminal_display(mut rx: broadcast::Receiver<ServerEvent>) {
    tokio::spawn(async move {
        loop {
            let next_deadline = {
                let state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
                state.pending_final.as_ref().map(|p| p.deadline)
            };

            match next_deadline {
                Some(deadline) => {
                    tokio::select! {
                        recv = rx.recv() => {
                            if !dispatch_recv(recv) {
                                break;
                            }
                        }
                        _ = tokio::time::sleep_until(deadline) => {
                            flush_pending_final();
                        }
                    }
                }
                None => {
                    if !dispatch_recv(rx.recv().await) {
                        break;
                    }
                }
            }
        }
    });
}

fn dispatch_recv(recv: Result<ServerEvent, broadcast::error::RecvError>) -> bool {
    match recv {
        Ok(event) => {
            handle_event(event);
            true
        }
        Err(broadcast::error::RecvError::Lagged(n)) => {
            emit_status(&format!("[display] skipped {n} lagging events"));
            true
        }
        Err(broadcast::error::RecvError::Closed) => false,
    }
}

fn handle_event(event: ServerEvent) {
    match event {
        ServerEvent::Partial { epoch, text, .. } => {
            if text.is_empty() {
                clear_live_line(epoch);
            } else {
                show_partial(epoch, &format!("[partial] {text}"));
            }
        }
        ServerEvent::Final {
            epoch,
            text,
            speaker,
            revise,
            ..
        } => {
            if text.is_empty() {
                clear_live_line(epoch);
            } else {
                emit_final(epoch, &text, speaker.as_deref(), revise);
            }
        }
        ServerEvent::Sound { labels, text, .. } => {
            if let Some(first) = labels.first() {
                if first.category == "music" && first.score >= 0.99 {
                    emit_status(&format!("[music] {text}"));
                } else {
                    emit_status(&format!(
                        "[sfx] {} ({}, {:.2})",
                        first.label, first.category, first.score
                    ));
                }
            } else if !text.is_empty() {
                emit_status(&format!("[sfx] {text}"));
            }
        }
        ServerEvent::Settings { .. } | ServerEvent::Telemetry { .. } => {}
    }
}

pub fn log_stderr(line: &str) {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
    if state.live_drawn {
        state.live_drawn = false;
        print!("\r\x1b[2K");
        let _ = std::io::stdout().flush();
    }
    eprintln!("{line}");
    if let Some(live) = state.live_line.clone() {
        draw_raw_live_line(&mut state, &live);
    }
}

fn show_partial(epoch: u64, line: &str) {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
    if epoch < state.partial_closed {
        return;
    }
    draw_live_line_locked(&mut state, line);
}

fn clear_live_line(epoch: u64) {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
    if state
        .pending_final
        .as_ref()
        .is_some_and(|p| p.epoch == epoch)
    {
        state.pending_final = None;
    }
    clear_live_line_locked(&mut state);
}

fn emit_final(epoch: u64, text: &str, speaker: Option<&str>, revise: bool) {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());

    if !revise && speaker == Some("") {
        flush_pending_locked(&mut state);
        state.partial_closed = state.partial_closed.max(epoch.saturating_add(1));
        draw_live_line_locked(&mut state, text);
        state.pending_final = Some(PendingFinal {
            epoch,
            text: text.to_string(),
            deadline: Instant::now() + PENDING_REVISE_TIMEOUT,
        });
        return;
    }

    if revise {
        if let Some(pending) = state.pending_final.as_ref().filter(|p| p.epoch == epoch) {
            let pending_text = pending.text.clone();
            state.pending_final = None;
            if state.live_line.as_deref() == Some(pending_text.as_str()) {
                state.live_line = None;
            }
            print_scrollback_preserving_live(&mut state, &format_final_line(text, speaker));
            return;
        }

        if speaker.is_some_and(|s| !s.is_empty()) {
            print_scrollback_preserving_live(&mut state, &format_final_line(text, speaker));
        }
        return;
    }

    if state
        .pending_final
        .as_ref()
        .is_some_and(|p| p.epoch != epoch)
    {
        flush_pending_locked(&mut state);
    }
    state.partial_closed = state.partial_closed.max(epoch.saturating_add(1));
    print_scrollback_preserving_live(&mut state, &format_final_line(text, speaker));
}

fn emit_status(line: &str) {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
    print_scrollback_preserving_live(&mut state, line);
}

fn flush_pending_final() {
    let mut state = STDOUT.lock().unwrap_or_else(|e| e.into_inner());
    flush_pending_locked(&mut state);
}

fn flush_pending_locked(state: &mut TerminalState) {
    if let Some(pending) = state.pending_final.take() {
        if state.live_line.as_deref() == Some(pending.text.as_str()) {
            state.live_line = None;
        }
        print_scrollback_preserving_live(state, &pending.text);
    }
}

fn print_scrollback_preserving_live(state: &mut TerminalState, line: &str) {
    if state.live_drawn {
        state.live_drawn = false;
        print!("\r\x1b[2K");
    }
    println!("{line}");
    if let Some(live) = state.live_line.clone() {
        draw_raw_live_line(state, &live);
    } else {
        let _ = std::io::stdout().flush();
    }
}

fn draw_live_line_locked(state: &mut TerminalState, line: &str) {
    state.live_line = Some(line.to_string());
    draw_raw_live_line(state, line);
}

fn draw_raw_live_line(state: &mut TerminalState, line: &str) {
    let shown = fit_one_row(line, term_cols().saturating_sub(1));
    print!("\r\x1b[2K{shown}");
    let _ = std::io::stdout().flush();
    state.live_drawn = true;
}

fn clear_live_line_locked(state: &mut TerminalState) {
    state.live_line = None;
    if state.live_drawn {
        state.live_drawn = false;
        print!("\r\x1b[2K");
        let _ = std::io::stdout().flush();
    }
}

fn format_final_line(text: &str, speaker: Option<&str>) -> String {
    match speaker {
        Some(s) if !s.is_empty() => {
            let color = speaker_color(s);
            format!("{color}[{s}]{ANSI_RESET} {text}")
        }
        _ => text.to_string(),
    }
}

fn speaker_color(speaker: &str) -> String {
    let idx = speaker
        .rsplit('_')
        .next()
        .and_then(|n| n.parse::<usize>().ok())
        .map(|n| n.saturating_sub(1))
        .unwrap_or_else(|| speaker.bytes().map(|b| b as usize).sum());
    let hue = (195.0 + idx as f32 * 137.508) % 360.0;
    let (r, g, b) = hsl_to_rgb(hue, 0.78, 0.65);
    format!("\x1b[38;2;{r};{g};{b}m")
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (u8, u8, u8) {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h_prime = (h.rem_euclid(360.0)) / 60.0;
    let x = c * (1.0 - ((h_prime % 2.0) - 1.0).abs());
    let (r1, g1, b1) = match h_prime as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c * 0.5;
    (
        ((r1 + m) * 255.0).round() as u8,
        ((g1 + m) * 255.0).round() as u8,
        ((b1 + m) * 255.0).round() as u8,
    )
}

fn fit_one_row(line: &str, cols: usize) -> String {
    let chars: Vec<char> = line.chars().collect();
    if cols < 2 || chars.len() <= cols {
        return line.to_string();
    }
    let mut out = String::from("…");
    out.extend(chars[chars.len() - (cols - 1)..].iter());
    out
}

fn term_cols() -> usize {
    #[cfg(windows)]
    {
        console_cols().unwrap_or(80)
    }
    #[cfg(not(windows))]
    {
        80
    }
}

#[cfg(windows)]
fn console_cols() -> Option<usize> {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }
    #[repr(C)]
    struct ConsoleScreenBufferInfo {
        size: Coord,
        cursor: Coord,
        attributes: u16,
        window: SmallRect,
        maximum_window_size: Coord,
    }

    unsafe extern "system" {
        fn GetConsoleScreenBufferInfo(
            handle: *mut std::ffi::c_void,
            info: *mut ConsoleScreenBufferInfo,
        ) -> i32;
    }

    let mut info = unsafe { std::mem::zeroed::<ConsoleScreenBufferInfo>() };
    let ok = unsafe { GetConsoleScreenBufferInfo(std::io::stdout().as_raw_handle(), &mut info) };
    if ok == 0 {
        return None;
    }
    let width = i32::from(info.window.right) - i32::from(info.window.left) + 1;
    Some((width as usize).max(20))
}
