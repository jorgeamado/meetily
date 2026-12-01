// audio/auto_stop.rs
//
// Stops a recording that was left running after the meeting ended.
//
// The audio pipeline restarts a per-session silence timer whenever it hears
// meeting speech (`RecordingState::mark_speech_activity`). A watchdog task,
// spawned for each recording, polls that timer. Once the configured silence
// has almost elapsed it warns the user (in-app toast + system notification),
// and if nobody speaks or clicks "Keep recording" during the warning it stops
// the recording through the same path as the tray's Stop item.
//
// Every doubt resolves towards "keep recording": a missed auto-stop only costs
// disk space, a wrong one loses part of a meeting.

use log::{error, info, warn};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use super::recording_commands::{self, RecordingArgs, StopOutcome};
use super::RecordingState;
use crate::notifications::commands::NotificationManagerState;
use crate::notifications::types::{Notification, NotificationType};

pub const DEFAULT_SILENCE_MINUTES: u32 = 10;

/// Shorter timeouts would leave no quiet time before the warning.
const MIN_SILENCE_MINUTES: u32 = 2;
const MAX_SILENCE_MINUTES: u32 = 240;

/// How long the user has to react between the warning and the stop.
const WARNING_LEAD: Duration = Duration::from_secs(60);
const POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Speech shorter than this (a cough, a notification chime, a VAD blip) does
/// not prove the meeting is still going. The figure includes the VAD's
/// ~700ms of padding around each segment.
const MIN_MEETING_SPEECH_MS: f64 = 1500.0;

/// RMS above which a mixed window counts as activity when VAD is not running
/// (live transcription off). About -40 dBFS: deliberately low, so room noise
/// keeps the recording alive rather than risking a wrong stop.
const AUDIBLE_RMS: f32 = 0.01;

/// Silence timeout in minutes; 0 means auto-stop is disabled. Process-wide so
/// a settings change applies to the recording already in progress.
static SILENCE_TIMEOUT_MINUTES: AtomicU32 = AtomicU32::new(0);

fn effective_minutes(enabled: bool, minutes: u32) -> u32 {
    if enabled {
        minutes.clamp(MIN_SILENCE_MINUTES, MAX_SILENCE_MINUTES)
    } else {
        0
    }
}

/// Apply the user's auto-stop preference.
pub fn configure(enabled: bool, silence_minutes: u32) {
    let minutes = effective_minutes(enabled, silence_minutes);
    SILENCE_TIMEOUT_MINUTES.store(minutes, Ordering::SeqCst);
    info!("[AUTO_STOP] Configured: {}", if minutes == 0 {
        "disabled".to_string()
    } else {
        format!("stop after {} min without speech", minutes)
    });
}

/// Whether a stretch of VAD-detected speech is long enough to count as the
/// meeting still being in progress.
pub fn counts_as_meeting_speech(speech_ms: f64) -> bool {
    speech_ms >= MIN_MEETING_SPEECH_MS
}

/// Level-based stand-in for VAD, used while live transcription is off.
pub fn window_is_audible(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return false;
    }
    let mean_square = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    mean_square.sqrt() > AUDIBLE_RMS
}

#[derive(Debug, PartialEq)]
enum Step {
    Idle,
    /// Silence is about to hit the timeout: tell the user.
    Warn,
    /// Speech resumed, the user asked to keep recording, or auto-stop was
    /// turned off while the warning was showing.
    ClearWarning,
    Stop,
}

/// Decide what the watchdog does on this poll. `timeout_minutes` of 0 means
/// disabled; `warning_age` is how long the warning has been showing, if it is.
/// The stop always comes a full `WARNING_LEAD` after a warning, never without one.
fn next_step(silence: Duration, timeout_minutes: u32, warning_age: Option<Duration>) -> Step {
    let warn_after = Duration::from_secs(timeout_minutes as u64 * 60).saturating_sub(WARNING_LEAD);
    if timeout_minutes == 0 || silence < warn_after {
        return if warning_age.is_some() { Step::ClearWarning } else { Step::Idle };
    }
    match warning_age {
        None => Step::Warn,
        Some(age) if age >= WARNING_LEAD => Step::Stop,
        Some(_) => Step::Idle,
    }
}

/// Watch one recording session until it ends. Call once per recording start,
/// after the session is live.
pub fn spawn_watchdog<R: Runtime>(app: AppHandle<R>, session: Arc<RecordingState>) {
    tauri::async_runtime::spawn(async move {
        match super::recording_preferences::load_recording_preferences(&app).await {
            Ok(prefs) => configure(prefs.auto_stop_enabled, prefs.auto_stop_silence_minutes),
            Err(e) => warn!("[AUTO_STOP] Could not load preferences, keeping current setting: {}", e),
        }

        let mut warned_at: Option<Instant> = None;
        loop {
            tokio::time::sleep(POLL_INTERVAL).await;
            if !recording_commands::session_live(&session) {
                break;
            }
            // No audio flows while paused, so paused time is not silence
            if session.is_paused() {
                session.mark_speech_activity();
            }

            let minutes = SILENCE_TIMEOUT_MINUTES.load(Ordering::SeqCst);
            let step = next_step(
                session.time_since_speech_activity(),
                minutes,
                warned_at.map(|t| t.elapsed()),
            );
            match step {
                Step::Idle => {}
                Step::Warn => {
                    info!("[AUTO_STOP] No speech for a while — warning before auto-stop");
                    warned_at = Some(Instant::now());
                    let _ = app.emit(
                        "recording-auto-stop-warning",
                        serde_json::json!({
                            "seconds_remaining": WARNING_LEAD.as_secs(),
                            "silence_minutes": minutes,
                        }),
                    );
                    notify(
                        &app,
                        format!(
                            "Still in a meeting? No speech detected — recording will stop in {} seconds.",
                            WARNING_LEAD.as_secs()
                        ),
                    )
                    .await;
                }
                Step::ClearWarning => {
                    info!("[AUTO_STOP] Warning cleared — recording continues");
                    warned_at = None;
                    let _ = app.emit("recording-auto-stop-cancelled", ());
                }
                Step::Stop => {
                    stop_forgotten_recording(&app, &session, minutes).await;
                    return;
                }
            }
        }

        // Recording ended some other way while the warning was showing
        if warned_at.is_some() {
            let _ = app.emit("recording-auto-stop-cancelled", ());
        }
    });
}

async fn stop_forgotten_recording<R: Runtime>(
    app: &AppHandle<R>,
    session: &Arc<RecordingState>,
    silence_minutes: u32,
) {
    info!("[AUTO_STOP] No speech for {} min — stopping recording", silence_minutes);
    crate::tray::set_tray_state(app, crate::tray::RecordingState::Stopping);

    // Session-checked: does nothing if the user stopped (or restarted) meanwhile
    let stop_result = recording_commands::stop_recording_for_session(
        app.clone(),
        RecordingArgs { save_path: String::new() },
        Some(session),
    )
    .await;

    match stop_result {
        Ok(StopOutcome::Stopped) => {
            // Same hand-off as a tray stop: the frontend saves the meeting
            if let Err(e) = app.emit("recording-stop-complete", true) {
                error!("[AUTO_STOP] Failed to emit recording-stop-complete: {}", e);
            }
            let _ = app.emit(
                "recording-auto-stopped",
                serde_json::json!({ "silence_minutes": silence_minutes }),
            );
            notify(
                app,
                format!(
                    "Recording stopped automatically after {} minutes without speech.",
                    silence_minutes
                ),
            )
            .await;
        }
        Ok(StopOutcome::AlreadyStopping) | Ok(StopOutcome::NotActive) => {
            // Someone else is stopping it, or it already ended
            let _ = app.emit("recording-auto-stop-cancelled", ());
            crate::tray::update_tray_menu(app);
        }
        Err(e) => {
            error!("[AUTO_STOP] Failed to stop recording: {}", e);
            let _ = app.emit("recording-auto-stop-cancelled", ());
            crate::tray::update_tray_menu(app);
        }
    }
}

/// System notification, for when the app window is in the background. Follows
/// the user's "recording stopped" notification preference.
async fn notify<R: Runtime>(app: &AppHandle<R>, body: String) {
    let Some(state) = app.try_state::<NotificationManagerState<R>>() else {
        return;
    };
    let state = state.inner().clone();
    let guard = state.read().await;
    if let Some(manager) = guard.as_ref() {
        let notification = Notification::new("Meetily", body, NotificationType::RecordingStopped);
        if let Err(e) = manager.show_notification(notification).await {
            warn!("[AUTO_STOP] Failed to show notification: {}", e);
        }
    }
}

/// "Keep recording" from the auto-stop warning: restart the silence timer.
#[tauri::command]
pub async fn keep_recording() -> Result<(), String> {
    if let Some(session) = recording_commands::current_session() {
        session.mark_speech_activity();
        info!("[AUTO_STOP] Silence timer restarted by the user");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: Duration = Duration::from_secs(60);

    #[test]
    fn stays_idle_while_people_are_talking() {
        assert_eq!(next_step(Duration::ZERO, 10, None), Step::Idle);
        assert_eq!(next_step(MIN * 9 - Duration::from_secs(1), 10, None), Step::Idle);
    }

    #[test]
    fn warns_one_minute_before_the_timeout() {
        assert_eq!(next_step(MIN * 9, 10, None), Step::Warn);
    }

    #[test]
    fn stops_only_after_the_warning_has_run_its_course() {
        assert_eq!(next_step(MIN * 9 + Duration::from_secs(30), 10, Some(Duration::from_secs(30))), Step::Idle);
        assert_eq!(next_step(MIN * 10, 10, Some(WARNING_LEAD)), Step::Stop);
    }

    #[test]
    fn long_silence_still_gets_a_full_warning_first() {
        // e.g. the timeout was lowered from 30 to 5 minutes mid-silence
        assert_eq!(next_step(MIN * 20, 5, None), Step::Warn);
        assert_eq!(next_step(MIN * 20, 5, Some(Duration::from_secs(10))), Step::Idle);
    }

    #[test]
    fn speech_or_keep_recording_clears_the_warning() {
        assert_eq!(next_step(Duration::from_secs(3), 10, Some(Duration::from_secs(20))), Step::ClearWarning);
    }

    #[test]
    fn disabled_never_warns_or_stops() {
        assert_eq!(next_step(MIN * 600, 0, None), Step::Idle);
        assert_eq!(next_step(MIN * 600, 0, Some(WARNING_LEAD * 2)), Step::ClearWarning);
    }

    #[test]
    fn preference_is_clamped_and_disabled_maps_to_zero() {
        assert_eq!(effective_minutes(false, 10), 0);
        assert_eq!(effective_minutes(true, 10), 10);
        assert_eq!(effective_minutes(true, 0), MIN_SILENCE_MINUTES);
        assert_eq!(effective_minutes(true, 100_000), MAX_SILENCE_MINUTES);
    }

    #[test]
    fn short_blips_do_not_count_as_meeting_speech() {
        assert!(!counts_as_meeting_speech(0.0));
        assert!(!counts_as_meeting_speech(950.0));
        assert!(counts_as_meeting_speech(1500.0));
    }

    #[test]
    fn level_fallback_ignores_silence_and_hears_signal() {
        assert!(!window_is_audible(&[]));
        assert!(!window_is_audible(&[0.0; 480]));
        assert!(!window_is_audible(&[0.001; 480]));
        assert!(window_is_audible(&[0.1; 480]));
    }
}
