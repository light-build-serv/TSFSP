use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::{bounded, Sender};
use jni::objects::{GlobalRef, JClass, JObject, JShortArray, JString};
use jni::sys::{jboolean, jint, JNI_TRUE};
use jni::{JNIEnv, JavaVM};
use once_cell::sync::Lazy;

const SAMPLE_RATE: usize = 16_000;
const TICK_SAMPLES: usize = 11_200; // ~0.7s partial keyword tick
const FINALIZE_SILENCE_SAMPLES: usize = 11_200; // ~0.7s silence end-of-turn
const MAX_SEGMENT_SAMPLES: usize = 6 * SAMPLE_RATE; // cap per-pass buffer at 6s
const PREROLL_SAMPLES: usize = 6_400; // 0.4s preroll
const FINAL_TAIL_SAMPLES: usize = 3_200; // 0.2s tail
const MIN_SEGMENT_SAMPLES: usize = 4_000; // 0.25s minimum voiced length
const SPEECH_RMS: f32 = 0.004;

struct LoadedEngine {
    session: transcribe_cpp::Session,
    language: Option<String>,
    model_path: String,
}

static ENGINE: Lazy<Mutex<Option<Arc<Mutex<LoadedEngine>>>>> = Lazy::new(|| Mutex::new(None));

struct Job {
    samples: Vec<f32>,
    is_final: bool,
    end_sample: u64,
}

struct StreamState {
    segment: Vec<f32>,
    preroll: Vec<f32>,
    has_speech: bool,
    silence_run: usize,
    samples_since_tick: usize,
    worker_tx: Sender<Job>,
    worker_busy: Arc<AtomicBool>,
    total_pushed: Arc<AtomicU64>,
    alive: Arc<AtomicBool>,
}

static STREAM: Lazy<Mutex<Option<StreamState>>> = Lazy::new(|| Mutex::new(None));

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeInitLog(
    _env: JNIEnv,
    _cls: JClass,
) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("AsrEngine"),
    );
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeLoadModel<'local>(
    mut env: JNIEnv<'local>,
    _cls: JClass<'local>,
    jpath: JString<'local>,
    jlang: JString<'local>,
    threads: jint,
) -> JString<'local> {
    let path: String = match env.get_string(&jpath) {
        Ok(s) => s.into(),
        Err(e) => return env.new_string(format!("ERR: path: {e}")).unwrap(),
    };
    let lang_raw: String = env
        .get_string(&jlang)
        .map(|s| s.into())
        .unwrap_or_default();
    let language = if lang_raw.trim().is_empty() || lang_raw.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(lang_raw.trim().to_string())
    };

    let p = Path::new(&path);
    if !p.is_file() {
        return env
            .new_string(format!("ERR: model file missing: {path}"))
            .unwrap();
    }

    let mut guard = ENGINE.lock().unwrap();
    if let Some(existing) = guard.as_ref() {
        let ex = existing.lock().unwrap();
        if ex.model_path == path && ex.language == language {
            return env.new_string("OK").unwrap();
        }
    }
    *guard = None;

    let model = match transcribe_cpp::Model::load(p) {
        Ok(m) => m,
        Err(e) => return env.new_string(format!("ERR: load: {e}")).unwrap(),
    };

    let n_threads = if threads > 0 { threads } else { 4 };
    let opts = transcribe_cpp::SessionOptions {
        n_threads,
        ..Default::default()
    };
    let session = match model.session_with(&opts) {
        Ok(s) => s,
        Err(e) => return env.new_string(format!("ERR: session: {e}")).unwrap(),
    };

    *guard = Some(Arc::new(Mutex::new(LoadedEngine {
        session,
        language,
        model_path: path,
    })));
    env.new_string("OK").unwrap()
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeUnloadModel(
    _env: JNIEnv,
    _cls: JClass,
) {
    if let Ok(mut s) = STREAM.lock() {
        if let Some(st) = s.take() {
            st.alive.store(false, Ordering::SeqCst);
        }
    }
    if let Ok(mut g) = ENGINE.lock() {
        *g = None;
    }
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeStartStream<'local>(
    env: JNIEnv<'local>,
    _cls: JClass<'local>,
    callback: JObject<'local>,
) -> jboolean {
    let engine_arc = match ENGINE.lock().unwrap().clone() {
        Some(e) => e,
        None => return 0,
    };
    let jvm: JavaVM = match env.get_java_vm() {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let cb_ref: GlobalRef = match env.new_global_ref(callback) {
        Ok(r) => r,
        Err(_) => return 0,
    };

    if let Ok(mut s) = STREAM.lock() {
        if let Some(old) = s.take() {
            old.alive.store(false, Ordering::SeqCst);
        }
    }

    let (tx, rx) = bounded::<Job>(16);
    let worker_busy = Arc::new(AtomicBool::new(false));
    let total_pushed = Arc::new(AtomicU64::new(0));
    let alive = Arc::new(AtomicBool::new(true));

    let busy_w = Arc::clone(&worker_busy);
    let pushed_w = Arc::clone(&total_pushed);
    let alive_w = Arc::clone(&alive);

    thread::spawn(move || {
        while let Ok(job) = rx.recv() {
            if !alive_w.load(Ordering::SeqCst) {
                break;
            }
            if !job.is_final {
                let lag = pushed_w.load(Ordering::Relaxed).saturating_sub(job.end_sample);
                if lag > (3 * SAMPLE_RATE) as u64 {
                    continue;
                }
            }
            busy_w.store(true, Ordering::Release);
            let text = run_transcribe(&engine_arc, &job.samples);
            busy_w.store(false, Ordering::Release);

            if !alive_w.load(Ordering::SeqCst) {
                break;
            }
            if let Ok(mut jenv) = jvm.attach_current_thread() {
                if let Ok(jtxt) = jenv.new_string(&text) {
                    let method = if job.is_final { "onFinal" } else { "onPartial" };
                    let _ = jenv.call_method(
                        &cb_ref,
                        method,
                        "(Ljava/lang/String;)V",
                        &[(&jtxt).into()],
                    );
                    let _ = jenv.exception_clear();
                }
            }
        }
    });

    *STREAM.lock().unwrap() = Some(StreamState {
        segment: Vec::with_capacity(MAX_SEGMENT_SAMPLES),
        preroll: Vec::with_capacity(PREROLL_SAMPLES),
        has_speech: false,
        silence_run: 0,
        samples_since_tick: 0,
        worker_tx: tx,
        worker_busy,
        total_pushed,
        alive,
    });
    JNI_TRUE
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativePushPcm16<'local>(
    env: JNIEnv<'local>,
    _cls: JClass<'local>,
    samples: JShortArray<'local>,
    count: jint,
) {
    if count <= 0 {
        return;
    }
    let n = count as usize;
    let mut raw = vec![0i16; n];
    if env.get_short_array_region(&samples, 0, &mut raw).is_err() {
        return;
    }

    let f32_samples: Vec<f32> = raw.iter().map(|&s| s as f32 / 32768.0).collect();
    let rms = (f32_samples.iter().map(|&x| x * x).sum::<f32>() / n as f32).sqrt();
    let is_voiced = rms >= SPEECH_RMS;

    let mut guard = STREAM.lock().unwrap();
    let Some(st) = guard.as_mut() else {
        return;
    };

    let end_pos = st.total_pushed.fetch_add(n as u64, Ordering::Relaxed) + n as u64;

    if !st.has_speech {
        if is_voiced {
            st.has_speech = true;
            st.segment.clear();
            st.segment.extend_from_slice(&st.preroll);
            st.segment.extend_from_slice(&f32_samples);
            st.preroll.clear();
            st.silence_run = 0;
            st.samples_since_tick = st.segment.len();
        } else {
            st.preroll.extend_from_slice(&f32_samples);
            if st.preroll.len() > PREROLL_SAMPLES {
                let excess = st.preroll.len() - PREROLL_SAMPLES;
                st.preroll.drain(..excess);
            }
        }
        return;
    }

    st.segment.extend_from_slice(&f32_samples);
    st.samples_since_tick += n;
    if is_voiced {
        st.silence_run = 0;
    } else {
        st.silence_run += n;
    }

    let hit_silence = st.silence_run >= FINALIZE_SILENCE_SAMPLES;
    let hit_cap = st.segment.len() >= MAX_SEGMENT_SAMPLES;

    if hit_silence || hit_cap {
        let mut final_buf = std::mem::take(&mut st.segment);
        if hit_silence && st.silence_run > FINAL_TAIL_SAMPLES {
            let trim = st.silence_run - FINAL_TAIL_SAMPLES;
            if final_buf.len() > trim {
                final_buf.truncate(final_buf.len() - trim);
            }
        }
        st.has_speech = false;
        st.silence_run = 0;
        st.samples_since_tick = 0;

        if final_buf.len() >= MIN_SEGMENT_SAMPLES {
            let _ = st.worker_tx.try_send(Job {
                samples: final_buf,
                is_final: true,
                end_sample: end_pos,
            });
        }
        return;
    }

    if st.samples_since_tick >= TICK_SAMPLES && !st.worker_busy.load(Ordering::Acquire) {
        st.samples_since_tick = 0;
        let _ = st.worker_tx.try_send(Job {
            samples: st.segment.clone(),
            is_final: false,
            end_sample: end_pos,
        });
    }
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeStopStream(
    _env: JNIEnv,
    _cls: JClass,
) {
    if let Ok(mut s) = STREAM.lock() {
        if let Some(mut st) = s.take() {
            if st.has_speech && st.segment.len() >= MIN_SEGMENT_SAMPLES {
                let end_pos = st.total_pushed.load(Ordering::Relaxed);
                let _ = st.worker_tx.try_send(Job {
                    samples: std::mem::take(&mut st.segment),
                    is_final: true,
                    end_sample: end_pos,
                });
            }
            st.alive.store(false, Ordering::SeqCst);
        }
    }
}

fn run_transcribe(engine_arc: &Arc<Mutex<LoadedEngine>>, samples: &[f32]) -> String {
    let mut eng = engine_arc.lock().unwrap();
    loop {
        let opts = transcribe_cpp::RunOptions {
            language: eng.language.clone(),
            task: transcribe_cpp::Task::Transcribe,
            family: None,
            ..Default::default()
        };
        match eng.session.run(samples, &opts) {
            Ok(res) => return res.text.trim().to_string(),
            Err(transcribe_cpp::Error::OutputTruncated { partial, .. })
            | Err(transcribe_cpp::Error::OutputRepetition { partial, .. }) => {
                return partial.map(|p| p.text.trim().to_string()).unwrap_or_default();
            }
            Err(transcribe_cpp::Error::Unsupported(_)) if eng.language.is_some() => {
                let old = eng.language.take().unwrap();
                eng.language = old.split_once('-').map(|(p, _)| p.to_string());
            }
            Err(e) => {
                log::error!("transcribe error: {e}");
                return String::new();
            }
        }
    }
}
