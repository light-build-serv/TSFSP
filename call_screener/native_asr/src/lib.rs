use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::{bounded, Receiver, Sender};
use jni::objects::{GlobalRef, JClass, JObject, JShortArray, JString};
use jni::sys::{jboolean, jint, JNI_FALSE, JNI_TRUE};
use jni::{JNIEnv, JavaVM};
use once_cell::sync::Lazy;
use transcribe_cpp::{
    CancelToken, CommitPolicy, Error, Model, ParakeetStreamOptions, RunOptions, Session,
    SessionOptions, Stream, StreamExtension, StreamOptions, Task,
};

const SAMPLE_RATE: usize = 16_000;
const SPEECH_RMS: f32 = 0.0022;
const PREROLL_SAMPLES: usize = 6_400; // 0.4s
const STREAM_FEED_SAMPLES: usize = 1_600; // 0.1s per native feed
const TICK_SAMPLES: usize = 11_200; // ~0.7s partial tick (non-streaming models)
const FINALIZE_SILENCE_SAMPLES: usize = 12_800; // 0.8s trailing silence -> end-of-turn
const FINAL_TAIL_SAMPLES: usize = 3_200; // 0.2s tail
const MIN_SEGMENT_SAMPLES: usize = 4_000; // 0.25s minimum speech
const MAX_BATCH_SEGMENT_SAMPLES: usize = 7 * SAMPLE_RATE;
const MAX_STREAM_UTT_SAMPLES: usize = 12 * SAMPLE_RATE;

struct LoadedEngine {
    model: Model,
    session: Mutex<Option<Session>>,
    language: Option<String>,
    model_path: String,
    req_lang_raw: String,
    n_threads: i32,
    arch: String,
    variant: String,
    supports_streaming: bool,
}

static ENGINE: Lazy<Mutex<Option<Arc<LoadedEngine>>>> = Lazy::new(|| Mutex::new(None));

enum Job {
    Audio(Vec<f32>),
    Stop,
}

struct StreamHandle {
    tx: Sender<Job>,
    alive: Arc<AtomicBool>,
    cancel: CancelToken,
}

static STREAM: Lazy<Mutex<Option<StreamHandle>>> = Lazy::new(|| Mutex::new(None));

fn inspect_gguf_arch(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let mut buf = vec![0u8; 4096];
    let n = f.read(&mut buf).ok()?;
    let buf = &buf[..n];
    let key = b"general.architecture";
    let pos = buf.windows(key.len()).position(|w| w == key)?;
    let off = pos + key.len();
    if off + 12 > buf.len() {
        return None;
    }
    let val_type = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
    if val_type != 8 {
        return None;
    }
    let slen = u64::from_le_bytes(buf[off + 4..off + 12].try_into().ok()?) as usize;
    if slen == 0 || slen > 64 || off + 12 + slen > buf.len() {
        return None;
    }
    std::str::from_utf8(&buf[off + 12..off + 12 + slen])
        .ok()
        .map(|s| s.to_string())
}

fn resolve_language(requested: &str, supported: &[String]) -> Option<String> {
    let req = requested.trim();
    if req.is_empty() || req.eq_ignore_ascii_case("auto") {
        return None;
    }
    if supported.is_empty() {
        return Some(req.to_string());
    }
    if let Some(exact) = supported.iter().find(|l| l.eq_ignore_ascii_case(req)) {
        return Some(exact.clone());
    }
    let req_lower = req.to_ascii_lowercase();
    for preferred in [format!("{req_lower}-us"), format!("{req_lower}-in")] {
        if let Some(m) = supported.iter().find(|l| l.eq_ignore_ascii_case(&preferred)) {
            return Some(m.clone());
        }
    }
    let prefix = format!("{req_lower}-");
    if let Some(m) = supported
        .iter()
        .find(|l| l.to_ascii_lowercase().starts_with(&prefix))
    {
        return Some(m.clone());
    }
    if let Some((base, _)) = req.split_once('-') {
        if let Some(m) = supported.iter().find(|l| l.eq_ignore_ascii_case(base)) {
            return Some(m.clone());
        }
    }
    None
}

fn stop_active_stream() {
    if let Ok(mut g) = STREAM.lock() {
        if let Some(st) = g.take() {
            st.alive.store(false, Ordering::SeqCst);
            st.cancel.cancel();
            let _ = st.tx.try_send(Job::Stop);
        }
    }
}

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
    let req_norm = lang_raw.trim().to_string();

    let p = Path::new(&path);
    if !p.is_file() {
        return env
            .new_string(format!("ERR: model file missing: {path}"))
            .unwrap();
    }

    let mut guard = ENGINE.lock().unwrap();
    if let Some(existing) = guard.as_ref() {
        if existing.model_path == path && existing.req_lang_raw.eq_ignore_ascii_case(&req_norm) {
            let ldesc = existing.language.as_deref().unwrap_or("auto");
            return env
                .new_string(format!(
                    "OK: cached arch={} variant={} lang={} stream={}",
                    existing.arch, existing.variant, ldesc, existing.supports_streaming
                ))
                .unwrap();
        }
    }

    stop_active_stream();
    *guard = None;

    let model = match Model::load(p) {
        Ok(m) => m,
        Err(e) => {
            if let Some(detected_arch) = inspect_gguf_arch(p) {
                if detected_arch == "nemotron" {
                    return env
                        .new_string(
                            "ERR: legacy CrispASR GGUF (arch=nemotron). Import handy-computer/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf (arch=parakeet) or Whisper/SenseVoice GGUF.",
                        )
                        .unwrap();
                }
                return env
                    .new_string(format!("ERR: load (gguf arch={detected_arch}): {e}"))
                    .unwrap();
            }
            return env.new_string(format!("ERR: load: {e}")).unwrap();
        }
    };

    let caps = model.capabilities().ok();
    let supported_langs = caps
        .as_ref()
        .map(|c| c.languages.as_slice())
        .unwrap_or(&[]);
    let supports_streaming = caps.as_ref().map(|c| c.supports_streaming).unwrap_or(false);
    let language = resolve_language(&req_norm, supported_langs);
    let arch = model.arch();
    let variant = model.variant();

    let n_threads = if threads > 0 { threads } else { 4 };
    let opts = SessionOptions {
        n_threads,
        ..Default::default()
    };
    let session = match model.session_with(&opts) {
        Ok(s) => s,
        Err(e) => return env.new_string(format!("ERR: session: {e}")).unwrap(),
    };

    let ldesc = language.as_deref().unwrap_or("auto").to_string();
    let summary = format!(
        "OK: arch={arch} variant={variant} lang={ldesc} stream={supports_streaming}"
    );

    *guard = Some(Arc::new(LoadedEngine {
        model,
        session: Mutex::new(Some(session)),
        language,
        model_path: path,
        req_lang_raw: req_norm,
        n_threads,
        arch,
        variant,
        supports_streaming,
    }));
    env.new_string(summary).unwrap()
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeCancel(
    _env: JNIEnv,
    _cls: JClass,
) {
    stop_active_stream();
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeUnloadModel(
    _env: JNIEnv,
    _cls: JClass,
) {
    stop_active_stream();
    if let Ok(mut g) = ENGINE.lock() {
        *g = None;
    }
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeTranscribeBuffer<'local>(
    mut env: JNIEnv<'local>,
    _cls: JClass<'local>,
    samples: JShortArray<'local>,
    count: jint,
) -> JString<'local> {
    if count <= 0 {
        return env.new_string("ERR: empty audio").unwrap();
    }
    let engine_arc = match ENGINE.lock().unwrap().clone() {
        Some(e) => e,
        None => return env.new_string("ERR: model not loaded").unwrap(),
    };
    let n = count as usize;
    let mut raw = vec![0i16; n];
    if env.get_short_array_region(&samples, 0, &mut raw).is_err() {
        return env.new_string("ERR: array read failed").unwrap();
    }
    let f32_samples: Vec<f32> = raw.iter().map(|&s| s as f32 / 32768.0).collect();

    let mut session = {
        let mut g = engine_arc.session.lock().unwrap();
        match g.take() {
            Some(s) => s,
            None => match engine_arc.model.session_with(&SessionOptions {
                n_threads: engine_arc.n_threads,
                ..Default::default()
            }) {
                Ok(s) => s,
                Err(e) => return env.new_string(format!("ERR: session: {e}")).unwrap(),
            },
        }
    };

    let res = run_once_with_fallback(&mut session, &engine_arc.language, &f32_samples);
    if let Ok(mut g) = engine_arc.session.lock() {
        if g.is_none() {
            *g = Some(session);
        }
    }
    env.new_string(res).unwrap()
}

fn run_once_with_fallback(
    session: &mut Session,
    lang: &Option<String>,
    samples: &[f32],
) -> String {
    let mut try_lang = lang.clone();
    loop {
        let opts = RunOptions {
            language: try_lang.clone(),
            task: Task::Transcribe,
            ..Default::default()
        };
        match session.run(samples, &opts) {
            Ok(res) => return res.text.trim().to_string(),
            Err(Error::OutputTruncated { partial, .. })
            | Err(Error::OutputRepetition { partial, .. })
            | Err(Error::Aborted { partial, .. }) => {
                return partial.map(|p| p.text.trim().to_string()).unwrap_or_default();
            }
            Err(Error::Unsupported(_)) if try_lang.is_some() => {
                let prev = try_lang.take().unwrap();
                try_lang = prev.split_once('-').map(|(b, _)| b.to_string());
            }
            Err(e) => {
                log::error!("transcribe run error: {e}");
                return format!("ERR: {e}");
            }
        }
    }
}

fn emit_callback(jenv: &mut JNIEnv, cb: &GlobalRef, method: &str, text: &str) {
    if text.is_empty() {
        return;
    }
    let _ = jenv.with_local_frame(8, |env| {
        if let Ok(jtxt) = env.new_string(text) {
            let _ = env.call_method(
                cb,
                method,
                "(Ljava/lang/String;)V",
                &[(&jtxt).into()],
            );
            let _ = env.exception_clear();
        }
        Ok::<(), jni::errors::Error>(())
    });
}

fn open_stream<'s>(
    session: &'s mut Session,
    arch: &str,
    lang: &Option<String>,
) -> Result<Stream<'s>, Error> {
    let run_opts = RunOptions {
        language: lang.clone(),
        task: Task::Transcribe,
        ..Default::default()
    };
    if arch == "parakeet" {
        let stream_opts = StreamOptions {
            commit_policy: CommitPolicy::Auto,
            stable_prefix_agreement_n: 0,
            family: Some(StreamExtension::ParakeetStream(ParakeetStreamOptions {
                att_context_right: Some(3),
            })),
        };
        match session.stream(&run_opts, &stream_opts) {
            Ok(s) => return Ok(s),
            Err(Error::InvalidArgument(_)) => {}
            Err(Error::Unsupported(_)) if lang.is_some() => {
                let fallback_run = RunOptions {
                    language: None,
                    task: Task::Transcribe,
                    ..Default::default()
                };
                return session.stream(&fallback_run, &StreamOptions::default());
            }
            Err(e) => return Err(e),
        }
    }
    match session.stream(&run_opts, &StreamOptions::default()) {
        Ok(s) => Ok(s),
        Err(Error::Unsupported(_)) if lang.is_some() => {
            let fallback_run = RunOptions {
                language: None,
                task: Task::Transcribe,
                ..Default::default()
            };
            session.stream(&fallback_run, &StreamOptions::default())
        }
        Err(e) => Err(e),
    }
}

fn rms_of(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

fn run_streaming_worker(
    rx: &Receiver<Job>,
    alive: &AtomicBool,
    session: &mut Session,
    arch: &str,
    lang: &Option<String>,
    jenv: &mut JNIEnv,
    cb_ref: &GlobalRef,
) {
    let mut preroll: Vec<f32> = Vec::with_capacity(PREROLL_SAMPLES + STREAM_FEED_SAMPLES);

    'outer: while alive.load(Ordering::SeqCst) {
        let first_speech = loop {
            match rx.recv() {
                Ok(Job::Audio(chunk)) => {
                    if !alive.load(Ordering::SeqCst) {
                        break 'outer;
                    }
                    if rms_of(&chunk) >= SPEECH_RMS {
                        break chunk;
                    }
                    preroll.extend_from_slice(&chunk);
                    if preroll.len() > PREROLL_SAMPLES {
                        let excess = preroll.len() - PREROLL_SAMPLES;
                        preroll.drain(..excess);
                    }
                }
                Ok(Job::Stop) | Err(_) => break 'outer,
            }
        };

        let mut stream = match open_stream(session, arch, lang) {
            Ok(s) => s,
            Err(e) => {
                emit_callback(jenv, cb_ref, "onPartial", &format!("[ASR stream err: {e}]"));
                return;
            }
        };

        let mut pending: Vec<f32> = Vec::with_capacity(STREAM_FEED_SAMPLES * 4);
        pending.extend_from_slice(&preroll);
        preroll.clear();
        pending.extend_from_slice(&first_speech);

        let mut utt_samples = pending.len();
        let mut silence_run: usize = 0;
        let mut last_partial = String::new();

        loop {
            if pending.len() >= STREAM_FEED_SAMPLES {
                let to_feed = std::mem::take(&mut pending);
                match stream.feed(&to_feed) {
                    Ok(upd) => {
                        if upd.result_changed || upd.committed_changed || upd.tentative_changed {
                            let txt = stream.text().full.trim().to_string();
                            if !txt.is_empty() && txt != last_partial {
                                last_partial = txt.clone();
                                emit_callback(jenv, cb_ref, "onPartial", &txt);
                            }
                        }
                    }
                    Err(Error::Aborted { .. }) => {
                        return;
                    }
                    Err(e) => {
                        log::error!("stream feed err: {e}");
                        break;
                    }
                }
            }

            if !alive.load(Ordering::SeqCst) {
                stream.reset();
                break 'outer;
            }

            let finalize_now = (silence_run >= FINALIZE_SILENCE_SAMPLES
                && utt_samples >= MIN_SEGMENT_SAMPLES)
                || utt_samples >= MAX_STREAM_UTT_SAMPLES;

            if finalize_now {
                if !pending.is_empty() {
                    let tail = std::mem::take(&mut pending);
                    let _ = stream.feed(&tail);
                }
                if stream.finalize().is_ok() {
                    let fin = stream.text().full.trim().to_string();
                    let best = if fin.is_empty() { last_partial } else { fin };
                    if !best.is_empty() {
                        emit_callback(jenv, cb_ref, "onFinal", &best);
                    }
                }
                break;
            }

            match rx.recv() {
                Ok(Job::Audio(chunk)) => {
                    if !alive.load(Ordering::SeqCst) {
                        stream.reset();
                        break 'outer;
                    }
                    let chunk_len = chunk.len();
                    utt_samples += chunk_len;
                    if rms_of(&chunk) >= SPEECH_RMS {
                        silence_run = 0;
                    } else {
                        silence_run += chunk_len;
                    }
                    pending.extend_from_slice(&chunk);
                }
                Ok(Job::Stop) | Err(_) => {
                    if alive.load(Ordering::SeqCst) && utt_samples >= MIN_SEGMENT_SAMPLES {
                        if !pending.is_empty() {
                            let tail = std::mem::take(&mut pending);
                            let _ = stream.feed(&tail);
                        }
                        if stream.finalize().is_ok() {
                            let fin = stream.text().full.trim().to_string();
                            let best = if fin.is_empty() { last_partial } else { fin };
                            if !best.is_empty() {
                                emit_callback(jenv, cb_ref, "onFinal", &best);
                            }
                        }
                    } else {
                        stream.reset();
                    }
                    break 'outer;
                }
            }
        }
    }
}

fn run_batch_worker(
    rx: &Receiver<Job>,
    alive: &AtomicBool,
    session: &mut Session,
    lang: &Option<String>,
    jenv: &mut JNIEnv,
    cb_ref: &GlobalRef,
) {
    let mut preroll: Vec<f32> = Vec::with_capacity(PREROLL_SAMPLES + TICK_SAMPLES);
    let mut segment: Vec<f32> = Vec::with_capacity(MAX_BATCH_SEGMENT_SAMPLES);
    let mut has_speech = false;
    let mut silence_run: usize = 0;
    let mut samples_since_tick: usize = 0;

    while let Ok(job) = rx.recv() {
        if !alive.load(Ordering::SeqCst) {
            break;
        }
        match job {
            Job::Stop => {
                if has_speech && segment.len() >= MIN_SEGMENT_SAMPLES {
                    let text = run_once_with_fallback(session, lang, &segment);
                    if alive.load(Ordering::SeqCst) && !text.is_empty() && !text.starts_with("ERR:") {
                        emit_callback(jenv, cb_ref, "onFinal", &text);
                    }
                }
                break;
            }
            Job::Audio(chunk) => {
                let n = chunk.len();
                let is_voiced = rms_of(&chunk) >= SPEECH_RMS;
                if !has_speech {
                    if is_voiced {
                        has_speech = true;
                        segment.clear();
                        segment.extend_from_slice(&preroll);
                        segment.extend_from_slice(&chunk);
                        preroll.clear();
                        silence_run = 0;
                        samples_since_tick = segment.len();
                    } else {
                        preroll.extend_from_slice(&chunk);
                        if preroll.len() > PREROLL_SAMPLES {
                            let excess = preroll.len() - PREROLL_SAMPLES;
                            preroll.drain(..excess);
                        }
                    }
                    continue;
                }

                segment.extend_from_slice(&chunk);
                samples_since_tick += n;
                if is_voiced {
                    silence_run = 0;
                } else {
                    silence_run += n;
                }

                let hit_silence = silence_run >= FINALIZE_SILENCE_SAMPLES;
                let hit_cap = segment.len() >= MAX_BATCH_SEGMENT_SAMPLES;

                if hit_silence || hit_cap {
                    let mut final_buf = std::mem::take(&mut segment);
                    if hit_silence && silence_run > FINAL_TAIL_SAMPLES {
                        let trim = silence_run - FINAL_TAIL_SAMPLES;
                        if final_buf.len() > trim {
                            final_buf.truncate(final_buf.len() - trim);
                        }
                    }
                    has_speech = false;
                    silence_run = 0;
                    samples_since_tick = 0;

                    if final_buf.len() >= MIN_SEGMENT_SAMPLES {
                        let text = run_once_with_fallback(session, lang, &final_buf);
                        if alive.load(Ordering::SeqCst)
                            && !text.is_empty()
                            && !text.starts_with("ERR:")
                        {
                            emit_callback(jenv, cb_ref, "onFinal", &text);
                        }
                    }
                } else if samples_since_tick >= TICK_SAMPLES {
                    samples_since_tick = 0;
                    // Skip stale partials if caller audio queued up behind us
                    if rx.len() <= 8 {
                        let text = run_once_with_fallback(session, lang, &segment);
                        if alive.load(Ordering::SeqCst)
                            && !text.is_empty()
                            && !text.starts_with("ERR:")
                        {
                            emit_callback(jenv, cb_ref, "onPartial", &text);
                        }
                    }
                }
            }
        }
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
        None => return JNI_FALSE,
    };
    let jvm: JavaVM = match env.get_java_vm() {
        Ok(v) => v,
        Err(_) => return JNI_FALSE,
    };
    let cb_ref: GlobalRef = match env.new_global_ref(callback) {
        Ok(r) => r,
        Err(_) => return JNI_FALSE,
    };

    stop_active_stream();

    let (tx, rx) = bounded::<Job>(128);
    let alive = Arc::new(AtomicBool::new(true));
    let cancel = CancelToken::new();

    let alive_w = Arc::clone(&alive);
    let cancel_w = cancel.clone();
    let eng_w = Arc::clone(&engine_arc);

    thread::spawn(move || {
        let mut session = {
            let mut g = eng_w.session.lock().unwrap();
            match g.take() {
                Some(s) => s,
                None => match eng_w.model.session_with(&SessionOptions {
                    n_threads: eng_w.n_threads,
                    ..Default::default()
                }) {
                    Ok(s) => s,
                    Err(_) => return,
                },
            }
        };
        session.set_cancel_token(&cancel_w);

        if let Ok(mut jenv) = jvm.attach_current_thread() {
            if eng_w.supports_streaming {
                run_streaming_worker(
                    &rx,
                    &alive_w,
                    &mut session,
                    &eng_w.arch,
                    &eng_w.language,
                    &mut jenv,
                    &cb_ref,
                );
            } else {
                run_batch_worker(
                    &rx,
                    &alive_w,
                    &mut session,
                    &eng_w.language,
                    &mut jenv,
                    &cb_ref,
                );
            }
        }

        session.clear_cancel_token();
        if let Ok(mut g) = eng_w.session.lock() {
            if g.is_none() {
                *g = Some(session);
            }
        }
    });

    *STREAM.lock().unwrap() = Some(StreamHandle { tx, alive, cancel });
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

    if let Ok(g) = STREAM.lock() {
        if let Some(st) = g.as_ref() {
            if st.alive.load(Ordering::Relaxed) {
                let _ = st.tx.try_send(Job::Audio(f32_samples));
            }
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_antigravity_callscreener_asr_AsrEngine_nativeStopStream(
    _env: JNIEnv,
    _cls: JClass,
) {
    if let Ok(mut g) = STREAM.lock() {
        if let Some(st) = g.take() {
            if st.tx.try_send(Job::Stop).is_err() {
                st.alive.store(false, Ordering::SeqCst);
            }
        }
    }
}
