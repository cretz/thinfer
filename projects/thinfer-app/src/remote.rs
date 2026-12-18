//! The remote execution path: a `thinfer-serve` box through
//! [`thinfer_client::Client`]. It is the mirror of
//! [`crate::executor::LocalExecutor`] -- same job, same progress vocabulary --
//! but the work runs on the server: the client's updates go into the caller's
//! [`ProgressSink`] (so the CLI renders the exact same stderr lines as a local
//! run), and the finished artifact is written where a local run would put it.
//!
//! Every job is end-to-end encrypted (see [`thinfer_client::jobkey`]).

use std::path::Path;

use thinfer_client::wire::JobSpec;
use thinfer_client::{Client, JobKey, SubmitOptions, Update};

use crate::checkpoint::PauseMode;
use crate::progress::ProgressSink;
use crate::request::JobSummary;

/// Inline (base64) media past this many bytes goes up as `POST /uploads`
/// instead: well under the server's JSON body cap.
const INLINE_MEDIA_MAX: usize = 8 << 20;

/// A `thinfer-serve` deployment. Construct once with the base URL (and an
/// optional bearer token); reuse across jobs.
pub struct RemoteExecutor {
    client: Client,
    /// Queue priority of submitted jobs (higher first; default 0).
    priority: i32,
    /// Submit jobs to run next, pausing a running job this way when no
    /// worker is free.
    preempt: Option<PauseMode>,
}

impl RemoteExecutor {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            priority: 0,
            preempt: None,
        }
    }

    /// Submit jobs to run next (see [`thinfer_client::wire::SealedJob::preempt`]).
    pub fn with_preempt(mut self, preempt: Option<PauseMode>) -> Self {
        self.preempt = preempt;
        self
    }

    /// Submit jobs at this queue priority (higher runs first).
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// The underlying client (sessions and other calls beyond `run`).
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// [`Self::run`], plus the session node a session reply created.
    pub async fn run_in_session(
        &self,
        spec: &JobSpec,
        output: &Path,
        sink: &dyn ProgressSink,
    ) -> Result<(JobSummary, Option<String>), String> {
        let mut node = None;
        let summary = self.run_inner(spec, output, sink, &mut node).await?;
        Ok((summary, node))
    }

    /// Submit `spec`, stream progress into `sink`, and write the result to
    /// `output` on success (a text job's reply only when `output` is set: it
    /// already streamed through the sink). Returns the summary the server
    /// reported.
    pub async fn run(
        &self,
        spec: &JobSpec,
        output: &Path,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        self.run_inner(spec, output, sink, &mut None).await
    }

    /// `spec` with any inline media too large for the JSON body moved to
    /// `POST /uploads` (sealed under the job's `key`), or `None` when it has
    /// none.
    async fn upload_large_inputs(
        &self,
        spec: &JobSpec,
        key: &JobKey,
    ) -> Result<Option<JobSpec>, String> {
        use base64::Engine;
        let mut out = spec.clone();
        let slots: Vec<(&str, &mut Option<String>, &mut Option<String>)> = match &mut out {
            JobSpec::Music(m) => vec![
                (
                    "reference audio",
                    &mut m.reference_audio,
                    &mut m.reference_audio_upload,
                ),
                (
                    "source audio",
                    &mut m.source_audio,
                    &mut m.source_audio_upload,
                ),
            ],
            JobSpec::Character(c) => vec![("character", &mut c.character, &mut c.character_upload)],
            _ => return Ok(None),
        };
        let mut moved = false;
        for (what, inline, upload) in slots {
            let Some(b64) = inline.take_if(|b| b.len() > INLINE_MEDIA_MAX) else {
                continue;
            };
            let b64 = zeroize::Zeroizing::new(b64);
            let bytes = zeroize::Zeroizing::new(
                base64::engine::general_purpose::STANDARD
                    .decode(b64.as_bytes())
                    .map_err(|e| format!("{what}: {e}"))?,
            );
            *upload = Some(self.client.upload(key, &bytes).await?.id);
            moved = true;
        }
        Ok(moved.then_some(out))
    }

    async fn run_inner(
        &self,
        spec: &JobSpec,
        output: &Path,
        sink: &dyn ProgressSink,
        session_node: &mut Option<String>,
    ) -> Result<JobSummary, String> {
        let opts = SubmitOptions {
            priority: self.priority,
            preempt: self.preempt,
        };
        let key = JobKey::generate();
        let uploaded = self.upload_large_inputs(spec, &key).await?;
        let job = self
            .client
            .submit(uploaded.as_ref().unwrap_or(spec), key, &opts)
            .await?;
        sink.note(&format!("Submitted job {}", job.id));
        let finished = self
            .client
            .follow(&job, |u| match u {
                Update::Queued { position } => sink.note(&format!("Queued at position {position}")),
                Update::Started => sink.note("Started"),
                Update::Progress(stage) => sink.stage(stage),
                Update::Log(message) => sink.note(message),
                Update::Text(delta) => sink.text(delta),
                Update::Paused { held: false } => sink.note("Paused; queued to resume"),
                Update::Paused { held: true } => sink.note("Paused and held"),
            })
            .await?;
        // Fetched either way: the fetch is what deletes the job server-side.
        let artifact = self.client.fetch_result(&job).await?;
        let result = finished.result;
        *session_node = result.text.as_ref().and_then(|t| t.session_node.clone());
        if result.text.is_none() || !output.as_os_str().is_empty() {
            if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            tokio::fs::write(output, &*artifact)
                .await
                .map_err(|e| format!("write {}: {e}", output.display()))?;
        }
        Ok(JobSummary {
            text: result.text.map(|t| crate::request::TextStats {
                prompt_tokens: t.prompt_tokens,
                generated_tokens: t.generated_tokens,
                prefill_secs: t.prefill_secs,
                decode_secs: t.decode_secs,
                finish_reason: t.finish_reason,
            }),
            tool_calls: finished.tool_calls,
            // Moved, not copied, into a locked buffer.
            last_frame: finished.last_frame.map(|mut png| {
                crate::request::FramePng(thinfer_core::secmem::Locked::new(std::mem::take(
                    &mut *png,
                )))
            }),
            output: output.to_path_buf(),
            width: result.width,
            height: result.height,
            frames: result.frames,
            fps: result.fps,
            seed: result.seed,
            audio: result.audio.map(|a| crate::request::AudioStats {
                seconds: a.seconds,
                sample_rate: a.sample_rate,
            }),
            session: None,
        })
    }
}
