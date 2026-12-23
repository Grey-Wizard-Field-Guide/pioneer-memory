//! Handling a change to an embedding task type's model: allowed as a configuration change. The rows the old setup made are marked not current at once
//! (search passes over them), and one re-embedding job per task type waits for the maintenance pass, which
//! makes them again with the new setup. The job runs only inside a pass ([`run_pending`] is called by the pass
//! and nowhere else); it never runs on its own.
//!
//! What fulfils the task type is remembered in `state/embedder-setup.json` (the model and the setup's key per
//! task type), so a change made while the service was down is seen at the next start. Only a change of MODEL is
//! a data event: a new address for the same model marks nothing.
//!
//! The jobs wait in `state/reembed.json`, one per task type: a second change before the pass replaces the first.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde::{Deserialize, Serialize};

use crate::search::{Binding, Embedder};

pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What fulfilled a task type when last seen.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    pub model: String,
    pub setup: String,
    pub at: String,
}

/// One waiting re-embedding: the task type, and the setup its vectors are to be made under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub label: String,
    pub setup: String,
    pub model: String,
    pub from_model: String,
    pub since: String,
    /// Rows made again so far, over every pass.
    #[serde(default)]
    pub done: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct Jobs {
    #[serde(default)]
    jobs: Vec<Job>,
}

fn seen_file(state: &Path) -> PathBuf {
    state.join("embedder-setup.json")
}

fn jobs_file(state: &Path) -> PathBuf {
    state.join("reembed.json")
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn read_seen(state: &Path) -> BTreeMap<String, Seen> {
    std::fs::read_to_string(seen_file(state)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

/// The re-embedding jobs waiting for a pass.
pub fn pending(state: &Path) -> Vec<Job> {
    std::fs::read_to_string(jobs_file(state))
        .ok()
        .and_then(|t| serde_json::from_str::<Jobs>(&t).ok())
        .map(|j| j.jobs)
        .unwrap_or_default()
}

fn write_jobs(state: &Path, jobs: Vec<Job>) -> Result<(), String> {
    write_atomic(&jobs_file(state), &serde_json::to_string_pretty(&Jobs { jobs }).unwrap_or_default())
        .map_err(|e| format!("{}: {e}", jobs_file(state).display()))
}

/// Put a job in the waiting list, replacing one for the same task type.
pub fn enqueue(state: &Path, job: Job) -> Result<(), String> {
    let mut jobs: Vec<Job> = pending(state).into_iter().filter(|j| j.label != job.label).collect();
    jobs.push(job);
    write_jobs(state, jobs)
}

pub(crate) fn update(state: &Path, label: &str, done: Option<u64>) -> Result<(), String> {
    let jobs: Vec<Job> = pending(state)
        .into_iter()
        .filter_map(|mut j| {
            if j.label != label {
                return Some(j);
            }
            match done {
                Some(n) => {
                    j.done = n;
                    Some(j)
                }
                None => None,
            }
        })
        .collect();
    write_jobs(state, jobs)
}

/// What the store does for a re-embedding. The service's own is over the store library; a test passes its own.
pub trait ReembedStore: Send + Sync {
    /// Mark not current every vector of `label` that `keep_setup` did not make; how many.
    fn mark(&self, label: &str, keep_setup: &str) -> BoxFut<'_, Result<u64, String>>;
    /// Up to `limit` nodes whose `label` vector is not current, each with the text to embed.
    fn stale(&self, label: &str, limit: usize) -> BoxFut<'_, Result<Vec<(store::StaleVector, String)>, String>>;
    /// Write each node's new vector under `setup`, current.
    fn write(&self, label: &str, setup: &str, rows: Vec<(store::StaleVector, Vec<f32>)>) -> BoxFut<'_, Result<(), String>>;
}

/// What applying a binding did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    /// The model changed from this one.
    pub changed_from: Option<String>,
    /// Rows marked not current (`None`: not marked — no change, or no store).
    pub marked: Option<Result<u64, String>>,
    /// A re-embedding job now waits for the pass.
    pub enqueued: bool,
}

/// What fulfils `label` is `binding` now (`setup` its key). The first one seen is remembered; a change of model
/// marks the old setup's rows not current (when `store` is given) and puts one re-embedding job in the waiting
/// list; a new address for the same model only updates what is remembered. An unset binding changes nothing.
pub async fn apply(
    state: &Path,
    label: &str,
    binding: Option<&Binding>,
    setup: &str,
    store: Option<&dyn ReembedStore>,
) -> Result<Applied, String> {
    let Some(b) = binding else { return Ok(Applied::default()) };
    let mut seen = read_seen(state);
    let now = chrono::Utc::now().to_rfc3339();
    let before = seen.insert(label.to_string(), Seen { model: b.model.clone(), setup: setup.to_string(), at: now.clone() });
    write_atomic(&seen_file(state), &serde_json::to_string_pretty(&seen).unwrap_or_default())
        .map_err(|e| format!("{}: {e}", seen_file(state).display()))?;
    let Some(before) = before else { return Ok(Applied::default()) };
    if before.model == b.model {
        return Ok(Applied::default());
    }
    let marked = match store {
        Some(s) => Some(s.mark(label, setup).await),
        None => None,
    };
    enqueue(
        state,
        Job {
            label: label.to_string(),
            setup: setup.to_string(),
            model: b.model.clone(),
            from_model: before.model.clone(),
            since: now,
            done: 0,
        },
    )?;
    Ok(Applied { changed_from: Some(before.model), marked, enqueued: true })
}

/// What a pass's re-embedding did for one task type.
#[derive(Clone, Debug, PartialEq)]
pub struct Ran {
    pub label: String,
    /// Rows marked again before it started (the buffer's rows the pass's flush landed under the old setup).
    pub marked: u64,
    pub embedded: u64,
    pub calls: u64,
    /// No row is left: the job is done and gone.
    pub finished: bool,
    pub error: Option<String>,
}

/// Texts per request, as the tools send them.
pub const BATCH: usize = 16;

/// Run the waiting re-embedding jobs, inside a pass. Each makes at most `cap` embedding calls (the job's
/// model-call cap); what is left waits for the next pass. A job whose task type is now made by another setup
/// than the job names is dropped (a newer change replaced it). `current_setup` answers the setup a task type's
/// vectors are made under now, `None` when it is not connected (the job waits).
pub async fn run_pending(
    state: &Path,
    store: &dyn ReembedStore,
    embedder: &dyn Embedder,
    embedder_label: &str,
    current_setup: Option<String>,
    cap: Option<u64>,
) -> Vec<Ran> {
    let mut out = Vec::new();
    for job in pending(state) {
        if job.label != embedder_label {
            continue; // only the search embedder's task type has an embedder in this service
        }
        let mut ran = Ran { label: job.label.clone(), marked: 0, embedded: 0, calls: 0, finished: false, error: None };
        match &current_setup {
            None => {
                ran.error = Some(format!("[{}] is not connected; the job waits", job.label));
                out.push(ran);
                continue;
            }
            Some(s) if *s != job.setup => {
                let _ = update(state, &job.label, None);
                ran.error = Some(format!("[{}] is made by another setup now; this job is replaced", job.label));
                out.push(ran);
                continue;
            }
            Some(_) => {}
        }
        match store.mark(&job.label, &job.setup).await {
            Ok(n) => ran.marked = n,
            Err(e) => {
                ran.error = Some(e);
                out.push(ran);
                continue;
            }
        }
        loop {
            if cap.is_some_and(|c| ran.calls >= c) {
                break;
            }
            let room = cap.map(|c| ((c - ran.calls) as usize).saturating_mul(BATCH)).unwrap_or(BATCH * 8).min(BATCH * 8);
            let rows = match store.stale(&job.label, room).await {
                Ok(r) => r,
                Err(e) => {
                    ran.error = Some(e);
                    break;
                }
            };
            if rows.is_empty() {
                ran.finished = true;
                break;
            }
            let mut written = Vec::with_capacity(rows.len());
            let mut failed = None;
            for chunk in rows.chunks(BATCH) {
                if cap.is_some_and(|c| ran.calls >= c) {
                    break;
                }
                ran.calls += 1;
                match embedder.embed_job(chunk.iter().map(|(_, t)| t.clone()).collect()).await {
                    Ok(vs) if vs.len() == chunk.len() => {
                        written.extend(chunk.iter().map(|(r, _)| r.clone()).zip(vs));
                    }
                    Ok(vs) => {
                        failed = Some(format!("asked for {} vectors, the embedder answered {}", chunk.len(), vs.len()));
                        break;
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            let n = written.len() as u64;
            if n > 0 {
                if let Err(e) = store.write(&job.label, &job.setup, written).await {
                    ran.error = Some(e);
                    break;
                }
                ran.embedded += n;
            }
            if let Some(e) = failed {
                ran.error = Some(e);
                break;
            }
        }
        let _ = if ran.finished { update(state, &job.label, None) } else { update(state, &job.label, Some(job.done + ran.embedded)) };
        out.push(ran);
    }
    out
}

/// The store library's re-embedding.
pub struct LiveStore<'a>(pub &'a store::Store);

impl ReembedStore for LiveStore<'_> {
    fn mark(&self, label: &str, keep_setup: &str) -> BoxFut<'_, Result<u64, String>> {
        let (label, keep) = (label.to_string(), keep_setup.to_string());
        Box::pin(async move { store::mark_not_current(self.0, &label, &keep).await.map_err(|e| e.to_string()) })
    }

    fn stale(&self, label: &str, limit: usize) -> BoxFut<'_, Result<Vec<(store::StaleVector, String)>, String>> {
        let label = label.to_string();
        Box::pin(async move {
            let rows = store::not_current_vectors(self.0, &label, limit).await.map_err(|e| e.to_string())?;
            let ids: Vec<String> = rows.iter().map(|r| r.node_id.clone()).collect();
            let texts: std::collections::HashMap<String, String> = self
                .0
                .nodes_by_ids(&ids)
                .await
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(|n| (n.id.clone(), n.text.clone()))
                .collect();
            // a map row whose node is gone has nothing to embed; it stays not current and search passes over it
            Ok(rows.into_iter().filter_map(|r| texts.get(&r.node_id).cloned().map(|t| (r, t))).collect())
        })
    }

    fn write(&self, label: &str, setup: &str, rows: Vec<(store::StaleVector, Vec<f32>)>) -> BoxFut<'_, Result<(), String>> {
        let (label, setup) = (label.to_string(), setup.to_string());
        Box::pin(async move {
            let recs: Vec<store::VectorRecord> = rows
                .into_iter()
                .map(|(r, v)| store::VectorRecord {
                    node_id: r.node_id,
                    category: r.category,
                    object_kind: r.object_kind,
                    modality: r.modality,
                    vectors: BTreeMap::from([(
                        label.clone(),
                        store::Embedding { vector: v, setup: Some(setup.clone()), status: store::VectorStatus::Current },
                    )]),
                })
                .collect();
            store::upsert_vectors(self.0, &recs).await.map(|_| ()).map_err(|e| e.to_string())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Fake {
        marks: Mutex<Vec<(String, String)>>,
        stale: Mutex<Vec<(store::StaleVector, String)>>,
        written: Mutex<Vec<(String, String)>>,
    }

    fn row(id: &str) -> (store::StaleVector, String) {
        (
            store::StaleVector {
                node_id: id.into(),
                category: "concept".into(),
                object_kind: None,
                modality: store::Modality::Text,
            },
            format!("text of {id}"),
        )
    }

    impl ReembedStore for Fake {
        fn mark(&self, label: &str, keep: &str) -> BoxFut<'_, Result<u64, String>> {
            self.marks.lock().unwrap().push((label.into(), keep.into()));
            let n = self.stale.lock().unwrap().len() as u64;
            Box::pin(async move { Ok(n) })
        }
        fn stale(&self, _label: &str, limit: usize) -> BoxFut<'_, Result<Vec<(store::StaleVector, String)>, String>> {
            let got: Vec<_> = self.stale.lock().unwrap().iter().take(limit).cloned().collect();
            Box::pin(async move { Ok(got) })
        }
        fn write(&self, _label: &str, setup: &str, rows: Vec<(store::StaleVector, Vec<f32>)>) -> BoxFut<'_, Result<(), String>> {
            let mut st = self.stale.lock().unwrap();
            for (r, _) in &rows {
                st.retain(|(x, _)| x.node_id != r.node_id);
                self.written.lock().unwrap().push((r.node_id.clone(), setup.to_string()));
            }
            Box::pin(async move { Ok(()) })
        }
    }

    fn binding(model: &str, url: &str) -> Binding {
        Binding { model: model.into(), url: url.into(), key_env: String::new(), normalize: false }
    }

    #[tokio::test]
    async fn a_model_change_marks_the_old_rows_and_enqueues_one_job_a_new_address_marks_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Fake::default();
        fake.stale.lock().unwrap().extend([row("a"), row("b")]);

        // the first binding seen is remembered: nothing to compare it with
        let a = apply(dir.path(), "embedder", Some(&binding("m1", "http://h:1/v1/embeddings")), "s1", Some(&fake)).await.unwrap();
        assert_eq!(a, Applied::default());
        assert!(fake.marks.lock().unwrap().is_empty() && pending(dir.path()).is_empty());

        // the same model at another address: nothing marked, no job
        let a = apply(dir.path(), "embedder", Some(&binding("m1", "http://elsewhere:2/v1/embeddings")), "s1", Some(&fake)).await.unwrap();
        assert_eq!(a, Applied::default());
        assert!(fake.marks.lock().unwrap().is_empty() && pending(dir.path()).is_empty());

        // another model: the rows the old setup made are marked, one job waits
        let a = apply(dir.path(), "embedder", Some(&binding("m2", "http://elsewhere:2/v1/embeddings")), "s2", Some(&fake)).await.unwrap();
        assert_eq!(a.changed_from.as_deref(), Some("m1"));
        assert_eq!(a.marked, Some(Ok(2)));
        assert!(a.enqueued);
        assert_eq!(fake.marks.lock().unwrap().as_slice(), &[("embedder".to_string(), "s2".to_string())]);
        let jobs = pending(dir.path());
        assert_eq!(jobs.len(), 1);
        assert_eq!((jobs[0].setup.as_str(), jobs[0].model.as_str(), jobs[0].from_model.as_str()), ("s2", "m2", "m1"));

        // a second change before the pass replaces the job: still one
        apply(dir.path(), "embedder", Some(&binding("m3", "http://elsewhere:2/v1/embeddings")), "s3", Some(&fake)).await.unwrap();
        let jobs = pending(dir.path());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].setup, "s3");

        // unset: nothing
        assert_eq!(apply(dir.path(), "embedder", None, "", Some(&fake)).await.unwrap(), Applied::default());
    }

    #[tokio::test]
    async fn a_change_seen_at_the_next_start_counts_too() {
        let dir = tempfile::tempdir().unwrap();
        apply(dir.path(), "embedder", Some(&binding("m1", "u")), "s1", None).await.unwrap();
        // the service restarts with another model set while it was down: no store open yet, the job still waits
        let a = apply(dir.path(), "embedder", Some(&binding("m2", "u")), "s2", None).await.unwrap();
        assert!(a.enqueued && a.marked.is_none());
        assert_eq!(pending(dir.path()).len(), 1);
    }

    struct Vectors;
    impl Embedder for Vectors {
        fn embed(&self, texts: Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
            Box::pin(async move { Err(format!("the search path was used for {} texts", texts.len())) })
        }
        fn embed_job(&self, texts: Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
            Box::pin(async move { Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect()) })
        }
        fn url(&self) -> String {
            "fake".into()
        }
    }

    #[tokio::test]
    async fn the_pass_makes_them_again_within_the_jobs_cap_and_finishes() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Fake::default();
        fake.stale.lock().unwrap().extend((0..40).map(|i| row(&format!("n{i}"))));
        enqueue(dir.path(), Job { label: "embedder".into(), setup: "s2".into(), model: "m2".into(), from_model: "m1".into(), since: "t".into(), done: 0 }).unwrap();

        // a cap of 2 calls: 32 rows this pass, the job waits for the next
        let ran = run_pending(dir.path(), &fake, &Vectors, "embedder", Some("s2".into()), Some(2)).await;
        assert_eq!((ran[0].calls, ran[0].embedded, ran[0].finished), (2, 32, false), "{ran:?}");
        assert_eq!(pending(dir.path())[0].done, 32);
        assert!(fake.written.lock().unwrap().iter().all(|(_, s)| s == "s2"));

        // the next pass finishes it, and the job is gone
        let ran = run_pending(dir.path(), &fake, &Vectors, "embedder", Some("s2".into()), Some(2)).await;
        assert_eq!((ran[0].embedded, ran[0].finished), (8, true), "{ran:?}");
        assert!(pending(dir.path()).is_empty());
    }

    #[tokio::test]
    async fn a_job_waits_while_not_connected_and_is_dropped_when_another_setup_replaced_it() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Fake::default();
        enqueue(dir.path(), Job { label: "embedder".into(), setup: "s2".into(), model: "m2".into(), from_model: "m1".into(), since: "t".into(), done: 0 }).unwrap();
        let ran = run_pending(dir.path(), &fake, &Vectors, "embedder", None, Some(5)).await;
        assert!(ran[0].error.as_deref().unwrap().contains("not connected"));
        assert_eq!(pending(dir.path()).len(), 1);
        let ran = run_pending(dir.path(), &fake, &Vectors, "embedder", Some("s9".into()), Some(5)).await;
        assert!(ran[0].error.as_deref().unwrap().contains("replaced"));
        assert!(pending(dir.path()).is_empty());
        assert!(fake.marks.lock().unwrap().is_empty(), "nothing marked for a job that did not run");
    }
}
