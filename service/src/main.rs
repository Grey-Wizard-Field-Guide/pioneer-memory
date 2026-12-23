//! The Datalake Service binary.
//!
//! Process hardening and memory bounds are applied before any worker thread or allocator state is
//! initialized, so the Tokio runtime is constructed explicitly here rather than via `#[tokio::main]`.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Restrict file-creation umask (0077) and disable ptrace/core dumps (PR_SET_DUMPABLE=0)
    // before reading secrets or spawning threads.
    service::harden_process();
    // ~/.pioneer/config and the secrets, into the environment the store library and the stages read, before
    // any thread exists
    service::bootstrap::apply_datalake()?;
    service::bound_memory();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(service::serve())
}
