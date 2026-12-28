# Changelog

This repository holds the memory: the services that save your chats, summarize them and search them. The installer's
changes are in [pioneer-engine](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine/blob/main/CHANGELOG.md) and the
Editor's in [pioneer-gateway](https://github.com/Grey-Wizard-Field-Guide/pioneer-gateway/blob/main/CHANGELOG.md).

## 0.1.2

### Added

- `GET /health` reports an overall status and a plain list of what is
  wrong, such as a failed or late memory pass, a failed backup, a model
  that cannot be reached or storage that needs attention.

### Fixed

- `GET /health` said `ok` even when something had failed. `ok` is now
  true only when there are no warnings or errors.
- Restoring a backup by hand into storage that did not exist before could
  fail.

## 0.1.1

### Added

- Backups: a complete, checked copy of your memory in a folder you choose,
  while you keep working. The daily schedule is off until you turn it on,
  and 7 daily and 4 weekly backups are kept unless you change that.
- Backups leave out Pioneer's own keys. They are not encrypted, so keep
  the folder private.
- Storage checks warn you when disk space runs low or the storage grows
  far beyond what your memory needs.

### Changed

- Cleanup covers every table: it keeps old versions for 24 hours and
  removes leftover files.
- After you change the search model, your history is indexed again in
  larger steps, with less strain on the storage.

### Fixed

- If changing the search model was interrupted, trying again could go
  wrong. It now picks up safely, and text waiting to be saved is kept.
- Some older chats stopped getting summaries for new messages.
- Files and helper chats that are never summarized were counted as waiting
  forever.

## 0.1.0

First public release.

- Saves every chat on your own computer, with no model needed.
- Optional summaries and search by meaning, with local models or an
  endpoint you choose.
- The `dt` client lets your agents look up past work.
