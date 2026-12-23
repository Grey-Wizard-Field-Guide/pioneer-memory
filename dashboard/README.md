# The health dashboard

    http://127.0.0.1:8701/dashboard/          the live page
    http://127.0.0.1:8701/dashboard/?live=0   a still: no event stream opened

Dioxus 0.7, built with `dx`, served by the service itself so `/store/health` and `/events` resolve on
the same origin with no cross-origin arrangement.

## Building it

    cd dashboard
    RUSTC_WRAPPER= dx build --release      # sccache intercepts dx's rustc probe and breaks it
    rm -rf web && cp -r target/dx/dashboard/release/web/public web

`web/` is what the service serves. `base_path = "dashboard"` in `Dioxus.toml` is load-bearing:
without it the built page asks for its wasm at `/assets/…`, gets the GUI's fallback instead, and
renders as a blank white page with no error anywhere.

## The two halves

**The resting state** is `GET /store/health` — the record the last upkeep wrote, served as a file.
Opening the page costs the store nothing, and a record from hours ago shows its own timestamp rather
than being refreshed into looking current.

**The live state** is `GET /events`, Server-Sent Events off a broadcast beside the queue's `Notify`.
Told, not polled. The page re-reads the health record when it sees an optimize finish, because that
is exactly when a new one has been written.

`?live=0` leaves the stream closed. A page holding an open EventSource never lets a headless browser
decide it has finished loading, so `chromium --screenshot` hangs forever on the live page; the still
is what a screenshot or an archived copy wants. To capture the live page, drive the browser over the
DevTools protocol and take the picture on a timer instead of on quiet.

## What it judges

Per table, three bars, which are the three things that have actually gone wrong with this store:

- **fragments against the merge threshold**, scaled to twenty times it — so a table at the threshold
  reads as a nudge and `jobs` at 3,516 reads as the emergency it is
- **rows sitting outside the index**, which a search cannot see through the index
- **files still referenced against files held**, which is history rather than garbage

A card is `NOMINAL`, `FRAGMENTED`, `INDEX LAGGING` or `CRITICAL`, and pulses blue while a job is
working that table.
