# Upstream compatibility check

The shim imitates the Deepgram API that anarlog's own STT client expects. Upstream can change that client at any time, so run this check after every sync with `fastrepl/anarlog`:

```powershell
git fetch upstream
git merge upstream/main
powershell -NoProfile -ExecutionPolicy Bypass -File npu\compat\check-upstream.ps1
```

What it does:

1. Runs the shim's pytest suite.
2. Starts a throwaway shim with the fake engine on port 18765. The autostarted shim on 8765 and the NPU are not touched.
3. Builds `rust-client-harness`, which compiles against this checkout's `crates/owhisper-client`, `owhisper-interface`, `ws-client` and `transcript`, and drives the shim the way the desktop apps do: the after-recording upload (mono and stereo), then a 45 s live session with mic and system audio, closed with the same finalize and collection rules as `crates/listener-core` (one `from_finalize` marker, 5 s deadline, 30 s progress watchdog).

Both the 1.x Tauri app and the 2.x GPUI app (`apps/desktop-gpui`) use these crates, so one check covers both. A failure after an upstream merge means the client protocol moved. Fix the shim before updating the desktop app.

Real-model run (optional): set `ANARLOG_NPU_FIXTURES` to a folder with `english-timing.wav` and `french-timing.wav`, then pass `-Engine npu`. The first build takes about 3 minutes; later runs take seconds.
