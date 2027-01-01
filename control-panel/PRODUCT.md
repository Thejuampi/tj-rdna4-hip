# TJ server control

On Windows run `.\control-panel.exe` from `control-panel` so it can find the repository.

- Healthy external servers offer **Refresh Status**. **Stop**, **Restart** and window close terminate and reap the owned child via its handle. The server has no HTTP shutdown route.
- Daily Pi sets a fixed `32768 MiB` disk target. Sampling flags are opt-in.
- **Save Config** writes and selects `models.panel.json`, leaving `models.config.json` untouched. Relative paths resolve from the original config. `vulkan_fp16` defaults off and blank `media_marker` uses `<__media__>`.
- Custom presets live in `presets.json`. Logs show the latest 500 managed lines, newest first.

## Build

Use Blood 0.0.30, Clang and Windows SDK libraries. In this directory run `blood pkg lock` with package access, then `blood check`, `blood lint`, `blood test` and `blood build -o control-panel.exe`.

The ignored `.blood\offline` snapshot contains app sources and UI packages from `35adf9c`. In it run `blood check`, `blood --read-only-store test` and `blood --read-only-store build -o control-panel.exe`. See [verification.txt](verification.txt).
