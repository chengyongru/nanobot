# nanobot Product Demo Preview (V10 — Latest main 18da113, 100% Real Live Capture)

Direct playback: [nanobot-demo-v10.mp4](https://raw.githubusercontent.com/chengyongru/nanobot/preview/readme-demo-video/images/nanobot-demo-v10.mp4)

Reproducible telemetry JSON: [nanobot-demo-v10-metrics.json](https://raw.githubusercontent.com/chengyongru/nanobot/preview/readme-demo-video/images/nanobot-demo-v10-metrics.json)

- Source commit: `18da11327` (freshly built `nanobot/web/dist` with split-pane shared-composer backdrop scrolling `#6976`, simplified breadcrumbs `#6977`, rounded selections `#6979`, and improved chat motion `#6982`)
- Video specs: `1920x1080 @ 60fps` (native CDP compositor capture, `h264 yuv420p bt709`, `aac 48kHz stereo`, `36.4s`, `2.79 MB`)
- Real workload: 8 simultaneous live DeepSeek (`deepseek-v4-flash`) turns on one real `nanobot gateway` (4 visible split panes + 4 concurrent background sessions), real Liquid Glass panel drag & unpin, live split divider resize, native `Grid -> BSP` FLIP morph, live `@mita` mention + mid-stream `Queued Guidance` -> `Send now` steer triggering a real `read_session` cross-session lookup, and instant zero-reload switching across `Active conversations: 8`.
- Independent non-recording Windows benchmark (12.2s overlapping 8-turn window): `nanobot gateway` median `148.6 MiB` private memory / `59.4%` of 1 core CPU; `Chrome (4-pane WebUI tab)` median `578.6 MiB` private memory / `71.6%` of 1 core CPU.
