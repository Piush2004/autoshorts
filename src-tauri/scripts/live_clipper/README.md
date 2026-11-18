# Live Clipper

Watches a live stream, finds the best moments as it goes, renders each one as a
vertical 1080x1920 Short with burned-in captions, and (optionally) posts it to YouTube.

```
yt-dlp -> ffmpeg rolling buffer -> faster-whisper -> Ollama picks moments
       -> ffmpeg render (blur-fit + yellow captions) -> YouTube Studio upload
```

## Setup (once)

```bash
pip install -r requirements.txt
python -m playwright install chromium      # only needed if you skip the Chrome login step
copy config.example.json config.json       # then edit stream_url etc.
python clipper.py --login                  # opens a helper Chrome: log in to the channel you post on
```

Ollama must have the model in `ollama_model` (default `qwen2.5:7b`). The script starts `ollama serve` if it is down.

## Run

```bash
python clipper.py          # runs until Ctrl+C
python clipper.py --once   # record for analyze_every_sec, analyze once, exit (good for testing)
```

Clips land in `output/<date>/NNN_title.mp4` with a `.txt` (title, description, hashtags) beside each.
`"post": false` (default) only saves clips. Set `"post": true` to upload each clip right after it renders.

## Safety rails

- `max_posts_per_day` (5) and `min_gap_minutes` (20) stop it spamming. Clips over the limit are still saved.
- Overlapping moments are never clipped twice (`state.json`).
- If YouTube says "daily upload limit", posting pauses for 24 h.
- If the stream goes offline it retries every 15 s.

## Notes

- Uploads go through the real YouTube Studio page, not the Data API: API uploads from an unaudited project are forced private.
- Only clip streams you own or have permission to reuse. Crediting the creator does not give you the rights;
  claims or strikes can follow, and a few strikes can end a channel.
- Studio's page layout can change. The selectors are at the top of `uploader.upload_short`.
