# Recorded presentation

`visionprep-capstone.mp4` is a six-minute, forty-two-second, 1600×900 narrated walkthrough for the capstone presentation requirement. It uses a local Windows text-to-speech voice; the narration text is included in `narration.json` so a presenter can review, edit, or re-record it. Slides are generated from the checked-in run evidence with `make_slides.py`. On Windows, `render_video.ps1` renders the slides and narration; it uses the built-in Windows speech synthesizer and the `imageio-ffmpeg` Python package.

```powershell
python -m pip install -r requirements.txt
python -m pip install imageio-ffmpeg
./presentation/render_video.ps1
```

The video covers the workload and motivation, five GPU operations, shared-memory tile layout, output visualization, exact CPU-reference validation, benchmark timing scope, and reproducible build/run instructions.
