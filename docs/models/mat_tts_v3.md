# Mat-TTS v3

The native `mat_tts_v3` loader is built when `MAT_TTS_ORT_INCLUDE` points to
ONNX Runtime C++ headers. For a custom build include `mat_tts_v3` in
`AUDIOCPP_MODELS`. The CLI and server use the same loader. On Windows put
the matching onnxruntime.dll beside the executable. No Python is needed.

Use a local package directory with config.json, weights/int8.safetensors,
weights/vocos_ru.safetensors, weights/voice_prior_gmm.npz, RUAccent v2
ruaccent/homograph_small and ruaccent/stress_small, and
voxceleb_CAM++_LM.onnx for cloning. Reference: matreek/mat-tts-v3
221edba97e34718eef57f7ed257f6c8002f7acfe. Code: Apache-2.0; weights:
OpenRAIL, not bundled or automatically downloaded.

```sh
audiocpp_cli --task tts --family mat_tts_v3 --model /path/to/package --backend cpu --threads 4 --text "На воротах висел замок. На холме стоял старый замок." --request-option seed=42 --out speech.wav
```

For POST /v1/audio/speech select the loaded model. The model takes six
scalar request options: seed (nonnegative, default 42), gender (any,
female, male), emotion (neutral), style (normal), prev_text (preceding
Russian text), ref_mode (auto, speaker_only, always_ref). See the model
spec for all emotion and style choices. Clone requires speaker audio.
Streaming emits one 24 kHz mono chunk per sentence; PCM16 encoding and
SSE framing belong to the server, not the model session.

With ENGINE_BUILD_MODEL_TESTS enabled, mat_tts_v3_server_probe checks
request keys, the cancellation flag, phoneme IDs and CTC numerics and
shapes without weights. To exercise CPU generation, also link the family
and set MAT_TTS_V3_PACKAGE to the package directory. This adds cancellation
after the first chunk, retry, final audio comparison, seed checks and
timings. TTFA and RTF measure the warm session, not HTTP latency.
Neither mode tests HTTP transport or establishes intelligibility.
