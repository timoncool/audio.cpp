# Mat-TTS v3 (experimental, Russian)

Use the original matreek/mat-tts-v3 release, not a converted model.
Keep config.json at the package root and int8.safetensors, vocos_ru.safetensors,
voice_prior_gmm.npz under weights/. Copy the small stress_small and
homograph_small directories from ruaccent/accentuator-v2 into ruaccent/
under that root. For cloning, add voxceleb_CAM++_LM.onnx at the root.
Supply the ONNX Runtime shared library next to the Windows server and probes.
No Python, GGUF or internet access is required at inference time.

Example configuration (Windows CUDA, Release, after normal project prerequisites):

    cmake -S . -B build/mat -G Ninja -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=ON -DAUDIOCPP_MODELS=mat_tts_v3 -DMAT_TTS_ORT_INCLUDE=<ort-headers> -DENGINE_BUILD_MODEL_TESTS=ON -DMAT_TTS_V3_PACKAGE=<root> -DMAT_TTS_V3_WEIGHTS=<root>/weights
    cmake --build build/mat --target audiocpp_server mat_tts_v3_clone_probe mat_tts_v3_weights_probe mat_tts_v3_phonemes_probe mat_tts_v3_prosody_probe mat_tts_v3_ncm_probe
    ctest --test-dir build/mat -R "^mat_tts_v3_(clone|cuda|weights|phonemes|prosody)_probe$" --output-on-failure

Add mat_tts_v3 to the selected models rather than replacing them in a multi-engine build.
For a standalone loopback test:

    audiocpp_server --model <root> --family mat_tts_v3 --task tts --mode streaming --backend cuda --model-id mat --host 127.0.0.1 --port 8090 --no-ui

POST /v1/audio/speech with e.g.:

    {"model":"mat","input":"На воротах висел замок.","response_format":"pcm","stream_format":"sse","options":{"seed":42,"gender":"female"}}

Output is 24 kHz mono, streamed by sentence. Use the Dub server client's
task "clon" with a 3–10 second WAV voice_ref for cloning. ref_mode=auto
uses CAM++ and adds VQ acoustic conditioning only for studio-like input;
speaker_only disables the latter and always_ref forces it. No transcript required.
An explicit + before a vowel overrides automatic stress. Normalize numbers
and abbreviations before synthesis. This is not the full dictionary pipeline.
No packaged model download or Studio UI is provided by this target.
