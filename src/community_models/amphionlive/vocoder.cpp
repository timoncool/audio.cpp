#include "engine/community_models/amphionlive/vocoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace engine::community_models::amphionlive {
namespace {

namespace dots = models::dots_tts;
using Storage = assets::TensorStorageType;

void check(bool condition, const std::string & reason) {
    if (!condition) throw std::runtime_error("AmphionLive Vocoder: " + reason);
}

bool all_finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}

void check_hop(const std::vector<int64_t> & rates) {
    int64_t remaining = detail::frame_samples;
    for (const auto rate : rates) {
        check(rate > 0 && remaining % rate == 0, "invalid sample rate factor");
        remaining /= rate;
    }
    check(remaining == 1, "expected 1920 samples per frame");
}

}  // namespace

void detail::validate_vocoder_profile(const dots::DotsConfig & config) {
    const auto & v = config.vocoder;
    check(config.patch_size == patch_frames && config.latent_dim == latent_width &&
          v.latent_dim == latent_width && v.sample_rate == LocalProfile::output_rate,
          "expected 4x128 at 48000 Hz");
    check((!config.meanflow || !config.meanflow->enabled) && LocalProfile::talker_ode_steps == 10 &&
          dots::DotsFlowDecodeRequest{}.ode_method == dots::DotsOdeMethod::Euler &&
          dots::DotsGenerationOptions{}.guidance_scale == 1.2F,
          "expected SOAR Euler 10 CFG 1.2");
    check(std::isfinite(config.fm_sigma) && config.fm_sigma >= 0 &&
          config.cfg_droprate >= 0 && config.cfg_droprate <= 1 &&
          config.xvec_drop_rate >= 0 && config.xvec_drop_rate <= 1 && std::isfinite(config.xvec_max_audio_seconds) &&
          config.xvec_max_audio_seconds > 0, "invalid Talker parameters");
    check_hop(v.upsample_rates);
    check_hop(v.downsample_rates);
    check(v.causal && v.causal_encoder && v.mi_num_layers > 0 &&
          v.activation == "snakebeta" && v.snake_logscale && v.resblock == "1",
          "unsupported causal AudioVAE profile");
    check(v.downsample_channels.size() == v.downsample_rates.size() + 1 &&
          v.downsample_channels.front() == 12 &&
          std::all_of(v.downsample_channels.begin(), v.downsample_channels.end(),
                      [](int64_t channels) { return channels > 0 && channels <= std::numeric_limits<int32_t>::max(); }),
          "invalid encoder channels");
    check(v.upsample_rates.size() == v.upsample_kernel_sizes.size() && v.upsample_rates.size() < 31 &&
          v.upsample_initial_channel > 0 && v.upsample_initial_channel % (int64_t{1} << v.upsample_rates.size()) == 0,
          "invalid decoder stages");
    for (size_t i = 0; i < v.upsample_rates.size(); ++i) {
        check(v.upsample_kernel_sizes[i] == 2 * v.upsample_rates[i], "invalid upsampling kernel");
    }
    check(v.resblock_kernel_sizes.size() == 3 && v.resblock_dilation_sizes.size() == 3,
          "invalid residual blocks");
    for (size_t i = 0; i < v.resblock_kernel_sizes.size(); ++i) {
        const auto kernel = v.resblock_kernel_sizes[i];
        check(kernel > 0 && kernel <= std::numeric_limits<int32_t>::max() / 5 &&
              v.resblock_dilation_sizes[i] == std::vector<int64_t>{1, 3, 5}, "invalid residual kernel or dilation");
    }
}

void detail::validate_vocoder_weights(const assets::TensorSource & weights) {
    assets::require_tensor_shape(weights, "post_proj.bias", {latent_width});
    const auto tensors = weights.tensors();
    check(!tensors.empty(), "empty vocoder weights");
    for (const auto & tensor : tensors) {
        check((tensor.dtype == "F32" || tensor.dtype == "BF16") && !tensor.shape.empty(),
              "invalid vocoder tensor: " + tensor.name);
        const auto values = weights.require_f32(tensor.name, tensor.shape);
        check(!values.empty() && all_finite(values), "non-finite vocoder weights: " + tensor.name);
    }
}

void detail::validate_vocoder_patch(const dots::DotsLatentMatrix & patch) {
    check(patch.frames == patch_frames && patch.dims == latent_width &&
          patch.values.size() == patch_frames * latent_width, "invalid patch shape");
    check(all_finite(patch.values), "non-finite patch");
}

void detail::validate_vocoder_audio(const dots::DotsDecodedAudio & audio, int64_t expected) {
    check(audio.sample_rate == LocalProfile::output_rate && audio.samples.size() == static_cast<size_t>(expected),
          "invalid AudioVAE output rate or sample count");
    check(all_finite(audio.samples), "non-finite audio");
}

void Vocoder::open(std::shared_ptr<const Bundle> bundle, core::BackendConfig backend) {
    check(!stream_, "session already open");
    check(backend.type == core::BackendType::Cuda, "LocalProfile requires Cuda");
    const auto weights = load_talker_assets(bundle);
    detail::validate_vocoder_profile(weights->config);
    detail::validate_vocoder_weights(*weights->vocoder_weights);
    auto stream = std::make_unique<Stream>();
    stream->talker.open(std::move(bundle), backend);
    stream->vae = dots::DotsAudioVAEComponent::load_from_tensor_source(
        weights->vocoder_weights, backend, weights->config.vocoder, Storage::Native, Storage::Native);
    check(stream->vae.sample_rate() == LocalProfile::output_rate && stream->vae.hop_size() == detail::frame_samples,
          "incompatible AudioVAE timing");
    stream_ = std::move(stream);
}

Vocoder::Stream & Vocoder::stream() const {
    check(stream_ != nullptr, "session not open");
    return *stream_;
}

void Vocoder::begin_reply(uint64_t seed) { stream().begin_reply(seed); }
void Vocoder::push_text(std::string_view delta, bool end_of_text) { stream().push_text(delta, end_of_text); }
dots::DotsDecodedAudio Vocoder::next_audio() { return stream().next_audio(); }
bool Vocoder::finished() const { return stream().finished(); }
int64_t Vocoder::emitted_samples() const { return stream().emitted_samples(); }

void Vocoder::cancel() {
    if (stream_) stream_->cancel();
}

void Vocoder::close() noexcept { stream_.reset(); }

}  // namespace engine::community_models::amphionlive
