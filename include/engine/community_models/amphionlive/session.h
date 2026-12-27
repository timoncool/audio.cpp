#pragma once

#include "engine/community_models/amphionlive/fusion.h"
#include "engine/community_models/amphionlive/fp8.h"
#include "engine/community_models/amphionlive/turns.h"
#include "engine/framework/runtime/model.h"

#include <utility>

namespace engine::community_models::amphionlive {

struct PackageBinding {
    ModelEntry installed;
    TrustedPackage trust;
    io::json::Value configured; // Original catalog entry, not reconstructed from installed.
};
void bind_amphionlive_package(PackageBinding binding);
#ifdef AUDIOCPP_AMPHIONLIVE_OWNER
// Linked installation owner. No request, descriptor or client options are
// supplied. Return the canonical installed entry and independent inventory.
PackageBinding installed_amphionlive_package();
#endif
std::shared_ptr<runtime::IVoiceModelLoader> make_amphionlive_loader();

struct PlaybackSpan {
    TurnKey key;
    int64_t base;       // Absolute start in retained 48 kHz mono output.
    int64_t published;  // Both cursors are relative to this reply.
    int64_t played;
};

// chat::Session is final and its playback methods do not notify the PCM
// source. Expose only controls that also update the model's reply state.
class Conversation {
public:
    virtual ~Conversation() = default;
    virtual bool duplex_active() const = 0;
    // Absolute retained frames. Each successful control consumes one command.
    virtual void interrupt_output(int64_t played_frames) = 0;
    virtual void resume_output() = 0;
};

class Session : public runtime::IStreamingVoiceTaskSession,
                public chat::IDuplexControl, public chat::IDuplexToolResults {
public:
    virtual Conversation & conversation() = 0;
    virtual TurnKey current_turn() const = 0;
    // Oldest first. Acknowledge complete spans before a cursor in a later one.
    virtual std::vector<PlaybackSpan> pending_playback() const = 0;
    virtual ControlStatus played_frames(const TurnCommand &, int64_t played) = 0;
    virtual ControlStatus interrupt_output(const TurnCommand &, int64_t played) = 0;
    virtual ControlStatus resume_output(const TurnCommand &) = 0;
    virtual void grant_tools(ToolPolicy policy) = 0;
};

namespace detail {

std::shared_ptr<runtime::IVoiceModelLoader> make_loader(std::function<PackageBinding()> provider);
runtime::ModelResourcePlan resident_plan(const TrustedPackage & trust);
void validate_talker_inventory(const Manifest & manifest);
void validate_talker_reference(const std::filesystem::path & path, float max_seconds);
constexpr size_t fp8_probe_bytes = 3 * 256;
void probe_fp8(int device, void * storage, const std::function<Fp8CudaPlan(const Fp8Projection &)> & plan);

#ifdef __linux__
bool immutable_filesystem(long type);
std::function<void()> pin_members(const std::vector<std::filesystem::path> & paths);
#endif

struct Stages {
    virtual ~Stages() = default;
    virtual Turns::Clock::time_point now() const { return Turns::Clock::now(); }
    virtual void reset() = 0;
    virtual std::vector<PerceptionFrame> push(const runtime::AudioChunk &) = 0;
    virtual std::vector<PerceptionFrame> finish() = 0;
    virtual FusionResult step(const PerceptionFrame &, int32_t previous) = 0;
    virtual void consumed() = 0;
    virtual std::string decode(int32_t token) = 0;
    virtual std::vector<int32_t> encode(const std::string & result) = 0;
    virtual void begin_reply(uint64_t seed) = 0;
    virtual void text(std::string_view delta, bool end) = 0;
    virtual runtime::AudioBuffer pull() = 0;
    virtual bool finished() const = 0;
    virtual void cancel() = 0;
};

using OpenStages = std::function<std::unique_ptr<Stages>()>;
std::unique_ptr<Session> bind_session(std::shared_ptr<const Bundle> bundle, OpenStages open);
using OpenBundle = std::function<std::shared_ptr<const Bundle>()>;
OpenBundle exclusive_streams(OpenBundle verify);
void confirm_device(const core::BackendConfig & requested, const core::ExecutionContext & context);
using BindStages = std::function<std::unique_ptr<Stages>(std::shared_ptr<const Bundle>, const runtime::TaskRequest &)>;
std::unique_ptr<Session> bind_session(OpenBundle verify, BindStages open);
void validate_profile(const runtime::TaskSpec & task, const runtime::SessionOptions & options);

}  // namespace detail
}  // namespace engine::community_models::amphionlive
