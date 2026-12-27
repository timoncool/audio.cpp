#pragma once

#include "engine/community_models/amphionlive/fusion.h"
#include "engine/community_models/amphionlive/turns.h"
#include "engine/framework/runtime/model.h"

namespace engine::community_models::amphionlive {

// Called once by the local package owner, never from a model request.
void bind_amphionlive_package(ModelEntry installed, TrustedPackage trust);
std::shared_ptr<runtime::IVoiceModelLoader> make_amphionlive_loader();

class Session : public runtime::IStreamingVoiceTaskSession, public chat::IConversationSession,
                public chat::IDuplexControl, public chat::IDuplexToolResults {
public:
    virtual TurnKey current_turn() const = 0;
    virtual ControlStatus played_frames(const TurnCommand &, int64_t played) = 0;
    virtual ControlStatus interrupt_output(const TurnCommand &, int64_t played) = 0;
    virtual ControlStatus resume_output(const TurnCommand &) = 0;
    virtual void grant_tools(ToolPolicy policy) = 0;
};

namespace detail {

#ifdef __linux__
void snapshot_member(const std::filesystem::path & source, const std::filesystem::path & target);
#endif

struct Stages {
    virtual ~Stages() = default;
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
using BindStages = std::function<std::unique_ptr<Stages>(std::shared_ptr<const Bundle>)>;
std::unique_ptr<Session> bind_session(OpenBundle verify, BindStages open);
void validate_profile(const runtime::TaskSpec & task, const runtime::SessionOptions & options);

}  // namespace detail
}  // namespace engine::community_models::amphionlive
