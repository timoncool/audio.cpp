#include "engine/community_models/mat_tts_v3/session.h"
#include "engine/community_models/mat_tts_v3/frontend.h"
#include "engine/community_models/mat_tts_v3/device.h"
#include "engine/community_models/mat_tts_v3/ncm.h"
#include "engine/community_models/mat_tts_v3/phonemes.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/modules/vocoders/vocos_vocoder.h"
#include "engine/framework/sampling/torch_random.h"
#include <algorithm>
#include <cmath>
namespace engine::mat_tts_v3 {
namespace {
constexpr auto family_id="mat_tts_v3";
struct model_data {
    assets::ResourceBundle resources;
    weights model;
    explicit model_data(const std::filesystem::path & dir):
        resources(model_spec::load_resource_bundle_for_family(dir,family_id)),model(dir) {}
};
class session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
    runtime::TaskSpec spec;
    std::shared_ptr<const model_data> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract;
    frontend front;
    std::unique_ptr<device> gpu;
    sampling::TorchCudaSamplingPolicy policy;
    modules::VocosVocoder voc;
public:
    session(runtime::TaskSpec t,const runtime::SessionOptions & o,std::shared_ptr<const model_data> a,
            std::shared_ptr<const model_spec::ModelContract> c):
        RuntimeSessionBase(o),spec(t),assets_(std::move(a)),contract(std::move(c)),
        front(assets_->resources.model_root()),
        voc(assets::open_tensor_source(assets_->model.vocoder_path()),execution_context(),{}) {
        runtime::validate_spec_backed_session_options(o,*contract,family_id,"Mat-TTS");
        auto & exec=execution_context();
        if(exec.backend_type()==core::BackendType::Cuda) {
            gpu=std::make_unique<device>(exec.backend(),assets_->model);
            policy=sampling::resolve_torch_cuda_sampling_policy(exec.backend_type(),exec.config().device,family_id,"Mat-TTS");
        } else if(exec.backend_type()!=core::BackendType::Cpu) throw std::invalid_argument("Mat-TTS requires CPU or CUDA");
    }
    std::string family() const override { return family_id; }
    runtime::VoiceTaskKind task_kind() const override {return spec.task;}
    runtime::RunMode run_mode() const override {return spec.mode;}
    void prepare(const runtime::SessionPreparationRequest &) override {mark_prepared();}
    runtime::TaskResult run(const runtime::TaskRequest & r) override {return synth(r,false);}
    runtime::TaskResult generate_stream(const runtime::TaskRequest & r) override {return synth(r,true);}
    void reset_stream_state() override {}
    runtime::TaskResult synth(const runtime::TaskRequest & r,bool stream) {
        require_prepared("Mat-TTS");
        runtime::throw_if_cancelled(r);
        runtime::validate_spec_backed_request_options(r.options,r.option_arrays,*contract,"Mat-TTS");
        if (!r.option_arrays.empty()) throw runtime::InvalidRequestError("Mat-TTS options must be scalar");
        if(!r.text_input || r.text_input->text.empty()) throw runtime::InvalidRequestError("Mat-TTS needs Russian text");
        auto opt=[&](const char * name,std::string fallback) {
            auto it=r.options.find(name);
            return it==r.options.end()?fallback:it->second;
        };
        auto seed=runtime::parse_i64_option(r.options,{"seed"}).value_or(42);
        if(seed<0) throw runtime::InvalidRequestError("Mat-TTS: negative seed");
        auto sex=opt("gender","any");
        if(sex!="female" && sex!="male" && sex!="any") throw runtime::InvalidRequestError("Mat-TTS gender");
        auto mode=opt("ref_mode","auto");
        if(mode!="auto" && mode!="speaker_only" && mode!="always_ref")
            throw runtime::InvalidRequestError("Mat-TTS: supported ref_mode: auto, speaker_only, always_ref");
        auto mood=opt("emotion","neutral"),style=opt("style","normal");
        emotion em;
        try {
            em=condition(mood,style,1.f);
        } catch (const std::invalid_argument & error) {
            throw runtime::InvalidRequestError(error.what());
        }
        auto & model=assets_->model;
        auto & exec=execution_context();
        context env{model,std::max(1,exec.config().threads),r.cancel_flag.get(),gpu.get(),gpu?&policy:nullptr};
        auto voice=model.seed_voice(seed,sex=="female"?gender::female:sex=="male"?gender::male:gender::any);
        acoustic_prompt prompt;
        if(r.voice && r.voice->speaker && r.voice->speaker->audio) {
            auto & ref=*r.voice->speaker->audio;
            matrix waveform;
            voice=front.clone(ref.samples,ref.sample_rate,ref.channels,
                              mode=="speaker_only"?nullptr:&waveform,mode=="always_ref");
            if(!waveform.empty()) {
                prompt=encode_prompt(env,waveform);
                env.reference=&prompt;
            }
        } else if(spec.task!=runtime::VoiceTaskKind::Tts)
            throw runtime::InvalidRequestError("Mat-TTS clone requires voice_ref");
        auto prev=opt("prev_text","");
        std::vector<int> previous;
        if(!prev.empty()) previous=phonemize_ru(front.stress(prev)).ids;
        runtime::AudioBuffer samples{24000,1,{}};
        auto & input=r.text_input->text;
        size_t i=0;
        while((i=input.find_first_not_of(" \r\n\t",i))!=std::string::npos) {
            auto end=input.find_first_of(".!?\n",i);
            if(end==std::string::npos) end=input.size();
            while(end<input.size() && std::string_view(".!?\n").find(input[end])!=std::string_view::npos) ++end;
            auto ids=phonemize_ru(front.stress(input.substr(i,end-i))).ids;
            if(previous.size()>160) previous.erase(previous.begin(),previous.end()-160);
            auto sem=encode(env,ids,previous,attention::release_mask);
            auto ph=prefix(env,ids,sem,voice,6.f,(mood!="neutral" || style!="normal")?&em:nullptr);
            auto z=generate(env,ph,seed);
            auto pcm=voc.decode(decode_mel(env,z,voice,seed));
            runtime::throw_if_cancelled(r);
            if(pcm.empty() || !std::all_of(pcm.begin(),pcm.end(),[](float a){return std::isfinite(a);}))
                throw std::runtime_error("Mat-TTS: invalid audio");
            if(stream && stream_event_sink()) {
                runtime::StreamEvent event;
                event.audio_output=runtime::AudioBuffer{24000,1,pcm};
                stream_event_sink()(event);
                runtime::throw_if_cancelled(r);
            }
            samples.samples.insert(samples.samples.end(),pcm.begin(),pcm.end());
            previous=std::move(ids);
            i=end;
        }
        if(samples.samples.empty()) throw runtime::InvalidRequestError("Mat-TTS: empty input");
        runtime::TaskResult result;
        result.audio_output=std::move(samples);
        return result;
    }
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_loader() {
    runtime::SpecBackedVoiceModelConfig<model_data> cfg;
    cfg.family=family_id;
    cfg.load_assets=[](const std::filesystem::path & root){return std::make_shared<model_data>(root);};
    cfg.create_session=[](const runtime::TaskSpec & t,const runtime::SessionOptions & o,
       std::shared_ptr<const model_data> a,std::shared_ptr<const model_spec::ModelContract> c) {
        return std::make_unique<session>(t,o,std::move(a),std::move(c));
    };
    return runtime::make_spec_backed_voice_loader(std::move(cfg));
}
}
