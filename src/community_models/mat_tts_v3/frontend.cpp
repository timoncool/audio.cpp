#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include "engine/community_models/mat_tts_v3/frontend.h"
#include "engine/framework/audio/kaldi_fbank.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/json.h"
#include <algorithm>
#include <climits>
#include <numeric>
#include <fstream>
#include <cmath>
#include <map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif
namespace engine::mat_tts_v3 {
namespace {
using namespace engine::text;
using str=std::u32string;
using path=std::filesystem::path;
using ids=std::vector<int64_t>;
using J=io::json::Value;
Ort::Env & environment() {
    static auto env=[] {
#ifdef _WIN32
        std::wstring exe(32768, L'\0');
        auto n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
        if (!n || n >= exe.size()) throw std::runtime_error("Mat-TTS: cannot locate server");
        exe.resize(n);
        const auto runtime = path(exe).parent_path() / L"onnxruntime.dll";
        auto lib=LoadLibraryExW(runtime.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto get=lib?reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(lib,"OrtGetApiBase")):nullptr;
#else
#ifdef __APPLE__
        uint32_t count = 0;
        _NSGetExecutablePath(nullptr, &count);
        std::string exe(count, '\0');
        if (!count || _NSGetExecutablePath(exe.data(), &count))
            throw std::runtime_error("Mat-TTS: cannot locate server");
        const auto runtime = std::filesystem::canonical(exe.c_str()).parent_path() / "libonnxruntime.dylib";
#elif defined(__linux__)
        const auto runtime = std::filesystem::canonical("/proc/self/exe").parent_path() / "libonnxruntime.so";
#else
        const path runtime = "libonnxruntime.so";
#endif
        auto lib=dlopen(runtime.c_str(),RTLD_LOCAL|RTLD_NOW);
        auto get=lib?reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(lib,"OrtGetApiBase")):nullptr;
#endif
        auto api=get?get()->GetApi(ORT_API_VERSION):nullptr;
        if(!api) throw std::runtime_error("Mat-TTS: compatible ONNX Runtime required");
        Ort::InitApi(api);
        return Ort::Env(ORT_LOGGING_LEVEL_ERROR,"mat");
    }();
    return env;
}
Ort::Session open_net(const path & file) {
    auto & env=environment();
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    return Ort::Session(env,file.c_str(),opts);
}
template<class T> Ort::Value tensor(std::vector<T> & data,std::initializer_list<int64_t> dims) {
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(mem,data.data(),data.size(),dims.begin(),dims.size());
}
bool letter(char32_t c) { return (c>=U'а'&&c<=U'я') || c==U'ё' || (c>=U'А'&&c<=U'Я') || c==U'Ё'; }
str lower(str s) {
    for(auto & c:s) if(c>=U'А'&&c<=U'Я') c+=32; else if(c==U'Ё') c=U'ё';
    return s;
}
struct word {size_t start,end;str value;std::string key;};
struct homographs {
    Ort::Session net;
    J candidates;
    std::map<str,int> vocab;
    std::map<std::pair<str,str>,int> ranks;
    std::map<std::string,size_t> variants;
    std::vector<float> table;
    char32_t bytes[256]{};
    int cls=-1,sep=-1;
    explicit homographs(const path & d):net(open_net(d/"ctx_multi.onnx")),
        candidates(io::json::parse_file(d/"cands.json")) {
        auto tokenizer=io::json::parse_file(d/"tokenizer"/"tokenizer.json");
        auto & model=tokenizer.require("model");
        for(auto & v:model.require("vocab").as_object()) vocab.emplace(utf8_to_utf32(v.first),v.second.as_i64());
        for(auto & t:tokenizer.require("added_tokens").as_array()) {
            auto s=t.require("content").as_string();
            if(s=="[CLS]") cls=int(t.require("id").as_i64());
            if(s=="[SEP]") sep=int(t.require("id").as_i64());
        }
        if(cls<0 || sep<0) throw std::runtime_error("Mat-TTS: invalid RUAccent tokenizer");
        int i=0;
        for(auto & m:model.require("merges").as_array()) {
            auto & pair=m.as_array();
            ranks[{utf8_to_utf32(pair.at(0).as_string()),utf8_to_utf32(pair.at(1).as_string())}]=i++;
        }
        int next=256;
        for(int b=0;b<256;++b) bytes[b]=((b>=33&&b<=126)||(b>=161&&b<=172)||b>=174)?b:next++;
        auto list=io::json::parse_file(d/"variants.json");
        size_t row=0;
        for(auto & v:list.as_array()) variants.emplace(v.as_string(),row++);
        std::ifstream in(d/"var_table.npy",std::ios::binary);
        char header[128]{};
        in.read(header,sizeof(header));
        if(!in || std::string(header,6)!="\x93NUMPY" || header[6]!=1 || header[8]!=118 ||
           std::string(header,128).find("'<f4'")==std::string::npos || row!=29255)
            throw std::runtime_error("Mat-TTS: unsupported RUAccent v2 table");
        table.resize(row*256);
        if(!in.read(reinterpret_cast<char *>(table.data()),table.size()*sizeof(float)))
            throw std::runtime_error("Mat-TTS: truncated RUAccent table");
    }
    void encode(const str & s,ids & out) const {
        std::vector<str> pieces;
        for(unsigned char c:utf32_to_utf8(s)) pieces.emplace_back(1,bytes[c]);
        while(pieces.size()>1) {
            int rank=INT_MAX;
            size_t pos=0;
            for(size_t i=1;i<pieces.size();++i) {
                auto it=ranks.find({pieces[i-1],pieces[i]});
                if(it!=ranks.end() && it->second<rank) {pos=i;rank=it->second;}
            }
            if(!pos) break;
            pieces[pos-1]+=pieces[pos];
            pieces.erase(pieces.begin()+pos);
        }
        for(auto & part:pieces) out.push_back(vocab.at(part));
    }
    void resolve(str s,std::vector<word> & words) {
        ids tokens{cls};
        std::vector<size_t> rows;
        std::vector<std::pair<size_t,size_t>> spans;
        for(auto & c:s) if(c==U'ё') c=U'е'; else if(c==U'Ё') c=U'Е';
        size_t cursor=0;
        for(size_t i=0;i<words.size();++i) {
            auto & w=words[i];
            size_t begin=w.start-(w.start && s[w.start-1]==U' ');
            if(begin>cursor) encode(s.substr(cursor,begin-cursor),tokens);
            auto a=tokens.size();
            encode(s.substr(begin,w.end-begin),tokens);
            cursor=w.end;
            auto * choices=candidates.find(w.key);
            if(!w.value.empty() || !choices || choices->as_array().size()<2) continue;
            rows.push_back(i);
            spans.emplace_back(a,std::min(a+12,tokens.size()));
        }
        if(rows.empty()) return;
        encode(s.substr(cursor),tokens);
        tokens.push_back(sep);
        if(tokens.size()>512) throw std::invalid_argument("Mat-TTS: split long sentence");
        int64_t n=tokens.size(),k=rows.size();
        ids mask(n,1),wm(n*k);
        for(int64_t j=0;j<k;++j) std::fill(wm.begin()+j*n+spans[j].first,wm.begin()+j*n+spans[j].second,1);
        const char * inputs[]={"input_ids","attention_mask","word_mask"},*outputs[]={"c"};
        Ort::Value v[]={tensor(tokens,{1,n}),tensor(mask,{1,n}),tensor(wm,{k,n})};
        auto r=net.Run(Ort::RunOptions{nullptr},inputs,v,3,outputs,1);
        if(r[0].GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(k)*256) throw std::runtime_error("RUAccent context shape");
        auto embedding=r[0].GetTensorData<float>();
        for(int64_t j=0;j<k;++j) {
            auto & w=words[rows[j]];
            float best=-INFINITY;
            for(auto & item:candidates.require(w.key).as_array()) {
                auto & reading=item.as_string();
                auto a=table.data()+variants.at(reading)*256;
                float score=std::inner_product(a,a+256,embedding+256*j,0.f);
                if(score>best) {best=score;w.value=utf8_to_utf32(reading);}
            }
        }
    }
};
}
struct frontend::impl {
    path root;
    std::unique_ptr<homographs> context;
    std::unique_ptr<Ort::Session> cam,stress;
    explicit impl(path p):root(std::move(p)) {}
};
frontend::frontend(const path & root):data(std::make_unique<impl>(root)) {}
frontend::~frontend()=default;
std::string frontend::stress(const std::string & input) {
    auto s=utf8_to_utf32(input);
    for(size_t i=1;i<s.size();++i) if(s[i]==0x301 && letter(s[i-1])) {
        s[i]=s[i-1];
        s[i-1]=U'+';
    }
    if(s.size()>4096) throw std::invalid_argument("Mat-TTS: split long input");
    std::vector<word> words;
    for(size_t i=0;i<s.size();) {
        if(!letter(s[i]) && s[i]!=U'+') {++i;continue;}
        size_t a=i;
        while(i<s.size() && (letter(s[i]) || s[i]==U'+')) ++i;
        auto text=lower(s.substr(a,i-a));
        auto key=text;
        std::replace(key.begin(),key.end(),U'ё',U'е');
        bool fixed=text.find_first_of(U"+ё")!=str::npos || (i<s.size() && s[i]==0x301);
        words.push_back({a,i,fixed?text:str{},utf32_to_utf8(key)});
    }
    if(words.empty()) throw std::invalid_argument("Mat-TTS: empty text");
    auto dir=data->root/"ruaccent";
    if(!data->context) data->context=std::make_unique<homographs>(dir/"homograph_small");
    data->context->resolve(s,words);
    static const str alphabet=U"абвгдежзийклмнопрстуфхцчшщъыьэюя-";
    static const str vowels=U"аеиоуыэюя";
    for(size_t j=0;j<words.size();++j) {
        auto & w=words[j];
        if(!w.value.empty()) continue;
        w.value=lower(s.substr(w.start,w.end-w.start));
        if(std::count_if(w.value.begin(),w.value.end(),[](auto c){return vowels.find(c)!=str::npos;})<2) continue;
        if(w.value.size()>38) throw std::invalid_argument("Mat-TTS: oversized RUAccent word");
        if(!data->stress) data->stress=std::make_unique<Ort::Session>(open_net(dir/"stress_small"/"model.onnx"));
        ids x{1};
        for(auto c:w.value) x.push_back(4+alphabet.find(c));
        x.push_back(2);
        auto v=tensor(x,{1,int64_t(x.size())});
        const char * names[]={"ids"},*outs[]={"stress","yo"};
        auto result=data->stress->Run(Ort::RunOptions{nullptr},names,&v,1,outs,2);
        for(auto & output:result) if(output.GetTensorTypeAndShapeInfo().GetElementCount()!=x.size()) throw std::runtime_error("stress shape");
        auto scores=result[0].GetTensorData<float>()+1;
        auto yo=result[1].GetTensorData<float>()+1;
        auto pos=std::max_element(scores,scores+w.value.size())-scores;
        auto tail=[&](std::string_view end){ if(j+1>=words.size()) return false; auto & k=words[j+1].key; return k.size()>=end.size() && k.compare(k.size()-end.size(),end.size(),end)==0; };
        bool infinitive=tail("ть") || tail("ться");
        if(w.value[pos]==U'е' && yo[pos]>0 && !(w.value==U"умел" && infinitive)) w.value[pos]=U'ё';
        w.value.insert(pos,1,U'+');
    }
    for(auto it=words.rbegin();it!=words.rend();++it) s.replace(it->start,it->end-it->start,it->value);
    return utf32_to_utf8(s);
}
static bool studio(const std::vector<float> & wav) {
    std::vector<double> db;
    for(size_t i=0;i+600<=wav.size();i+=240) {
        auto a=wav.begin()+i;
        db.push_back(10*std::log10(std::inner_product(a,a+600,a,0.)/600+1.e-12));
    }
    std::sort(db.begin(),db.end());
    auto percentile=[&](double p) {
        double t=p*(db.size()-1);
        return db[size_t(t)]+(t-size_t(t))*(db[size_t(t)+1]-db[size_t(t)]);
    };
    if(percentile(.9)-percentile(.1)<42) return false;
    size_t n=wav.size();
    auto x=wav;
    for(size_t i=0;i<n;++i) x[i]*=float(.5-.5*std::cos(6.283185307179586*i/(n-1)));
    std::vector<std::complex<float>> fft(n/2+1);
    audio::real_fft_forward({n},{4},{8},0,x.data(),fft.data(),1,1);
    double hi=1.e-12,speech=1.e-12;
    for(size_t i=0;i<fft.size();++i) {
        double hz=24000.*i/n;
        if(hz>=200 && hz<=4000) speech+=std::norm(fft[i]);
        if(hz>=7500 && hz<=11500) hi+=std::norm(fft[i]);
    }
    return 10*std::log10(hi/speech)>=-34;
}
speaker frontend::clone(const std::vector<float> & samples,int rate,int channels,
                        std::vector<float> * acoustic,bool force) {
    if(rate<8000 || rate>192000 || channels<1 || channels>8 || samples.size()%channels ||
       samples.size()<size_t(rate)*channels*3 || samples.size()>size_t(rate)*channels*10)
        throw std::invalid_argument("Mat-TTS: provide a 3-10 s voice reference");
    auto wav=audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(samples,rate,channels,24000);
    std::vector<double> power;
    for(size_t i=0;i+480<=wav.size();i+=240) {
        auto a=wav.begin()+i;
        power.push_back(std::inner_product(a,a+480,a,0.)/480+1.e-12);
    }
    auto threshold=*std::max_element(power.begin(),power.end())*std::pow(10.,-3.2);
    auto active=[&](double v){return v>=threshold;};
    int first=int(std::find_if(power.begin(),power.end(),active)-power.begin());
    int last=int(std::find_if(power.rbegin(),power.rend(),active).base()-power.begin())-1;
    int start=std::max(0,first*240-1200),end=std::min(int(wav.size()),last*240+1680);
    bool use=acoustic && (force || (rate>=22050 && studio(wav)));
    if(end-start>=19200) wav=std::vector<float>(wav.begin()+start,wav.begin()+end);
    if(wav.size()>180000) wav.resize(180000);
    auto mono=audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(wav,24000,1,16000);
    double energy=std::inner_product(mono.begin(),mono.end(),mono.begin(),0.);
    if(!std::isfinite(energy) || energy<1.e-8*mono.size()) throw std::invalid_argument("Mat-TTS: silent reference");
    audio::KaldiFbankOptions opts;
    opts.window_type=audio::KaldiFbankWindowType::Povey;
    opts.upscale_samples=true;
    opts.lfr_m=opts.lfr_n=1;
    auto f=audio::extract_kaldi_fbank(mono,opts);
    if(f.frames<1 || f.frames>998 || f.feature_dim!=80) throw std::runtime_error("Mat-TTS: invalid CAM++ frames");
    for(int b=0;b<80;++b) {
        double mean=0;
        for(int i=0;i<f.frames;++i) mean+=f.values[i*80+b];
        for(int i=0;i<f.frames;++i) f.values[i*80+b]-=float(mean/f.frames);
    }
    int n=std::min(998,200*((f.frames+199)/200));
    f.values.resize(n*80);
    if(!data->cam) data->cam=std::make_unique<Ort::Session>(open_net(data->root/"voxceleb_CAM++_LM.onnx"));
    auto input=tensor(f.values,{1,n,80});
    const char * names[]={"feats"},*outs[]={"embs"};
    auto r=data->cam->Run(Ort::RunOptions{nullptr},names,&input,1,outs,1);
    if(r[0].GetTensorTypeAndShapeInfo().GetElementCount()!=512) throw std::runtime_error("Mat-TTS: invalid CAM++ embedding");
    auto a=r[0].GetTensorData<float>();
    double norm=std::sqrt(std::inner_product(a,a+512,a,0.));
    if(!std::isfinite(norm) || norm<1.e-10) throw std::runtime_error("Mat-TTS: degenerate voice");
    speaker v;
    if(acoustic) {
        acoustic->clear();
        if(use) *acoustic=std::move(wav);
    }
    for(size_t i=0;i<v.size();++i) v[i]=float(a[i]/norm);
    return v;
}
}
