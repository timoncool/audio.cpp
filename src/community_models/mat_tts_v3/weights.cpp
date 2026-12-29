#include "engine/community_models/mat_tts_v3/weights.h"
#include "engine/framework/io/sha256.h"
#include "engine/framework/io/safetensors.h"
#include <fstream>
#include <cstring>
#include <algorithm>

#include <gguf.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace engine::mat_tts_v3 {

namespace {
std::ifstream verified(const std::filesystem::path & path,size_t bytes,const char * digest) {
    std::ifstream f(path,std::ios::binary);
    if(!f || std::filesystem::file_size(path)!=bytes)
        throw std::runtime_error("Mat-TTS: missing or incomplete "+path.filename().string());
    engine::io::Sha256 sum;
    std::vector<char> buf(1<<20);
    while(bytes) {
        size_t n=std::min(bytes,buf.size());
        if(!f.read(buf.data(),n)) throw std::runtime_error("Mat-TTS: truncated weights");
        sum.update(std::string_view(buf.data(),n));
        bytes-=n;
    }
    if(sum.hex()!=digest) throw std::runtime_error("Mat-TTS: unsupported revision of "+path.filename().string());
    f.seekg(0);
    return f;
}

// Original release: copy signed bytes and their FP16 row scale into
// ggml's in-memory layout. No rounding, new scales or converted files.
void load_original(ggml_context * ctx,const std::filesystem::path & dir) {
    auto path=dir/"int8.safetensors";
    auto f=verified(path,426677500,"34a2cb3eb66f345e1b4fc69b32ba193c9c06c156d49bae66ef1cbadfbde70fda");
    auto index=engine::io::load_safetensors_index(path);
    auto read=[&](const engine::io::SafeTensorInfo & info,void * dst,size_t bytes) {
        if(info.data_end-info.data_begin!=bytes ||
           !f.seekg(index.header_bytes+info.data_begin).read(static_cast<char *>(dst),bytes))
            throw std::runtime_error("Mat-TTS: invalid tensor "+info.name);
    };
    for(const auto & entry:index.tensors) {
        const auto & info=entry.second;
        std::string name=entry.first;
        auto ends=[&](std::string_view tail) {
            return name.size()>=tail.size() && name.compare(name.size()-tail.size(),tail.size(),tail)==0;
        };
        if(ends(".weight_scale") || ends("._ema_steps")) continue;
        std::vector<int64_t> shape(info.shape.rbegin(),info.shape.rend());
        if(shape.empty()) shape.push_back(1);
        if(ends(".weight_q")) {
            name.resize(name.size()-2);
            const auto & scale=index.tensors.at(name+"_scale");
            if(shape.size()!=2 || scale.dtype!="F16" || info.dtype!="I8")
                throw std::runtime_error("Mat-TTS: invalid INT8 matrix");
            const size_t cols=shape[0],rows=shape[1];
            std::vector<ggml_fp16_t> scales(rows);
            std::vector<int8_t> values(rows*cols);
            read(scale,scales.data(),rows*sizeof(ggml_fp16_t));
            read(info,values.data(),values.size());
            auto * w=ggml_new_tensor_2d(ctx,cols%32?GGML_TYPE_F32:GGML_TYPE_Q8_0,cols,rows);
            ggml_set_name(w,name.c_str());
            for(size_t row=0;row<rows;++row) {
                auto * dst=static_cast<char *>(w->data)+row*w->nb[1];
                auto * src=values.data()+row*cols;
                if(cols%32) {
                    const float s=ggml_fp16_to_fp32(scales[row]);
                    for(size_t i=0;i<cols;++i) reinterpret_cast<float *>(dst)[i]=s*src[i];
                } else {
                    for(size_t i=0;i<cols;i+=32,dst+=w->nb[0]) {
                        std::memcpy(dst,&scales[row],2);
                        std::memcpy(dst+2,src+i,32);
                    }
                }
            }
        } else {
            if(info.dtype!="BF16" && info.dtype!="F16") throw std::runtime_error("Mat-TTS: unsupported tensor");
            auto * w=ggml_new_tensor(ctx,info.dtype=="BF16"?GGML_TYPE_BF16:GGML_TYPE_F16,
                                    int(shape.size()),shape.data());
            ggml_set_name(w,name.c_str());
            read(info,w->data,ggml_nbytes(w));
        }
    }
    // This SHA-pinned NPZ stores the three centroid arrays uncompressed
    // with NPY v1 headers. Never interpret arbitrary zip files as this layout.
    auto bank=verified(dir/"voice_prior_gmm.npz",696088,"b04d16b8e8fd19d88f26c994048225a349cf05b0ddf39beb9fe18518e578696e");
    auto prior=[&](const char * name,int rows,size_t offset) {
        auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,512,rows);
        ggml_set_name(w,name);
        if(!bank.seekg(offset).read(static_cast<char *>(w->data),ggml_nbytes(w)))
            throw std::runtime_error("Mat-TTS: incomplete voice bank");
    };
    prior("prior.all",168,67+128);
    prior("prior.female",60,344259+70+128);
    prior("prior.male",108,467337+68+128);
}
} // namespace

weights::weights(const std::filesystem::path & file) : vocoder_(file) {
    if(std::filesystem::is_directory(file) || file.filename()=="int8.safetensors") {
        auto dir=std::filesystem::is_directory(file)?file:file.parent_path();
        if(std::filesystem::is_directory(dir/"weights")) dir/="weights";
        vocoder_=dir/"vocos_ru.safetensors";
        verified(vocoder_,54138712,"f4b207c7a7e816cf47f7d1eaaaebaa8c16b7b8fcceb7d1e091f00f8500c3297a");
        ctx_.reset(ggml_init({432u*1024*1024,nullptr,false}));
        if(!ctx_) throw std::bad_alloc();
        load_original(ctx_.get(),dir);
        return;
    }
    // The first format admits exactly the release converted by our tool.
    // Validate before ggml allocates buffers from the tensor directory.
#ifdef _WIN32
    FILE * raw = _wfopen(file.c_str(), L"rb");
#else
    FILE * raw = std::fopen(file.c_str(), "rb");
#endif
    std::unique_ptr<FILE, decltype(&std::fclose)> input(raw, std::fclose);
    if (!raw) throw std::runtime_error("Mat-TTS: cannot open model");
    constexpr size_t expected = 502825504;
    constexpr size_t q4_size = 346096224;
    engine::io::Sha256 sum;
    std::vector<char> buf(1024 * 1024);
    size_t total = 0;
    while (const size_t n = std::fread(buf.data(), 1, buf.size(), raw)) {
        total += n;
        if (total > expected) throw std::runtime_error("Mat-TTS: oversized file");
        sum.update(std::string_view(buf.data(), n));
    }
    const auto hash=sum.hex();
    bool released=total==expected && hash=="dc1e86bfbe02d15325bddb9685caf21a1025f29f7427c395c7f1ad37738dc6a7";
    bool experimental=total==q4_size && hash=="7e95f3df5bdfb9e3f90e1f3b0ad136fcf796d952e8384d6d846157bd8c704878";
    if (std::ferror(raw) || (!released && !experimental))
        throw std::runtime_error("Mat-TTS: damaged or unsupported GGUF");
    std::rewind(raw);
    ggml_context * data = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_file_ptr(raw, {false, &data}), gguf_free);
    ctx_.reset(data);
    if (!meta || !data || gguf_get_n_tensors(meta.get()) != 937)
        throw std::runtime_error("Mat-TTS: incomplete tensor table");
}

ggml_tensor * weights::get(const std::string & key) const {
    auto * tensor = ggml_get_tensor(ctx_.get(), key.c_str());
    if (!tensor) throw std::runtime_error("Mat-TTS: missing tensor " + key);
    return tensor;
}

speaker weights::seed_voice(uint64_t seed, gender pool) const {
    const auto * table = get(pool == gender::male ? "prior.male" :
                             pool == gender::female ? "prior.female" : "prior.all");
    const auto * centers = static_cast<const float *>(table->data);
    std::mt19937_64 rng(seed);
    // Fixed draw order, independent of std::normal_distribution implementations.
    auto uniform = [&]() { return ((rng() >> 12) + 0.5) * 0x1p-52; };
    const size_t a = size_t(uniform() * table->ne[1]);
    size_t b = size_t(uniform() * (table->ne[1] - 1));
    if (b >= a) ++b;
    const double alpha = 0.30 + uniform() * 0.40;
    speaker result;
    double norm = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        const double radius = std::sqrt(-2 * std::log(uniform()));
        const double noise = radius * std::cos(6.283185307179586 * uniform());
        const double v = alpha * centers[a * 512 + i] + (1 - alpha) * centers[b * 512 + i] + 0.015 * noise;
        result[i] = float(v);
        norm += v * v;
    }
    if (!(norm > 1.e-16) || !std::isfinite(norm)) throw std::runtime_error("Mat-TTS: invalid voice");
    for (float & x : result) x /= float(std::sqrt(norm));
    return result;
}

} // namespace engine::mat_tts_v3
