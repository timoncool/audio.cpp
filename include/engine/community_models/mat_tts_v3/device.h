#pragma once
#include "engine/community_models/mat_tts_v3/weights.h"
#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <unordered_map>
#include <stdexcept>
#include <string_view>

namespace engine::mat_tts_v3 {
// One session per execution context. Keep the immutable GGUF tensors resident;
// scratch allocations are shared by consecutive decoder blocks. The CPU
// model is never rebound to GPU buffers and remains usable by other callers.
class device {
    using ptr = ggml_tensor *;
    ggml_backend_t backend;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> meta{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer{nullptr,ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> arena{nullptr,ggml_gallocr_free};
    std::unordered_map<ptr,ptr> mapped;
public:
    device(ggml_backend_t gpu,const weights & model) : backend(gpu) {
        if(!backend) throw std::invalid_argument("Mat-TTS: missing backend");
        meta.reset(ggml_init({ggml_tensor_overhead()*1024,nullptr,true}));
        arena.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        if(!meta || !arena) throw std::bad_alloc();
        for(auto * w=ggml_get_first_tensor(model.ctx_.get());w;w=ggml_get_next_tensor(model.ctx_.get(),w)) {
            if(std::string_view(w->name).substr(0,6)=="vocos.") continue;
            auto * dst=ggml_dup_tensor(meta.get(),w);
            ggml_set_name(dst,w->name);
            mapped.emplace(w,dst);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(meta.get(),backend));
        if(!buffer) throw std::bad_alloc();
        ggml_backend_buffer_set_usage(buffer.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(const auto & w:mapped)
            ggml_backend_tensor_set(w.second,w.first->data,0,ggml_nbytes(w.first));
    }

    ggml_backend_t handle() const { return backend; }

    void run(ptr output,const std::vector<ptr> & keep,const std::vector<ptr> & writes={},
             void * result=nullptr,void * auxiliary=nullptr) {
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
            ggml_init({ggml_graph_overhead()+ggml_tensor_overhead()*GGML_DEFAULT_GRAPH_SIZE,nullptr,true}),ggml_free);
        if(!ctx) throw std::bad_alloc();
        auto * graph=ggml_new_graph(ctx.get());
        std::unordered_map<ptr,ptr> local;
        std::vector<std::pair<ptr,ptr>> inputs;
        auto copy=[&](auto & self,ptr src)->ptr {
            if(!src || src->buffer) return src;
            auto found=mapped.find(src);
            if(found!=mapped.end()) return found->second;
            auto prev=local.find(src);
            if(prev!=local.end()) return prev->second;
            auto * dst=ggml_dup_tensor(ctx.get(),src);
            *dst=*src;
            dst->buffer=nullptr;
            dst->data=nullptr;
            local.emplace(src,dst);
            for(auto & dep:dst->src) dep=self(self,dep);
            dst->view_src=self(self,src->view_src);
            if(dst->op==GGML_OP_NONE) {
                ggml_set_input(dst);
                inputs.emplace_back(src,dst);
            } else if(!ggml_backend_supports_op(backend,dst)) {
                throw std::runtime_error(std::string("Mat-TTS: unsupported backend operation ")+ggml_op_desc(dst));
            }
            return dst;
        };
        for(auto * write:writes) ggml_build_forward_expand(graph,copy(copy,write));
        if(auxiliary) ggml_build_forward_expand(graph,copy(copy,keep.at(0)));
        auto * root=copy(copy,output);
        if(root->op!=GGML_OP_NONE) {
            ggml_set_output(root);
            for(auto * item:keep) {
                auto * t=local.at(item);
                ggml_set_output(t->view_src?t->view_src:t);
            }
            ggml_build_forward_expand(graph,root);
            // Shape-compatible graphs can have different live views. Replan
            // each layout, retaining the allocated device buffer.
            if(!ggml_gallocr_reserve(arena.get(),graph) || !ggml_gallocr_alloc_graph(arena.get(),graph)) throw std::bad_alloc();
            for(const auto & input:inputs)
                ggml_backend_tensor_set(input.second,input.first->data,0,ggml_nbytes(input.first));
            if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("Mat-TTS: device graph failed");
            for(auto * item:keep)
                ggml_backend_tensor_get(local.at(item),auxiliary?auxiliary:item->data,0,ggml_nbytes(item));
            ggml_backend_tensor_get(root,result?result:output->data,0,ggml_nbytes(output));
        }
    }
};
} // namespace engine::mat_tts_v3
