// Stock CPU prefix read. A tensor may be replaced only by a supplied, same-shape activation.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
llama_model *model=nullptr;
llama_context *ctx=nullptr;
ggml_backend_dev_t devices[2]={nullptr,nullptr};
std::unordered_map<std::string,int> index_of;
std::vector<int> width, seen;
std::string error;
const float *const *patch=nullptr;
float *const *output=nullptr;
int start=0,count=0;
bool cb(ggml_tensor *t,bool ask,void*) {
    auto it=index_of.find(t->name);
    if(!output || it==index_of.end()) return !ask;
    if(ask) return true;
    int k=it->second;
    if(++seen[k]!=1 || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
       ggml_nelements(t)!=int64_t(width[k])*count || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
        error=std::string("Unexpected CPU shape, type, layout or duplicate: ")+t->name; return false;
    }
    size_t off=size_t(start)*width[k], bytes=size_t(count)*width[k]*sizeof(float);
    if(patch[k]) ggml_backend_tensor_set(t,patch[k]+off,0,bytes);
    ggml_backend_tensor_get(t,output[k]+off,0,bytes);
    return true;
}
}
extern "C" {
const char *nr_error(){return error.c_str();}
int nr_open(const char *path,const char *libs,int threads,int max_n,int ntaps,
            const char **names,const int *dims) try {
    ggml_backend_load_all_from_path(libs);
    devices[0]=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!devices[0]) throw std::runtime_error("No CPU backend");
    for(int i=0;i<ntaps;++i) {index_of.emplace(names[i],i);width.push_back(dims[i]);}
    seen.resize(ntaps);auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=0;
    model=llama_model_load_from_file(path,mp);if(!model)throw std::runtime_error("Cannot load model");
    auto cp=llama_context_default_params();cp.n_ctx=max_n;cp.n_batch=32;cp.n_ubatch=32;
    cp.n_threads=threads;cp.n_threads_batch=threads;cp.offload_kqv=false;cp.op_offload=false;
    cp.kv_unified=false;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.cb_eval=cb;
    ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("Cannot load context");
    return 0;
} catch(const std::exception &e){error=e.what();return -1;}
int nr_run(const llama_token *ids,int n,const float *const *in,float *const *out) try {
    error.clear();llama_memory_clear(llama_get_memory(ctx),true);patch=in;output=out;
    for(start=0;start<n;start+=count){
        count=std::min(32,n-start);std::fill(seen.begin(),seen.end(),0);
        auto b=llama_batch_get_one(const_cast<llama_token*>(ids+start),count);
        int rc=llama_decode(ctx,b);llama_synchronize(ctx);
        if(!error.empty()) throw std::runtime_error(error);
        if(rc!=0) throw std::runtime_error("CPU prefix decode failed");
        for(auto &e:index_of)if(seen[e.second]!=1)throw std::runtime_error("Missing node: "+e.first);
    }
    output=nullptr;patch=nullptr;return 0;
} catch(const std::exception &e){output=nullptr;patch=nullptr;error=e.what();return -1;}
void nr_close(){output=nullptr;patch=nullptr;if(ctx)llama_free(ctx);if(model)llama_model_free(model);
    ctx=nullptr;model=nullptr;width.clear();seen.clear();index_of.clear();}
}
