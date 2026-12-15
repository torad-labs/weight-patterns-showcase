// Evaluation only: teacher models see the recipient's history, not its future. No file is writable.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
thread_local std::string error;
bool loaded=false;
ggml_backend_dev_t devices[2]={nullptr,nullptr};
struct Node { int width,seen; const float *src; float *dst; };
struct Stream {
    llama_context *ctx=nullptr; const llama_vocab *v=nullptr;
    std::unordered_map<std::string,Node> active; int n=0;
    ~Stream(){if(ctx)llama_free(ctx);}
};
bool touch(ggml_tensor *t,bool ask,void *ud) {
    auto &s=*static_cast<Stream*>(ud); auto it=s.active.find(t->name);
    if(it==s.active.end())return !ask;
    if(ask)return true;
    auto &node=it->second;
    if(++node.seen!=1 || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
       ggml_nelements(t)!=int64_t(s.n)*node.width || !t->buffer ||
       !ggml_backend_buffer_is_host(t->buffer)){
        error=std::string("unexpected CPU tap shape/type/duplicate: ")+t->name;return false;
    }
    const size_t bytes=size_t(s.n)*node.width*sizeof(float);
    if(node.src){
        ggml_backend_tensor_set(t,node.src,0,bytes);
        if(!t->data || std::memcmp(t->data,node.src,bytes)!=0){error=std::string("failed reinstatement: ")+t->name;return false;}
    }
    if(node.dst)ggml_backend_tensor_get(t,node.dst,0,bytes);
    return true;
}
}
extern "C" {
const char *ru_error(){return error.c_str();}
llama_model *ru_load(const char *path,const char *libs) try{
    if(!loaded){ggml_backend_load_all_from_path(libs);devices[0]=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);loaded=true;}
    if(!devices[0])throw std::runtime_error("CPU backend missing");
    auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=0;
    auto *m=llama_model_load_from_file(path,mp);if(!m)throw std::runtime_error("model load failed");return m;
}catch(const std::exception &e){error=e.what();return nullptr;}
void ru_unload(llama_model *m){llama_model_free(m);}
Stream *ru_context(llama_model *m,int threads,int nctx) try{
    std::unique_ptr<Stream>s(new Stream);s->v=llama_model_get_vocab(m);auto cp=llama_context_default_params();
    cp.n_ctx=nctx;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=threads;cp.n_threads_batch=threads;
    cp.offload_kqv=false;cp.op_offload=false;cp.kv_unified=false;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval=touch;cp.cb_eval_user_data=s.get();s->ctx=llama_init_from_model(m,cp);
    if(!s->ctx)throw std::runtime_error("context load failed");return s.release();
}catch(const std::exception &e){error=e.what();return nullptr;}
void ru_free(Stream *s){delete s;}
void ru_clear(Stream *s){s->active.clear();llama_memory_clear(llama_get_memory(s->ctx),true);}
int ru_step(Stream *s, const llama_token *ids,int n,int nt,const char **names,const int *dims,
            const float *const *src,float *const *dst,int *next) try{
    error.clear();s->active.clear();s->n=n;
    if(n<=0 || n>32)throw std::runtime_error("invalid batch size");
    for(int i=0;i<nt;++i)
        if(!s->active.emplace(names[i],Node{dims[i],0,src[i],dst[i]}).second)throw std::runtime_error("duplicate request");
    auto b=llama_batch_get_one(const_cast<llama_token*>(ids),n);
    int rc=llama_decode(s->ctx,b);llama_synchronize(s->ctx);
    if(!error.empty())throw std::runtime_error(error);
    if(rc!=0)throw std::runtime_error("native decode failed");
    for(const auto &e:s->active)if(e.second.seen!=1)throw std::runtime_error("missing tap: "+e.first);
    if(next){const auto *z=llama_get_logits_ith(s->ctx,-1);const int nv=llama_vocab_n_tokens(s->v);
        int k=0;for(int i=0;i<nv;++i){if(!std::isfinite(z[i]))throw std::runtime_error("nonfinite output");if(z[i]>z[k])k=i;}*next=k;}
    s->active.clear();return 0;
}catch(const std::exception &e){error=e.what();return -1;}
bool ru_eog(llama_model *m,int id){return llama_vocab_is_eog(llama_model_get_vocab(m),id);}
int ru_piece(llama_model *m,int id,char *dest,int len){return llama_token_to_piece(llama_model_get_vocab(m),id,dest,len,0,true);}
}
