// Run-local CPU endpoint instrument against the project's pinned native engine.
// Only named computed activations can be replaced. There is no vocabulary readout.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
llama_model* model=nullptr;
llama_context* ctx=nullptr;
int width=0, pos=0;
llama_token last=0;
bool measured=false, has_end=false;
std::unordered_map<std::string,int> slots;
std::vector<int> count, patch_index;
float* output=nullptr;
const float* values=nullptr;
std::string error;
ggml_backend_dev_t cpu_only[2]={nullptr,nullptr};

bool callback(ggml_tensor* t,bool ask,void*) {
    if (!measured) return !ask;
    auto it=slots.find(t->name);
    if (it==slots.end()) return !ask;
    if (ask) return true;
    int i=it->second;
    if (++count[i]!=1 || t->type!=GGML_TYPE_F32 || ggml_nelements(t)!=width ||
        !ggml_is_contiguous(t) || t->buffer==nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
        error=std::string("Wrong shape, backend or duplicate at ")+t->name; return false;
    }
    size_t bytes=size_t(width)*sizeof(float);
    if (patch_index[i]>=0) ggml_backend_tensor_set(t,values+size_t(patch_index[i])*width,0,bytes);
    ggml_backend_tensor_get(t,output+size_t(i)*width,0,bytes);
    return true;
}
}
extern "C" {
const char* er_error(){return error.c_str();}
int er_open(const char* path,const char* libs,int nt,int n,const char** names) try {
    ggml_backend_load_all_from_path(libs);
    cpu_only[0]=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_only[0]) throw std::runtime_error("CPU backend not found");
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;mp.devices=cpu_only;
    model=llama_model_load_from_file(path,mp); if (!model) throw std::runtime_error("Model load failed");
    width=llama_model_n_embd(model);
    for (int i=0;i<n;++i) slots.emplace(names[i],i);
    count.resize(n);patch_index.resize(n);
    auto cp=llama_context_default_params();
    cp.n_ctx=2048;cp.n_batch=128;cp.n_ubatch=32;cp.n_threads=nt;cp.n_threads_batch=nt;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.kv_unified=false;
    cp.offload_kqv=false;cp.op_offload=false;
    cp.cb_eval=callback;ctx=llama_init_from_model(model,cp);
    if (!ctx) throw std::runtime_error("CPU context load failed");
    return width;
} catch (const std::exception& e){error=e.what();return -1;}
int er_prefix(const int32_t* ids,int n) try {
    if (!ctx || n<2) throw std::runtime_error("No context or prompt");
    measured=false;has_end=false;pos=n-1;last=ids[pos];
    llama_memory_clear(llama_get_memory(ctx),true);
    for (int i=0;i<pos;i+=128) {
        auto batch=llama_batch_get_one(const_cast<int32_t*>(ids+i),std::min(128,pos-i));
        if (llama_decode(ctx,batch)!=0) throw std::runtime_error("Prefix decode failed");
    }
    return 0;
} catch (const std::exception& e){error=e.what();return -1;}
int er_run(const int* patch_ids,int np,const float* patch_values,float* rows) try {
    if (has_end && !llama_memory_seq_rm(llama_get_memory(ctx),0,pos,-1)) throw std::runtime_error("Cannot release the previous endpoint");
    has_end=false;error.clear();std::fill(count.begin(),count.end(),0);std::fill(patch_index.begin(),patch_index.end(),-1);
    for(int j=0;j<np;++j){int i=patch_ids[j]; if(i<0 || i>=int(count.size()) || patch_index[i]>=0) throw std::runtime_error("Invalid replacement");patch_index[i]=j;}
    values=patch_values;output=rows;measured=true;
    auto batch=llama_batch_get_one(&last,1);llama_pos last_pos=pos;batch.pos=&last_pos;
    int rc=llama_decode(ctx,batch);llama_synchronize(ctx);measured=false;
    if (!error.empty()) return -1;
    if (rc!=0) throw std::runtime_error("Endpoint decode failed: "+std::to_string(rc));
    for(auto& e:slots) if(count[e.second]!=1) throw std::runtime_error("Missing named activation: "+e.first);
    has_end=true;return 0;
} catch (const std::exception& e){measured=false;error=e.what();return -1;}
void er_close(){measured=false;if(ctx)llama_free(ctx);if(model)llama_model_free(model);ctx=nullptr;model=nullptr;}
}
