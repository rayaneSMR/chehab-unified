// Stand-in for CUDA, for tests/test_heongpu_plan_code.py: one queue, everything done at once.
#pragma once
#include <cstddef>
#include <memory>
#include <set>
#include <vector>
struct cudaEvent { std::vector<std::shared_ptr<bool>> loads; bool of_copies = false; };
using cudaEvent_t = cudaEvent*;
using cudaStream_t = int;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaStreamDefault = 0, cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2;
inline std::vector<std::shared_ptr<bool>> stub_loads;      // loads on the second stream, not yet in an event
inline bool stub_ordered = false;                          // the second stream waited for the first
inline const char* cudaGetErrorString(cudaError_t) { return "error"; }
inline std::vector<std::shared_ptr<bool>> stub_stores;     // copies to the CPU that nothing has waited for yet
inline cudaError_t cudaDeviceSynchronize() { for (auto& s : stub_stores) *s = false; stub_stores.clear(); return 0; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, int) { *s = 7; return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = new cudaEvent; return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    e->of_copies = s != 0;
    if (s) e->loads.swap(stub_loads);
    return 0;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, int) {
    if (s) stub_ordered = !e->of_copies;
    else for (auto& l : e->loads) *l = false;
    return 0;
}
