// Run with the first Unsloth GGUF shard and a matching Hierophant LoRA.
// Test the actual nc_linear path with synthetic BF16 base weights and a CPU reference.
#include "nc_lora.hpp"
#include "nc_kernels.cuh"
#include <random>

using namespace strata::nemochonk;
#define GPU(call) do { auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: nc_lora_test MODEL.gguf ADAPTER.gguf\n"); return 2; }
    NcGgufDir base;
    NcLoraAdapter adapter;
    std::string err;
    if (!base.open(argv[1], err) || !adapter.load(base, argv[2], 1, err)) {
        std::fprintf(stderr, "%s\n", err.c_str()); return 1;
    }
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 1;
    std::mt19937 rng(173);
    std::uniform_real_distribution<float> dist(-1, 1);
    size_t tested = 0, changed = 0;
    double worst = 0;
    for (const auto& entry : adapter.pairs) {
        const auto& p = entry.second;
        const int K = p.k, N = p.n, R = p.rank;
        NcLinearWeight W;
        W.K = K; W.N = N;
        __nv_bfloat16 *x, *y;
        float* ab;
        GPU(cudaMalloc((void**)&x, 9*K*2));
        GPU(cudaMalloc((void**)&y, 9*N*2));
        GPU(cudaMalloc((void**)&W.bf16, size_t(K)*N*2));
        GPU(cudaMalloc((void**)&ab, (p.a.size()+p.b.size())*4));
        GPU(cudaMemcpy(ab, p.a.data(), p.a.size()*4, cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(ab+p.a.size(), p.b.data(), p.b.size()*4, cudaMemcpyHostToDevice));
        std::vector<uint16_t> in(9*K), out(9*N), ref(9*N);
        for (auto& v : in) v = nc_dq::f32_to_bf16_rn(dist(rng));
        GPU(cudaMemcpy(x, in.data(), in.size()*2, cudaMemcpyHostToDevice));
        GPU(cudaMemset(W.bf16, 0, size_t(K)*N*2));
        // A nonzero first row catches replacement instead of addition.
        GPU(cudaMemcpy(W.bf16, in.data(), K*2, cudaMemcpyHostToDevice));
        for (int M : {1, 9}) {
            W.lora_ab = nullptr;
            nc_linear(handle, x, W, y, M, nullptr, nullptr);
            GPU(cudaMemcpy(ref.data(), y, M*N*2, cudaMemcpyDeviceToHost));
            W.lora_ab = ab; W.lora_rank = R;
            for (float scale : {1.f, 0.5f}) {
                W.lora_scale = scale*p.scale;
                nc_linear(handle, x, W, y, M, nullptr, nullptr);
                GPU(cudaMemcpy(out.data(), y, M*N*2, cudaMemcpyDeviceToHost));
                double diff2 = 0, norm2 = 0;
                for (int t = 0; t < M; ++t) {
                    std::vector<double> dot(R);
                    for (int j = 0; j < R; ++j)
                        for (int k = 0; k < K; ++k)
                            dot[j] += double(p.a[j*K+k])*nc_dq::bf16_to_f32(in[t*K+k]);
                    for (int n = 0; n < N; ++n) {
                        double expected = nc_dq::bf16_to_f32(ref[t*N+n]);
                        for (int j = 0; j < R; ++j) expected += W.lora_scale*dot[j]*p.b[n*R+j];
                        const double delta = nc_dq::bf16_to_f32(out[t*N+n])-expected;
                        diff2 += delta*delta;
                        if (n == 0) {
                            if (std::abs(delta) > 0.004*std::abs(expected) + 1e-6) return 1;
                            diff2 -= delta*delta;
                        } else {
                            norm2 += expected*expected;
                        }
                        changed += out[t*N+n] != ref[t*N+n];
                    }
                }
                const double rel = std::sqrt(diff2 / std::max(norm2, 1e-30));
                if (!(rel < 0.005)) {
                    std::fprintf(stderr, "FAIL %s M=%d scale=%g relative error %g\n",entry.first.c_str(),M,scale,rel);
                    return 1;
                }
                worst = std::max(worst, rel);
                ++tested;
            }
        }
        GPU(cudaFree(ab)); GPU(cudaFree(x)); GPU(cudaFree(y)); GPU(cudaFree(W.bf16));
    }
    cublasDestroy(handle);
    std::printf("cases=%zu changed=%zu worst_relative_L2=%g\n", tested, changed, worst);
    return changed ? 0 : 1;
}
