// Minimal standalone CUDA demo: ARP update kernel
// Compile & run:  nvcc -O3 arp_grid.cu -o arp_grid && ./arp_grid

#include <cstdio>
#include <cmath>

__global__ void arp_step(
    const float* __restrict__ S,  // source/activity field (H×W)
    float* __restrict__ G,        // conductance field (H×W)
    int H, int W,
    float alpha, float mu, float dt, float D,
    int iters)
{
    extern __shared__ float tile[];
    const int r0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int c0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = threadIdx.y, tx = threadIdx.x;
    const int BY = blockDim.y, BX = blockDim.x;
    const int shW = BX + 2, shH = BY + 2;
    
    auto idx = [&](int r, int c) { return r * W + c; };
    float* shG = tile;
    
    for (int it = 0; it < iters; ++it) {
        int r = min(max(r0, 0), H - 1);
        int c = min(max(c0, 0), W - 1);
        float g = (r0 < H && c0 < W) ? G[idx(r0, c0)] : 0.0f;
        
        // Load center + halo into shared memory
        shG[(ty + 1) * shW + (tx + 1)] = g;
        
        if (tx == 0)
            shG[(ty + 1) * shW + 0] = G[idx(r, max(c - 1, 0))];
        if (tx == BX - 1)
            shG[(ty + 1) * shW + (BX + 1)] = G[idx(r, min(c + 1, W - 1))];
        if (ty == 0)
            shG[0 * shW + (tx + 1)] = G[idx(max(r - 1, 0), c)];
        if (ty == BY - 1)
            shG[(BY + 1) * shW + (tx + 1)] = G[idx(min(r + 1, H - 1), c)];
        
        // Corners
        if (tx == 0 && ty == 0)
            shG[0 * shW + 0] = G[idx(max(r - 1, 0), max(c - 1, 0))];
        if (tx == BX - 1 && ty == 0)
            shG[0 * shW + (BX + 1)] = G[idx(max(r - 1, 0), min(c + 1, W - 1))];
        if (tx == 0 && ty == BY - 1)
            shG[(BY + 1) * shW + 0] = G[idx(min(r + 1, H - 1), max(c - 1, 0))];
        if (tx == BX - 1 && ty == BY - 1)
            shG[(BY + 1) * shW + (BX + 1)] = G[idx(min(r + 1, H - 1), min(c + 1, W - 1))];
        
        __syncthreads();
        
        if (r0 < H && c0 < W) {
            float gC = shG[(ty + 1) * shW + (tx + 1)];
            float gL = shG[(ty + 1) * shW + (tx)];
            float gR = shG[(ty + 1) * shW + (tx + 2)];
            float gU = shG[(ty)*shW + (tx + 1)];
            float gD = shG[(ty + 2) * shW + (tx + 1)];
            
            float lap = gL + gR + gU + gD - 4.0f * gC;
            float s = fabsf(S[idx(r0, c0)]);
            
            // ARP: dG/dt = alpha*|S| - mu*G + D*laplacian(G)
            gC = fmaxf(gC + dt * (alpha * s - mu * gC + D * lap), 0.0f);
            G[idx(r0, c0)] = gC;
        }
        __syncthreads();
    }
}

int main() {
    const int H = 512, W = 512;
    const float alpha = 0.05f, mu = 0.01f, dt = 0.5f, D = 0.1f;
    const int iters_per_launch = 20, epochs = 50;
    
    size_t bytes = H * W * sizeof(float);
    float *hS = new float[H * W], *hG = new float[H * W];
    
    // Create activity field: two Gaussians
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float dr1 = r - 128, dc1 = c - 160;
            float dr2 = r - 380, dc2 = c - 360;
            float s1 = expf(-(dr1 * dr1 + dc1 * dc1) / 400.0f);
            float s2 = expf(-(dr2 * dr2 + dc2 * dc2) / 900.0f);
            hS[r * W + c] = s1 + 0.8f * s2;
            hG[r * W + c] = 0.0f;
        }
    }
    
    float *dS, *dG;
    cudaMalloc(&dS, bytes);
    cudaMalloc(&dG, bytes);
    cudaMemcpy(dS, hS, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dG, hG, bytes, cudaMemcpyHostToDevice);
    
    dim3 block(16, 16);
    dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
    size_t shmem = (block.x + 2) * (block.y + 2) * sizeof(float);
    
    printf("========================================\n");
    printf("ARP CUDA Kernel Demo\n");
    printf("========================================\n");
    printf("Grid: %d×%d\n", H, W);
    printf("Parameters: α=%.3f, μ=%.3f, Δt=%.2f, D=%.2f\n", alpha, mu, dt, D);
    printf("Running %d epochs (%d iterations each)...\n\n", epochs, iters_per_launch);
    
    for (int epoch = 0; epoch < epochs; ++epoch) {
        arp_step<<<grid, block, shmem>>>(dS, dG, H, W, alpha, mu, dt, D, iters_per_launch);
        cudaDeviceSynchronize();
        
        if (epoch % 10 == 0) {
            cudaMemcpy(hG, dG, bytes, cudaMemcpyDeviceToHost);
            double avg = 0.0;
            for (int i = 0; i < H * W; ++i)
                avg += hG[i];
            avg /= (H * W);
            printf("Epoch %3d: G_mean=%.6f\n", epoch, avg);
        }
    }
    
    cudaMemcpy(hG, dG, bytes, cudaMemcpyDeviceToHost);
    double avg = 0.0, mx = 0.0;
    for (int i = 0; i < H * W; ++i) {
        avg += hG[i];
        mx = fmax(mx, hG[i]);
    }
    avg /= (H * W);
    
    printf("\nFinal conductance field:\n");
    printf("  Mean: %.6f\n", avg);
    printf("  Max:  %.6f\n", mx);
    
    cudaFree(dS);
    cudaFree(dG);
    delete[] hS;
    delete[] hG;
    
    return 0;
}
