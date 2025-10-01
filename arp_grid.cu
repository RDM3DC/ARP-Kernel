// nvcc -O3 arp_grid.cu -o arp_grid && ./arp_grid
#include <cstdio>
#include <cmath>

__global__ void arp_step(
    const float* __restrict__ I,  // |I| "activity" field (H×W)
    float* __restrict__ G,        // conductance field (H×W)
    int H, int W,
    float alpha, float mu, float dt,
    float diff,                   // Laplacian coeff (0 to disable)
    int iters)
{
    extern __shared__ float tile[]; // shared mem for 2D block + halo
    // Layout helpers
    auto idx = [&](int r, int c){ return r*W + c; };

    const int r0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int c0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = threadIdx.y, tx = threadIdx.x;
    const int BY = blockDim.y, BX = blockDim.x;

    // Shared tiling with 1‑cell halo
    const int shW = BX + 2, shH = BY + 2;
    float* shG = tile;

    for (int it = 0; it < iters; ++it) {
        // load with clamped boundary
        int r = min(max(r0, 0), H-1);
        int c = min(max(c0, 0), W-1);
        float g = (r0 < H && c0 < W) ? G[idx(r0,c0)] : 0.0f;

        // center
        shG[(ty+1)*shW + (tx+1)] = g;

        // halos (threads at borders pull neighbors)
        if (tx == 0)   shG[(ty+1)*shW + 0]      = G[idx(r, max(c-1,0))];
        if (tx == BX-1)shG[(ty+1)*shW + (BX+1)] = G[idx(r, min(c+1,W-1))];
        if (ty == 0)   shG[0*shW      + (tx+1)] = G[idx(max(r-1,0), c)];
        if (ty == BY-1)shG[(BY+1)*shW + (tx+1)] = G[idx(min(r+1,H-1), c)];

        // corners (cheap & good enough)
        if (tx==0 && ty==0)         shG[0*shW + 0]             = G[idx(max(r-1,0), max(c-1,0))];
        if (tx==BX-1 && ty==0)      shG[0*shW + (BX+1)]        = G[idx(max(r-1,0), min(c+1,W-1))];
        if (tx==0 && ty==BY-1)      shG[(BY+1)*shW + 0]        = G[idx(min(r+1,H-1), max(c-1,0))];
        if (tx==BX-1 && ty==BY-1)   shG[(BY+1)*shW + (BX+1)]   = G[idx(min(r+1,H-1), min(c+1,W-1))];

        __syncthreads();

        if (r0 < H && c0 < W) {
            float gC = shG[(ty+1)*shW + (tx+1)];
            float lap = 0.0f;
            if (diff > 0.0f) {
                float gL = shG[(ty+1)*shW + (tx)];
                float gR = shG[(ty+1)*shW + (tx+2)];
                float gU = shG[(ty)*shW     + (tx+1)];
                float gD = shG[(ty+2)*shW   + (tx+1)];
                lap = (gL + gR + gU + gD - 4.0f*gC);
            }
            float It = fabsf(I[idx(r0,c0)]);
            float dG = alpha*It - mu*gC + diff*lap;
            gC = gC + dt*dG;
            gC = fmaxf(gC, 0.0f); // keep non‑negative
            G[idx(r0,c0)] = gC;
        }
        __syncthreads();
    }
}

int main() {
    const int H=512, W=512;
    const float alpha=0.05f, mu=0.01f, dt=0.5f, diff=0.1f;
    const int iters_per_launch=20, launches=50;

    size_t bytes = H*W*sizeof(float);
    float *hI = new float[H*W], *hG = new float[H*W];

    // Build a simple activity: two "sources" (you can swap for your data)
    for (int r=0; r<H; ++r){
        for (int c=0; c<W; ++c){
            float dr1=r-128, dc1=c-160;
            float dr2=r-380, dc2=c-360;
            float I1 = expf(-(dr1*dr1+dc1*dc1)/(2*400.0f));
            float I2 = expf(-(dr2*dr2+dc2*dc2)/(2*900.0f));
            hI[r*W+c] = I1 + 0.8f*I2;
            hG[r*W+c] = 0.0f;
        }
    }

    float *dI, *dG;
    cudaMalloc(&dI, bytes);
    cudaMalloc(&dG, bytes);
    cudaMemcpy(dI, hI, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dG, hG, bytes, cudaMemcpyHostToDevice);

    dim3 block(16,16);
    dim3 grid( (W+block.x-1)/block.x, (H+block.y-1)/block.y );
    size_t shmem = (block.x+2)*(block.y+2)*sizeof(float);

    for (int k=0; k<launches; ++k) {
        arp_step<<<grid, block, shmem>>>(dI, dG, H, W, alpha, mu, dt, diff, iters_per_launch);
        cudaDeviceSynchronize();
    }
    cudaMemcpy(hG, dG, bytes, cudaMemcpyDeviceToHost);

    // Quick sanity print: average and a few samples
    double avg=0; for(int i=0;i<H*W;++i) avg += hG[i]; avg /= (H*W);
    printf("G mean = %.6f\n", (float)avg);
    for (int i=0;i<5;++i) printf("G[%d]=%.6f\n", i*(W+1), hG[i*(W+1)]);

    cudaFree(dI); cudaFree(dG); delete[] hI; delete[] hG;
    return 0;
}
