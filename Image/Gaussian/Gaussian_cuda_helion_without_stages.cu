#include <chrono>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

using ll = std::int32_t;
constexpr int TILE_X = 2048;
constexpr int TILE_Y = 2;

using namespace std;

__global__ void convolution(const ll *__restrict__ img,
                            const ll *__restrict__ filt, ll *__restrict__ out,
                            const ll H, const ll W, const ll R, const ll S)
{
    const ll num_blocks_0 = (H + TILE_Y - 1) / TILE_Y;
    const ll pid = blockIdx.x;
    const ll pid_0 = pid % num_blocks_0;
    const ll pid_1 = pid / num_blocks_0;

    const ll HALO_Y = R / 2;
    const ll HALO_X = S / 2;

    const ll offset_y = pid_0 * TILE_Y;
    const ll offset_x = pid_1 * TILE_X;

    const ll tid = threadIdx.x;
    const ll lane = tid & 31;
    const ll warp_id = tid >> 5;

    constexpr ll outputs_per_tile = TILE_Y * TILE_X;
    constexpr ll outputs_per_warp = outputs_per_tile / 32;
    constexpr ll outputs_per_lane = outputs_per_warp / 32;
    static_assert(outputs_per_tile == 4096, "expected 4096 outputs per tile");
    static_assert(outputs_per_warp * 32 == outputs_per_tile, "");
    static_assert(outputs_per_lane * 32 == outputs_per_warp, "");

    ll base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane;

#pragma unroll
    for (ll k = 0; k < outputs_per_lane; ++k)
    {
        ll flat_idx = base_flat + k;

        if (flat_idx >= outputs_per_tile)
            continue;

        ll ty = flat_idx / TILE_X;
        ll tx = flat_idx % TILE_X;

        ll y = offset_y + ty;
        ll x = offset_x + tx;

        const bool invalid = (y < 0 || y >= H || x < 0 || x >= W);
        if (invalid)
        {
            continue;
        }

        ll acc = 0;

// #pragma unroll
        for (ll ry = 0; ry < R; ++ry)
        {
// #pragma unroll
            for (ll rx = 0; rx < S; ++rx)
            {
                ll sy = y + ry - HALO_Y;
                ll sx = x + rx - HALO_X;

                if (sy >= 0 && sy < H && sx >= 0 && sx < W)
                {
                    ll pix = __ldg(&img[sy * W + sx]);
                    ll f = __ldg(&filt[ry * S + rx]);
                    acc += pix * f;
                }
            }
        }

        out[y * W + x] = acc;
    }
}

int main(int argc, char *argv[])
{
    ll image_dim_X = 512;
    ll image_dim_Y = 512;
    ll filter_dim_X = 5;
    ll filter_dim_Y = 5;
    string output;

    static option long_opt[] = {{"image_dim_X", required_argument, 0, 'x'},
                                {"image_dim_Y", required_argument, 0, 'y'},
                                {"filter_dim_X", required_argument, 0, 'r'},
                                {"filter_dim_Y", required_argument, 0, 's'},
                                {"output", required_argument, 0, 'o'},
                                {0, 0, 0, 0}};

    int opt;
    int option_index = 0;

    while ((opt = getopt_long(argc, argv, "", long_opt, &option_index)) != -1)
    {
        switch (opt)
        {
        case 'x':
            image_dim_X = std::atoi(optarg);
            break;
        case 'y':
            image_dim_Y = std::atoi(optarg);
            break;
        case 'r':
            filter_dim_X = std::atoi(optarg);
            break;
        case 's':
            filter_dim_Y = std::atoi(optarg);
            break;
        case 'o':
            output = string(optarg);
            break;
        default:
            cerr << "Invalid argument\n";
            return 1;
        }
    }

    ll H = image_dim_Y;
    ll W = image_dim_X;
    ll R = filter_dim_Y;
    ll S = filter_dim_X;

    vector<ll> img(H * W);
    vector<ll> filt(R * S);

    mt19937 gen(42);
    uniform_int_distribution<int> dist(0, 255);

    for (ll i = 0; i < img.size(); i++)
    {
        img[i] = dist(gen);
    }

    for (ll i = 0; i < filt.size(); i++)
    {
        filt[i] = dist(gen);
    }

    ll *d_img, *d_filt, *d_out;
    auto start = chrono::high_resolution_clock::now();

    constexpr int n_stream = 3;

    cudaStream_t stream[n_stream];

    for (ll i = 0; i < n_stream; i++)
    {
        cudaStreamCreate(&stream[i]);
    }

    cudaMallocAsync(&d_img, H * W * sizeof(ll), stream[0]);
    cudaMallocAsync(&d_filt, R * S * sizeof(ll), stream[1]);
    cudaMallocAsync(&d_out, H * W * sizeof(ll), stream[2]);

    cudaMemcpyAsync(d_img,
                    img.data(),
                    H * W * sizeof(ll),
                    cudaMemcpyHostToDevice,
                    stream[0]);
    cudaMemcpyAsync(d_filt,
                    filt.data(),
                    R * S * sizeof(ll),
                    cudaMemcpyHostToDevice,
                    stream[1]);

    for (ll i = 0; i < n_stream; i++)
    {
        cudaStreamSynchronize(stream[i]);
    }

    constexpr ll threads = 1024;
    int num_blocks_0 = (H + TILE_Y - 1) / TILE_Y;
    int num_blocks_1 = (W + TILE_X - 1) / TILE_X;
    int blocks = num_blocks_0 * num_blocks_1;

    convolution<<<blocks, threads, 0, stream[0]>>>(
        d_img, d_filt, d_out, H, W, R, S);

    vector<ll> conv(H * W);
    cudaMemcpyAsync(conv.data(),
                    d_out,
                    H * W * sizeof(ll),
                    cudaMemcpyDeviceToHost,
                    stream[0]);

    cudaStreamSynchronize(stream[0]);

    cudaFreeAsync(d_img, stream[0]);
    cudaFreeAsync(d_filt, stream[1]);
    cudaFreeAsync(d_out, stream[2]);

    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::microseconds>(end - start);
    cout << "Execution time: " << duration.count() << " microseconds\n";

    if (output.empty())
    {
        return 0;
    }

    ofstream out(output);
    for (ll i = 0; i < H; i++)
    {
        for (ll j = 0; j < W; j++)
        {
            out << conv[i * W + j];
            if (j != W - 1)
            {
                out << " ";
            }
        }
        out << "\n";
    }
    out.close();

    out.open("input_image.txt");
    for (ll i = 0; i < H; i++)
    {
        for (ll j = 0; j < W; j++)
        {
            out << img[i * W + j];
            if (j != W - 1)
            {
                out << " ";
            }
        }
        out << "\n";
    }
    out.close();

    out.open("input_filter.txt");
    for (ll i = 0; i < R; i++)
    {
        for (ll j = 0; j < S; j++)
        {
            out << filt[i * S + j];
            if (j != S - 1)
            {
                out << " ";
            }
        }
        out << "\n";
    }
    out.close();
}