#include <chrono>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

using ll = long long;
constexpr int TILE_X = 2048;
constexpr int TILE_Y = 2;

using namespace std;

__global__ void convolution(const ll* __restrict__ img,
                            const ll* __restrict__ filter, ll* __restrict__ out,
                            ll H, ll W, ll R, ll S)
{
    extern __shared__ ll shm[];

    ll bid = blockIdx.x;
    ll tid = threadIdx.x;
    ll idx = bid * blockDim.x + tid;

    if (idx >= H * W)
    {
        return;
    }

    if (tid < R * S)
    {
        shm[tid] = filter[tid];
    }
    __syncthreads();

    ll abs_y = idx / W;
    ll abs_x = idx % W;

    ll halo_x = R / 2;
    ll halo_y = S / 2;

    ll acc = 0;

    for (ll ry = 0; ry < R; ry++)
    {
        for (ll rx = 0; rx < S; rx++)
        {
            ll iy = (ry - halo_y) + abs_y;
            ll ix = (rx - halo_x) + abs_x;

            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            {
                acc += img[iy * W + ix] * shm[ry * S + rx];
            }
        }
    }
    out[abs_y * W + abs_x] = acc;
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
    ll blocks = (H * W + threads - 1) / threads;

    convolution<<<blocks, threads, R * S * sizeof(ll), stream[0]>>>(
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