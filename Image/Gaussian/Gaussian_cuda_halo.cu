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
constexpr int TILE_X = 32;
constexpr int TILE_Y = 32;
constexpr ll threads = 1024;

using namespace std;

__constant__ ll block_filt[1024];

__global__ void convolution(const ll *__restrict__ img, ll *__restrict__ out,
                            ll H, ll W, ll R, ll S)
{
    extern __shared__ ll shm[];

    ll halo_x = S / 2;
    ll halo_y = R / 2;

    ll *block_img = shm;

    ll bid_x = blockIdx.x;
    ll bid_y = blockIdx.y;
    ll tid = threadIdx.x;

    ll start_x = bid_x * TILE_X;
    ll start_y = bid_y * TILE_Y;

    for (ll i = tid; i < (TILE_X + 2 * halo_x) * (TILE_Y + 2 * halo_y);
         i += threads)
    {
        ll x_offset = i % (TILE_X + 2 * halo_x);
        ll y_offset = i / (TILE_X + 2 * halo_x);

        ll img_x = start_x + x_offset - halo_x;
        ll img_y = start_y + y_offset - halo_y;

        // if (img_x < W && img_y < H && img_x >= 0 && img_y >= 0)
        // {
        //     block_img[i] = img[img_y * W + img_x];
        // }
        // else
        // {
        //     block_img[i] = 0;
        // }

        ll valid = (img_x < W && img_y < H && img_x >= 0 && img_y >= 0);
        ll cx = max(0, min(img_x, W - 1));
        ll cy = max(0, min(img_y, H - 1));
        block_img[i] = img[cy * W + cx] * valid;
    }

    __syncthreads();

    for (ll i = tid; i < TILE_X * TILE_Y; i += threads)
    {
        ll x_offset = i % TILE_X;
        ll y_offset = i / TILE_X;

        ll img_x = start_x + x_offset;
        ll img_y = start_y + y_offset;

        if (img_x < W && img_y < H)
        {
            ll acc = 0;

            for (ll ry = 0; ry < R; ry++)
            {
                for (ll rx = 0; rx < S; rx++)
                {
                    ll iy = ry + y_offset;
                    ll ix = rx + x_offset;

                    acc += block_img[iy * (TILE_X + 2 * halo_x) + ix] *
                           block_filt[ry * S + rx];
                }
            }
            out[img_y * W + img_x] = acc;
        }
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

    ll *d_img, *d_out;
    auto start = chrono::high_resolution_clock::now();

    constexpr int n_stream = 2;

    cudaStream_t stream[n_stream];

    for (ll i = 0; i < n_stream; i++)
    {
        cudaStreamCreate(&stream[i]);
    }

    cudaMallocAsync(&d_img, H * W * sizeof(ll), stream[0]);
    cudaMallocAsync(&d_out, H * W * sizeof(ll), stream[1]);

    cudaMemcpyAsync(d_img,
                    img.data(),
                    H * W * sizeof(ll),
                    cudaMemcpyHostToDevice,
                    stream[0]);

    cudaMemcpyToSymbolAsync(block_filt,
                            filt.data(),
                            R * S * sizeof(ll),
                            0,
                            cudaMemcpyHostToDevice,
                            stream[1]);

    for (ll i = 0; i < n_stream; i++)
    {
        cudaStreamSynchronize(stream[i]);
    }

    ll blocks_y = (H + TILE_Y - 1) / TILE_Y;
    ll blocks_x = (W + TILE_X - 1) / TILE_X;

    dim3 blocks = {static_cast<std::uint32_t>(blocks_x),
                   static_cast<std::uint32_t>(blocks_y)};
    ll halo_x = S / 2;
    ll halo_y = R / 2;
    auto shared_mem_size =
        (TILE_X + 2 * halo_x) * (TILE_Y + 2 * halo_y) * sizeof(ll);

    convolution<<<blocks, threads, shared_mem_size, stream[0]>>>(
        d_img, d_out, H, W, R, S);

    vector<ll> conv(H * W);
    cudaMemcpyAsync(conv.data(),
                    d_out,
                    H * W * sizeof(ll),
                    cudaMemcpyDeviceToHost,
                    stream[0]);

    cudaStreamSynchronize(stream[0]);

    cudaFreeAsync(d_img, stream[0]);
    cudaFreeAsync(d_out, stream[1]);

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