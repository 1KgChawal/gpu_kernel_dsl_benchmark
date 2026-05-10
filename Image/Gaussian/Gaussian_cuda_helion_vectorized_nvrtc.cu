#include <chrono>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

const char *CUDA_CODE = R"(
#define ll int

__device__ __forceinline__ ll clamp(ll val, ll min_val, ll max_val)
{
    return max(min(val, max_val), min_val);
}

template <ll H, ll W, ll R, ll S>
__global__ void convolution(const ll *__restrict__ img,
                            const ll *__restrict__ filt, ll *__restrict__ out)
{
    __shared__ ll filt_[R * S];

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

    if (tid < R * S)
    {
        filt_[tid] = filt[tid];
    }

    __syncthreads();

    ll base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane;

    // #pragma unroll
    //     for (ll k = 0; k < outputs_per_lane; ++k)
    //     {
    ll flat_idx_0 = base_flat + 0;
    // ll flat_idx_1 = base_flat + 1;
    // ll flat_idx_2 = base_flat + 2;
    // ll flat_idx_3 = base_flat + 3;

    // if (flat_idx >= outputs_per_tile)
    //     continue;

    const bool outBound_0 = flat_idx_0 >= outputs_per_tile;
    // const bool outBound_1 = flat_idx_1 >= outputs_per_tile;
    // const bool outBound_2 = flat_idx_2 >= outputs_per_tile;
    // const bool outBound_3 = flat_idx_3 >= outputs_per_tile;

    ll ty_0 = flat_idx_0 / TILE_X;
    // ll ty_1 = flat_idx_1 / TILE_X;
    ll ty_1 = ty_0;
    // ll ty_2 = flat_idx_2 / TILE_X;
    ll ty_2 = ty_0;
    // ll ty_3 = flat_idx_3 / TILE_X;
    ll ty_3 = ty_0;

    ll tx_0 = flat_idx_0 % TILE_X;
    // ll tx_1 = flat_idx_1 % TILE_X;
    ll tx_1 = tx_0 + 1;
    // ll tx_2 = flat_idx_2 % TILE_X;
    ll tx_2 = tx_0 + 2;
    // ll tx_3 = flat_idx_3 % TILE_X;
    ll tx_3 = tx_0 + 3;

    ll y_0 = offset_y + ty_0;
    ll y_1 = offset_y + ty_1;
    ll y_2 = offset_y + ty_2;
    ll y_3 = offset_y + ty_3;

    ll x_0 = offset_x + tx_0;
    ll x_1 = offset_x + tx_1;
    ll x_2 = offset_x + tx_2;
    ll x_3 = offset_x + tx_3;

    const bool invalid_0 =
        (y_0 < 0 || y_0 >= H || x_0 < 0 || x_0 >= W) || outBound_0;
    // const bool invalid_1 =
    //     (y_1 < 0 || y_1 >= H || x_1 < 0 || x_1 >= W) || outBound_1;
    const bool invalid_1 = invalid_0;
    // const bool invalid_2 =
    //     (y_2 < 0 || y_2 >= H || x_2 < 0 || x_2 >= W) || outBound_2;
    const bool invalid_2 = invalid_0;
    // const bool invalid_3 =
    //     (y_3 < 0 || y_3 >= H || x_3 < 0 || x_3 >= W) || outBound_3;
    const bool invalid_3 = invalid_0;

    // if (invalid)
    // {
    //     continue;
    // }

    ll acc_0 = 0;
    ll acc_1 = 0;
    ll acc_2 = 0;
    ll acc_3 = 0;

    for (ll ry = 0; ry < R; ++ry)
    {
        ll sy_0 = y_0 + ry - HALO_Y;
        ll sy_1 = y_1 + ry - HALO_Y;
        ll sy_2 = y_2 + ry - HALO_Y;
        ll sy_3 = y_3 + ry - HALO_Y;

        for (ll rx = 0; rx < S; ++rx)
        {
            ll sx_0 = x_0 + rx - HALO_X;
            ll sx_1 = x_1 + rx - HALO_X;
            ll sx_2 = x_2 + rx - HALO_X;
            ll sx_3 = x_3 + rx - HALO_X;

            // if (sy >= 0 && sy < H && sx >= 0 && sx < W)
            // {
            //     ll pix = __ldg(&img[sy * W + sx]);
            //     ll f = __ldg(&filt[ry * S + rx]);
            //     acc += pix * f;
            // }

            const bool valid_0 =
                (sy_0 >= 0 && sy_0 < H && sx_0 >= 0 && sx_0 < W) & (!invalid_0);
            const bool valid_1 =
                (sy_1 >= 0 && sy_1 < H && sx_1 >= 0 && sx_1 < W) & (!invalid_1);
            const bool valid_2 =
                (sy_2 >= 0 && sy_2 < H && sx_2 >= 0 && sx_2 < W) & (!invalid_2);
            const bool valid_3 =
                (sy_3 >= 0 && sy_3 < H && sx_3 >= 0 && sx_3 < W) & (!invalid_3);

            // ll pix_0 = (valid_0) ? img[sy_0 * W + sx_0] : 0;
            // ll pix_1 = (valid_1) ? img[sy_1 * W + sx_1] : 0;
            // ll pix_2 = (valid_2) ? img[sy_2 * W + sx_2] : 0;
            // ll pix_3 = (valid_3) ? img[sy_3 * W + sx_3] : 0;

            ll idxc_0 = clamp(sy_0, 0LL, H - 1) * W + clamp(sx_0, 0LL, W - 1);
            ll idxc_1 = clamp(sy_1, 0LL, H - 1) * W + clamp(sx_1, 0LL, W - 1);
            ll idxc_2 = clamp(sy_2, 0LL, H - 1) * W + clamp(sx_2, 0LL, W - 1);
            ll idxc_3 = clamp(sy_3, 0LL, H - 1) * W + clamp(sx_3, 0LL, W - 1);

            ll pix_0 = valid_0 * img[idxc_0];
            ll pix_1 = valid_1 * img[idxc_1];
            ll pix_2 = valid_2 * img[idxc_2];
            ll pix_3 = valid_3 * img[idxc_3];

            ll f = filt_[ry * S + rx];

            acc_0 += pix_0 * f;
            acc_1 += pix_1 * f;
            acc_2 += pix_2 * f;
            acc_3 += pix_3 * f;
        }
    }

    // out[y * W + x] = acc;

    // if (!invalid_0)
    //     out[y_0 * W + x_0] = acc_0;
    // if (!invalid_1)
    //     out[y_1 * W + x_1] = acc_1;
    // if (!invalid_2)
    //     out[y_2 * W + x_2] = acc_2;
    // if (!invalid_3)
    //     out[y_3 * W + x_3] = acc_3;

    // }

    ll *out_ptr = out + y_0 * W + x_0;
    if (!invalid_0)
    {
        reinterpret_cast<int4 *>(out_ptr)[0] =
            make_int4(acc_0, acc_1, acc_2, acc_3);
    }
})";

using ll = std::int32_t;
constexpr int TILE_X = 2048;
constexpr int TILE_Y = 2;
constexpr int ALLIGNMENT = 16;

using namespace std;

inline void checkCudaError(cudaError_t err, const char *file, int line)
{
    if (err != cudaSuccess)
    {
        cerr << "CUDA error at " << file << ":" << line << ": "
             << cudaGetErrorString(err) << endl;

        exit(1);
    }
}

inline void checkNvrtcError(nvrtcResult err, const char *file, int line)
{
    if (err != NVRTC_SUCCESS)
    {
        cerr << "NVRTC error at " << file << ":" << line << ": "
             << nvrtcGetErrorString(err) << endl;

        exit(1);
    }
}

inline void checkcuError(CUresult err, const char *file, int line)
{
    if (err != CUDA_SUCCESS)
    {
        const char *err_str;
        cuGetErrorString(err, &err_str);
        cerr << "CUDA driver API error at " << file << ":" << line << ": "
             << err_str << endl;

        exit(1);
    }
}

#define CHECK_CUDA_ERROR(err) (checkCudaError(err, __FILE__, __LINE__))
#define CHECK_NVRTC_ERROR(err) (checkNvrtcError(err, __FILE__, __LINE__))
#define CHECK_CU_ERROR(err) (checkcuError(err, __FILE__, __LINE__))

void nvrtcKernelLaunch(ll blocks, ll threads, ll shared_mem_size,
                       CUstream &stream, ll H, ll W, ll R, ll S, ll *d_img,
                       ll *d_filt, ll *d_out)
{
    nvrtcProgram prog;
    const char*const headers[] = {
        // "#include <cuda_runtime.h>",
        // "#include <cuda.h>",
        // "#include <cstdint>",
    };
    CHECK_NVRTC_ERROR(nvrtcCreateProgram(&prog,
                                         CUDA_CODE,
                                         "convolution.cu",
                                         sizeof(headers) / sizeof(headers[0]),
                                         headers,
                                         nullptr));

    const char *opts[] = {
        "-arch=sm_86",
        "-Xptxas=-O3",
        "-Xptxas=-v",
        "-lineinfo",
        "-std=c++20",
        "--extra-device-vectorization",
        "-DTILE_X=2048",
        "-DTILE_Y=2",
    };

    string kernel_name = "convolution<" + to_string(H) + ", " + to_string(W) +
                         ", " + to_string(R) + ", " + to_string(S) + ">";
    CHECK_NVRTC_ERROR(nvrtcAddNameExpression(prog, kernel_name.c_str()));
    CHECK_NVRTC_ERROR(
        nvrtcCompileProgram(prog, sizeof(opts) / sizeof(opts[0]), opts));

    size_t log_size;
    CHECK_NVRTC_ERROR(nvrtcGetProgramLogSize(prog, &log_size));
    string log(log_size, '\0');
    CHECK_NVRTC_ERROR(nvrtcGetProgramLog(prog, log.data()));
    if (!log.empty())
    {
        cout << "NVRTC Compilation log:\n" << log << endl;
    }

    size_t ptx_size;
    CHECK_NVRTC_ERROR(nvrtcGetPTXSize(prog, &ptx_size));
    string ptx(ptx_size, '\0');
    CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, ptx.data()));

    {
        ofstream f("kernel_compiled.ptx");
        f << ptx;
        printf("PTX saved to kernel_compiled.ptx\n");
    }

    size_t cubin_size;
    CHECK_NVRTC_ERROR(nvrtcGetCUBINSize(prog, &cubin_size));
    string cubin(cubin_size, '\0');
    CHECK_NVRTC_ERROR(nvrtcGetCUBIN(prog, cubin.data()));

    {
        ofstream f("kernel_compiled.cubin", ios::binary);
        f.write(cubin.data(), cubin.size());
        printf("CUBIN saved to kernel_compiled.cubin\n");
    }

    const char *kernel_name_cstr;
    CHECK_NVRTC_ERROR(
        nvrtcGetLoweredName(prog, kernel_name.c_str(), &kernel_name_cstr));
    kernel_name = string(kernel_name_cstr);

    CUdevice cuDevice;
    CUcontext cuContext;
    CUctxCreateParams params;
    memset(&params, 0, sizeof(CUctxCreateParams));
    CUmodule cuModule;
    CUfunction cuFunction;

    CHECK_CU_ERROR(cuInit(0));
    CHECK_CU_ERROR(cuDeviceGet(&cuDevice, 0));
    CHECK_CU_ERROR(cuDevicePrimaryCtxRetain(&cuContext, cuDevice));
    CHECK_CU_ERROR(cuCtxSetCurrent(cuContext));
    CHECK_CU_ERROR(cuModuleLoadData(&cuModule, cubin.data()));
    CHECK_CU_ERROR(
        cuModuleGetFunction(&cuFunction, cuModule, kernel_name.c_str()));

    void *args[] = {&d_img, &d_filt, &d_out};
    CHECK_CU_ERROR(cuLaunchKernel(cuFunction,
                                  blocks,
                                  1,
                                  1,
                                  threads,
                                  1,
                                  1,
                                  shared_mem_size,
                                  stream,
                                  args,
                                  nullptr));

    CHECK_CU_ERROR(cuModuleUnload(cuModule));
    CHECK_CU_ERROR(cuDevicePrimaryCtxRelease(cuDevice));
    CHECK_NVRTC_ERROR(nvrtcDestroyProgram(&prog));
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

    ll W_adjusted = ((W + ALLIGNMENT - 1) / ALLIGNMENT) * ALLIGNMENT;

    vector<ll> img(H * W), img_adjusted(H * W_adjusted);
    vector<ll> filt(R * S);

    mt19937 gen(42);
    uniform_int_distribution<int> dist(0, 255);

    for (ll i = 0; i < img.size(); i++)
    {
        img[i] = dist(gen);
    }

    for (ll i = 0; i < H; i++)
    {
        for (ll j = 0; j < W_adjusted; j++)
        {
            img_adjusted[i * W_adjusted + j] = (j < W) ? img[i * W + j] : 0;
        }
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
        CHECK_CUDA_ERROR(cudaStreamCreate(&stream[i]));
    }

    constexpr ll threads = 1024;
    ll num_blocks_0 = (H + TILE_Y - 1) / TILE_Y;
    ll num_blocks_1 = (W_adjusted + TILE_X - 1) / TILE_X;
    ll blocks = num_blocks_0 * num_blocks_1;

    ll size_in, size_out;
    size_in = size_out = blocks * TILE_Y * TILE_X;

    CHECK_CUDA_ERROR(cudaMallocAsync(&d_img, size_in * sizeof(ll), stream[0]));
    CHECK_CUDA_ERROR(cudaMallocAsync(&d_filt, R * S * sizeof(ll), stream[1]));
    CHECK_CUDA_ERROR(cudaMallocAsync(&d_out, size_out * sizeof(ll), stream[2]));

    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_img,
                                     img_adjusted.data(),
                                     H * W_adjusted * sizeof(ll),
                                     cudaMemcpyHostToDevice,
                                     stream[0]));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_filt,
                                     filt.data(),
                                     R * S * sizeof(ll),
                                     cudaMemcpyHostToDevice,
                                     stream[1]));

    for (ll i = 0; i < n_stream; i++)
    {
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream[i]));
    }

    // convolution<<<blocks, threads, 0, stream[0]>>>(
    // d_img, d_filt, d_out, H, W_adjusted, R, S);

    nvrtcKernelLaunch(blocks,
                      threads,
                      0,
                      stream[0],
                      H,
                      W_adjusted,
                      R,
                      S,
                      d_img,
                      d_filt,
                      d_out);

    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream[0]));

    vector<ll> conv_adjusted(H * W_adjusted), conv(H * W);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(conv_adjusted.data(),
                                     d_out,
                                     H * W_adjusted * sizeof(ll),
                                     cudaMemcpyDeviceToHost,
                                     stream[0]));

    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream[0]));

    CHECK_CUDA_ERROR(cudaFreeAsync(d_img, stream[0]));
    CHECK_CUDA_ERROR(cudaFreeAsync(d_filt, stream[1]));
    CHECK_CUDA_ERROR(cudaFreeAsync(d_out, stream[2]));

    for (ll i = 0; i < H; i++)
    {
        for (ll j = 0; j < W; j++)
        {
            conv[i * W + j] = conv_adjusted[i * W_adjusted + j];
        }
    }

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