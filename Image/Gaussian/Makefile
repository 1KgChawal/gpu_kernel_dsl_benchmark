FLAGS = \
    -O3 \
    -arch=sm_86 \
    -Xcompiler "-O3 -march=native -funroll-loops" \
    -Xptxas "-O3 -v" \
    -lineinfo \
    -std=c++20 \
    --extra-device-vectorization

LIBS = 

Gaussian_cuda_helion_vectorized_nvrtc: LIBS += -lnvrtc -lcuda

all: \
    Gaussian_cuda_halo \
    Gaussian_cuda_no_opti \
    Gaussian_cuda_helion_without_stages \
    Gaussian_cuda_helion_vectorized \
    Gaussian_cuda_helion_vectorized_nvrtc

%: %.cu
	nvcc $(FLAGS) $(LIBS) $^ -o $@

%.ptx: %.cu
	nvcc $(FLAGS) --ptx -src-in-ptx $^ -o $@

clean:
	rm -f Gaussian_cuda_halo Gaussian_cuda_no_opti Gaussian_cuda_helion_without_stages Gaussian_cuda_helion_vectorized