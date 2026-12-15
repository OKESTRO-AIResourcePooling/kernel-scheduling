CUDA_HOME ?= /usr/local/cuda
# CUPTI 헤더: CUDA 13 은 include/, 12.x 는 extras/CUPTI/include/ (gpu_time.hpp — 라이브러리는 실행 때 dlopen)
CXXFLAGS  := -fPIC -O2 -std=c++17 -I$(CUDA_HOME)/include -I$(CUDA_HOME)/extras/CUPTI/include
LDFLAGS   := -shared -L$(CUDA_HOME)/lib64 -lcuda -lcudart -ldl -lpthread


libbless.so: libbless.cpp context_manager.hpp routing.hpp gpu_time.hpp
	$(CXX) $(CXXFLAGS) -o $@ libbless.cpp $(LDFLAGS)

clean:
	rm -f libbless.so 