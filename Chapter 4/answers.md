## Question 1

Consider the following CUDA kernel and the corresponding host function that calls it:

```c
01    __global__ void foo_kernel(int* a, int* b) {
02        unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03        if(threadIdx.x < 40 || threadIdx.x >= 104) {
04            b[i] = a[i] + 1;
05        }
06        if(i%2 == 0) {
07            a[i] = b[i]*2;
08        }
09        for(unsigned int j = 0; j < 5 - (i%3); ++j) {
10            b[i] += j;
11        }
12    }
13    void foo(int* a_d, int* b_d) {
14        unsigned int N = 1024;
15        foo_kernel <<<(N + 128 - 1)/128, 128 >>>(a_d, b_d);
16    }
```

a) What is the number of warps per block?

Threads per block: 128 threads/block
Warps per block: 128/32 = **4 warps**

b) What is the number of warps in the grid?

Blocks in grid: ceil(1024/128) = 8 blocks/grid
Warps per grid: 8 * 128 = **32 warps**

c) For the statement on line 04:

i) How many warps in the grid are active?

**Explanation**: Warp 0 contains threads 0..31, warp 1 contains threads 32..63, warp 2 contains threads 64..95, and warp 3 contains threads 96..127
The condition on line 04 is active for all warps except warp 2.
Hence, Warps active per block: 3 warps/block
Warps active per grid: 3 warps/block * 8 blocks/grid = **24 warps**

ii) How many warps in the grid are divergent?

**Explanation**: From the warps active, warp 1 and warp 3 have control divergence in them
Hence, warps divergent per block: 2 warps/block
Warps divergent per grid: 2 warps/block * 8 blocks/grid = **16 warps**

iii) What is the SIMD efficiency (in %) of warp 0 of block 0?

**Explanation**: All threads in warp 0 are active
**Answer**: 32/32 * 100 = **100%**

iv) What is the SIMD efficiency (in %) of warp 1 of block 0?

**Explanation**: Threads 32..39 are active, whereas threads 40..63 are inactive
**Answer**: 8/32 * 100 = **25%**

v) What is the SIMD efficiency (in %) of warp 3 of block 0?

**Explanation**: Threads 96..103 are inactive, whereas threads 104..127 are active
**Answer**: 24/32 * 100 = **75%**

d) For the statement on line 07:

i) How many warps in the grid are active?

**Explanation**: The conditional is active for every alternating thread. This would lead to all warps being active, as half threads in each warp are active.
**Answer**: **32 warps**

ii) How many warps in the grid are divergent?

**Explanation**: All warps have divergences.
**Answer**: **32 warps**

iii) What is the SIMD efficiency (in %) of warp 0 of block 0?

**Explanation**: In each warp, half the threads are active.
**Answer**: 1/2 * 100 = **50%**

e) For the loop on line 09:

i) How many iterations have no divergence?

**Explanation**: The loop is variable where the termination condition can be j < 5, j < 4, j < 3. This means that all threads will execute atleast 3 iterations (0,1,2).
**Answer**: **3 iterations**

ii) How many iterations have divergence?

**Explanation**: 2 iterations (4th and 5th) will be dependent on the idx
**Answer**: **2 iterations**

## Question 2

For a vector addition, assume that the vector length is 2000, each thread calculates one output element, and the thread block size is 512 threads. How many threads will be in the grid?

**Explanation**: Number of blocks are: ceil(2000/512) = 4. Since we can't launch fractional blocks, we need to launch least number of blocks which will cover the input array.

**Answer**: 512 threads/block * 4 blocks = **2048 threads**

## Question 3

For the previous question, how many warps do you expect to have divergence due to the boundary check on vector length?

**Explanation**: Only the warp which overlaps the boundary condition would have divergence. In this case, it would be 62th warp which covers threads 1984..2015. 0..61 warps will all be non-divergent active and 63rd warp will be non-divergent inactive. 

**Answer**: **1 warp**

## Question 4

Consider a hypothetical block with 8 threads executing a section of code before reaching a barrier. The threads require the following amount of time (in microseconds) to execute the sections: 2.0, 2.3, 3.0, 2.8, 2.4, 1.9, 2.6, and 2.9; they spend the rest of their time waiting for the barrier. What percentage of the threads' total execution time is spent waiting for the barrier?

**Explanation**: The thread with longest execution time is 3.0. So every thread needs to wait 3.0 ms even if they got done earlier.
Total execution time: 3 * 8 = 24 ms
Total wait time: (3.0 - 2.0) + (3.0 - 2.3) + (3.0 - 3.0) + (3.0 - 2.8) + (3.0 - 2.4) + (3.0 - 1.9) + (3.0 - 2.6) + (3.0 - 2.9) = 4.1 ms

**Answer**: 4.1/24 * 100 = **17.08%**

## Question 5

A CUDA programmer says that if they launch a kernel with only 32 threads in each block, they can leave out the __syncthreads() instruction wherever barrier synchronization is needed. Do you think this is a good idea? Explain.

**Explanation**: All threads in a warp are executed using lockstep. Meaning all threads in a warp execute one instruction at a time before moving onto the next instruction. Currently the warp size for all NVIDIA devices is 32, so all 32 threads would lie in 1 warp. This would seem a good idea currently, but NVIDIA may change the warp size in the future. Considering forward software compatability, it's better to add __syncthreads, in case NVIDIA changes the warp size in the future.

## Question 6

If a CUDA device's SM can take up to 1536 threads and up to 4 thread blocks, which of the following block configurations would result in the most number of threads in the SM?

a) 128 threads per block:

**Explanation**: 128 threads/block * 4 blocks = 512 threads/SM

b) 256 threads per block:

**Explanation**: 256 threads/block * 4 blocks = 1024 threads/SM

c) 512 threads per block:

**Explanation**: Although, 512 threads/block * 4 blocks = 2048 threads, the max threads for SM is 1536 so only 3 blocks can be scheduled.
512 threads/block * 3 blocks = 1536 threads/SM

d) 1024 threads per block:

**Explanation**: Although, 1024 threads/block * 4 blocks = 4096 threads, the max threads for SM is 1536 so only 1 blocks can be scheduled.
1024 threads/block * 1 block = 1024 threads/SM

**Answer**: **C** since only C has 100% occupancy

## Question 7

Assume a device that allows up to 64 blocks per SM and 2048 threads per SM. Indicate which of the following assignments per SM are possible. In the cases in which it is possible, indicate the occupancy level.

a) 8 blocks with 128 threads each

**Explanation**: 8 blocks is within the SM limit. 
Total threads: 8 blocks/SM * 128 threads/block = 1024 threads/SM. 1024 threads falls within the SM limits.

**Answer**: **Possible**. 1024/2048 * 100 = **50%** occupancy.

b) 16 blocks with 64 threads each

**Explanation**: 16 blocks is within the SM limit
Total threads: 16 blocks/SM * 64 threads/block = 1024 threads/SM. 1024 threads falls within the SM limits.

**Answer**: **Possible** with **50%** occupancy

c) 32 blocks with 32 threads each

**Explanation**: 32 blocks fall within the SM limit.
Total threads: 32 blocks/SM * 32 threads/block = 1024 threads/SM. 1024 threads falls within the SM limits.

**Answer**: **Possible** with **50%** occupancy

d) 64 blocks with 32 threads each

**Explanation**: 64 blocks fall within the SM limit.
Total threads: 64 blocks/SM * 32 threads/block = 2048 threads/SM. 2048 threads falls within the SM limits.

**Answer**: **Possible** with **100%** occupancy

e) 32 blocks with 64 threads each

**Explanation**: 32 blocks fall within the SM limit.
Total threads: 32 blocks/SM * 64 threads/block = 2048 threads/SM. 2048 threads falls within the SM limits.

**Answer**: **Possible** with **100%** occupancy

## Question 8

Consider a GPU with the following hardware limits: 2048 threads per SM, 32 blocks per SM, and 64K (65,536) registers per SM. For each of the following kernel characteristics, specify whether the kernel can achieve full occupancy. If not, specify the limiting factor.

a) The kernel uses 128 threads per block and 30 registers per thread.

**Explanation**: Total number of blocks: 2048 threads/SM / 128 threads/block = 16 blocks/SM. This is below hardware limits.
Total number of registers: 30 registers/thread * 2048 threads/SM = 61,440 registers/SM. This is below the hardware limits.

**Answer**: Can be executed will full occupancy using 16 blocks.

b) The kernel uses 32 threads per block and 29 registers per thread.

**Explanation**: Total number of blocks: 2048 threads/SM / 32 threads/block = 64 blocks/SM. This exceeds the hardware limits and only 32 blocks will be launched.
Total number of registers: 29 registers/thread * (32 threads/block * 32 blocks) = 29,696 registers/SM. This is below hardware limits.

**Answer**: This configuration has 50% occupancy with threads per block being the limiting factor.

c) The kernel uses 256 threads per block and 34 registers per thread.

**Explanation**: Total number of blocks: 2048 threads/SM / 256 threads/block = 8 blocks/SM. This is below hardware limits
Total number of registers: 2048 threads/SM * 34 registers/thread = 69,632 threads. This exceeds the hardware limits only 1,927 threads are allowed.

**Answer**: This configuration has 94% occupancy with registers per thread being the limiting factor.

## Question 9

A student mentions that they were able to multiply two 1024 * 1024 matrices using a matrix multiplication kernel with 32 * 32 thread blocks. The student is using a CUDA device that allows up to 512 threads per block and up to 8 blocks per SM. The student further mentions that each thread in a thread block calculates one element of the result matrix. What would be your reaction and why?  

**Explanation**: In total there are 1024 * 1024 = 1,048,576 elements and 32 * 32 = 1024 blocks. Considering each block can have a maximum of 512 threads and that each thread calculates 1 value, this configuration will caulcate 512 threads/block * 1024 blocks = 524,288 elements. Which is half of the total elements to calculate. This wouldn't work. 