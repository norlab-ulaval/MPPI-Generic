/**
 * Created by Bogdan Vlahov on Jan 8, 2024
 **/

#define SMOOTH_MPPI_TEMPLATE template <class CLASS_T, template <int> class PARAMS_TEMPLATE, class DYN_PARAMS_T>
#define SMOOTH_MPPI_NOISE SmoothMPPIDistributionImpl<CLASS_T, PARAMS_TEMPLATE, DYN_PARAMS_T>

#include <mppi/sampling_distributions/smooth-MPPI/smooth-MPPI.cuh>
#include <mppi/utils/cuda_math_utils.cuh>
#include <mppi/utils/math_utils.h>

namespace mppi
{
namespace sampling_distributions
{
__global__ void integrateNoise(const float* __restrict__ control_mean_d, float* __restrict__ control_d,
                               const int num_rollouts, const int num_distributions, const int num_timesteps,
                               const int control_dim, const float pure_noise_percentage, const float dt)
{
  const int sample_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int control_index = blockIdx.y * blockDim.y + threadIdx.y;
  if (sample_index >= num_rollouts * num_distributions || control_index >= control_dim)
  {
    return;
  }
  const int distribution_index = sample_index / num_rollouts;
  const bool pure_noise = sample_index % num_rollouts >= (1.0f - pure_noise_percentage) * num_rollouts;
  float integrated = 0.0f;
  for (int t = 0; t < num_timesteps; t++)
  {
    const int noise_index = (sample_index * num_timesteps + t) * control_dim + control_index;
    const int mean_index = (distribution_index * num_timesteps + t) * control_dim + control_index;
    integrated += control_d[noise_index] * dt;
    control_d[noise_index] = (pure_noise ? 0.0f : control_mean_d[mean_index]) + integrated;
  }
}

SMOOTH_MPPI_TEMPLATE
SMOOTH_MPPI_NOISE::SmoothMPPIDistributionImpl(cudaStream_t stream) : PARENT_CLASS::GaussianDistributionImpl(stream)
{
}

SMOOTH_MPPI_TEMPLATE
SMOOTH_MPPI_NOISE::SmoothMPPIDistributionImpl(const SAMPLING_PARAMS_T& params, cudaStream_t stream)
  : PARENT_CLASS::GaussianDistributionImpl(params, stream)
{
}

SMOOTH_MPPI_TEMPLATE
__host__ void SMOOTH_MPPI_NOISE::freeCudaMem()
{
  if (this->GPUMemStatus_ && zero_mean_d_)
  {
    HANDLE_ERROR(cudaFree(zero_mean_d_));
    zero_mean_d_ = nullptr;
  }
  PARENT_CLASS::freeCudaMem();
}

SMOOTH_MPPI_TEMPLATE
__host__ void SMOOTH_MPPI_NOISE::allocateCUDAMemoryHelper()
{
  PARENT_CLASS::allocateCUDAMemoryHelper();
  if (this->GPUMemStatus_)
  {
    if (zero_mean_d_)
    {
      HANDLE_ERROR(cudaFreeAsync(zero_mean_d_, this->stream_));
    }
    const size_t size = sizeof(float) * this->CONTROL_DIM * this->getNumTimesteps() * this->getNumDistributions();
    HANDLE_ERROR(cudaMallocAsync((void**)&zero_mean_d_, size, this->stream_));
    HANDLE_ERROR(cudaMemsetAsync(zero_mean_d_, 0, size, this->stream_));
  }
}

SMOOTH_MPPI_TEMPLATE
__host__ void SMOOTH_MPPI_NOISE::generateSamples(const int& optimization_stride, const int& iteration_num,
                                                 curandGenerator_t& gen, bool synchronize)
{
  if (this->params_.use_same_noise_for_all_distributions)
  {
    HANDLE_CURAND_ERROR(curandGenerateNormal(
        gen, this->control_samples_d_, this->getNumTimesteps() * this->getNumRollouts() * CONTROL_DIM, 0.0f, 1.0f));
    for (int i = 1; i < this->getNumDistributions(); i++)
    {
      HANDLE_ERROR(cudaMemcpyAsync(
          &this->control_samples_d_[this->getNumRollouts() * this->getNumTimesteps() * CONTROL_DIM * i],
          this->control_samples_d_, sizeof(float) * this->getNumRollouts() * this->getNumTimesteps() * CONTROL_DIM,
          cudaMemcpyDeviceToDevice, this->stream_));
    }
  }
  else
  {
    HANDLE_CURAND_ERROR(curandGenerateNormal(
        gen, this->control_samples_d_,
        this->getNumTimesteps() * this->getNumRollouts() * this->getNumDistributions() * CONTROL_DIM, 0.0f, 1.0f));
  }
  const int BLOCKSIZE_X = this->params_.rewrite_controls_block_dim.x;
  const int BLOCKSIZE_Y = this->params_.rewrite_controls_block_dim.y;
  const int BLOCKSIZE_Z = this->params_.rewrite_controls_block_dim.z;
  dim3 control_writing_grid;
  control_writing_grid.x = mppi::math::int_ceil(this->getNumRollouts(), BLOCKSIZE_X);
  control_writing_grid.y = mppi::math::int_ceil(this->getNumTimesteps(), BLOCKSIZE_Y);
  control_writing_grid.z = mppi::math::int_ceil(this->getNumDistributions(), BLOCKSIZE_Z);
  unsigned int std_dev_mem_size = this->getNumDistributions() * CONTROL_DIM;
  // Allocate shared memory for std_deviations per timestep or constant across the trajectory
  std_dev_mem_size = mppi::math::nearest_multiple_4(
      this->params_.time_specific_std_dev ? std_dev_mem_size * this->getNumTimesteps() : std_dev_mem_size);
  unsigned int shared_mem_size =
      std_dev_mem_size +
      mppi::math::nearest_multiple_4(this->getNumDistributions() * this->getNumTimesteps() * CONTROL_DIM) +
      mppi::math::nearest_multiple_4(BLOCKSIZE_X * BLOCKSIZE_Y * BLOCKSIZE_Z * CONTROL_DIM);
  shared_mem_size *= sizeof(float);
  setGaussianControls<<<control_writing_grid, this->params_.rewrite_controls_block_dim, shared_mem_size,
                        this->stream_>>>(
      zero_mean_d_, this->std_dev_d_, this->control_samples_d_, CONTROL_DIM, this->getNumTimesteps(),
      this->getNumRollouts(), this->getNumDistributions(), optimization_stride,
      powf(this->params_.std_dev_decay, iteration_num), this->params_.pure_noise_trajectories_percentage,
      this->params_.time_specific_std_dev);

  dim3 integrate_noise_block(BLOCKSIZE_X, this->CONTROL_DIM, 1);
  dim3 integrate_noise_grid(
      mppi::math::int_ceil(this->getNumRollouts() * this->getNumDistributions(), BLOCKSIZE_X), 1, 1);
  integrateNoise<<<integrate_noise_grid, integrate_noise_block, 0, this->stream_>>>(
      this->control_means_d_, this->control_samples_d_, this->getNumRollouts(), this->getNumDistributions(),
      this->getNumTimesteps(), this->CONTROL_DIM, this->params_.pure_noise_trajectories_percentage,
      this->params_.dt);

  HANDLE_ERROR(cudaGetLastError());
  if (synchronize)
  {
    HANDLE_ERROR(cudaStreamSynchronize(this->stream_));
  }
}

SMOOTH_MPPI_TEMPLATE
__host__ __device__ float SMOOTH_MPPI_NOISE::computeLikelihoodRatioCost(const float* __restrict__ u,
                                                                        float* __restrict__ theta_d,
                                                                        const int sample_index, const int t,
                                                                        const int distribution_idx, const float lambda,
                                                                        const float alpha)
{
  SAMPLING_PARAMS_T* params_p = (SAMPLING_PARAMS_T*)theta_d;
  const int distribution_i = distribution_idx >= params_p->num_distributions ? 0 : distribution_idx;
  const int num_timesteps = params_p->num_timesteps;
  float* std_dev = &(params_p->std_dev[CONTROL_DIM * distribution_i]);
  if (params_p->time_specific_std_dev)
  {
    std_dev = &(params_p->std_dev[(distribution_i * num_timesteps + t) * CONTROL_DIM]);
  }
  if (sample_index >= (1.0f - params_p->pure_noise_trajectories_percentage) * params_p->num_rollouts)
  {
    return 0.0f;
  }
#ifdef __CUDA_ARCH__
  const float* mean = &(this->control_means_d_[(num_timesteps * distribution_i + t) * CONTROL_DIM]);
#else
  const float* mean = &(this->means_[(num_timesteps * distribution_i + t) * CONTROL_DIM]);
#endif
  const float dt = params_p->dt;
  float cost = 0.0f;
  int i, step;
  mppi::p1::getParallel1DIndex<mppi::p1::Parallel1Dir::THREAD_Y>(i, step);
  for (; i < CONTROL_DIM; i += step)
  {
    const float deriv = t > 0 ? (mean[i] - mean[i - CONTROL_DIM]) / dt : 0.0f;
    const float next_deriv = t + 1 < num_timesteps ? (mean[i + CONTROL_DIM] - mean[i]) / dt : 0.0f;
    cost += params_p->control_cost_coeff[i] * (deriv * deriv - 2.0f * u[i] * (deriv - next_deriv) / dt) /
            (std_dev[i] * std_dev[i]);
  }
  return 0.5f * lambda * (1.0f - alpha) * cost;
}

SMOOTH_MPPI_TEMPLATE
__host__ float SMOOTH_MPPI_NOISE::computeLikelihoodRatioCost(const Eigen::Ref<const control_array>& u,
                                                             const int sample_index, const int t,
                                                             const int distribution_idx, const float lambda,
                                                             const float alpha)
{
  return computeLikelihoodRatioCost(u.data(), reinterpret_cast<float*>(&this->params_), sample_index, t,
                                    distribution_idx, lambda, alpha);
}
}  // namespace sampling_distributions
}  // namespace mppi
