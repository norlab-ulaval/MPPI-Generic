#include <gtest/gtest.h>
#include <mppi/dynamics/dubins/dubins.cuh>
#include <mppi/sampling_distributions/smooth-MPPI/smooth-MPPI.cuh>

using Sampler = mppi::sampling_distributions::SmoothMPPIDistribution<DubinsParams>;
static const int C = Sampler::CONTROL_DIM;

class SmoothMPPITest : public ::testing::Test
{
protected:
  const int R = 4096, T = 30, stride = 2;
  const float dt = 0.1f, sigma = 0.5f;
  cudaStream_t stream_;
  curandGenerator_t gen_;
  std::shared_ptr<Sampler> sampler_;
  Eigen::MatrixXf mean_;

  void SetUp() override
  {
    cudaStreamCreate(&stream_);
    sampler_ = std::make_shared<Sampler>(stream_);
    sampler_->setNumTimesteps(T);
    sampler_->setNumRollouts(R);
    sampler_->setNumDistributions(1);
    sampler_->GPUSetup();
    auto params = sampler_->getParams();
    params.dt = dt;
    params.pure_noise_trajectories_percentage = 0.0f;
    for (int i = 0; i < C; i++)
    {
      params.std_dev[i] = sigma;
      params.control_cost_coeff[i] = 1.0f;
    }
    sampler_->setParams(params);
    HANDLE_CURAND_ERROR(curandCreateGenerator(&gen_, CURAND_RNG_PSEUDO_DEFAULT));
    HANDLE_CURAND_ERROR(curandSetPseudoRandomGeneratorSeed(gen_, 42));
    mean_ = Eigen::MatrixXf(C, T);
    for (int t = 0; t < T; t++)
    {
      mean_(0, t) = sinf(0.2f * t);
      mean_(1, t) = 0.1f * t;
    }
    sampler_->copyImportanceSamplerToDevice(mean_.data(), 0, true);
  }

  std::vector<float> sample()
  {
    sampler_->generateSamples(stride, 0, gen_, true);
    std::vector<float> u(R * T * C);
    HANDLE_ERROR(cudaMemcpy(u.data(), sampler_->getControlSample(0, 0, 0), u.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
    return u;
  }

  float at(const std::vector<float>& u, int r, int t, int i)
  {
    return u[(r * T + t) * C + i];
  }
};

TEST_F(SmoothMPPITest, SamplesAreMeanPlusIntegratedNoise)
{
  auto u = sample();
  for (int t = 0; t < T; t++)
  {
    for (int i = 0; i < C; i++)
    {
      EXPECT_NEAR(at(u, 0, t, i), mean_(i, t), 1e-5f);
      if (t < stride)
      {
        EXPECT_NEAR(at(u, R / 2, t, i), mean_(i, t), 1e-5f);
      }
    }
  }
  for (int i = 0; i < C; i++)
  {
    double inc_sq = 0.0, end_sum = 0.0, end_sq = 0.0;
    int n = 0;
    for (int r = 1; r < R; r++)
    {
      for (int t = stride; t < T; t++)
      {
        const float inc = (at(u, r, t, i) - at(u, r, t - 1, i)) - (mean_(i, t) - mean_(i, t - 1));
        inc_sq += inc * inc;
        n++;
      }
      const float end = at(u, r, T - 1, i) - mean_(i, T - 1);
      end_sum += end;
      end_sq += end * end;
    }
    const double end_var_expected = sigma * sigma * dt * dt * (T - stride);
    EXPECT_NEAR(sqrt(inc_sq / n), sigma * dt, 0.03 * sigma * dt);
    EXPECT_NEAR(end_sq / (R - 1), end_var_expected, 0.1 * end_var_expected);
    EXPECT_NEAR(end_sum / (R - 1), 0.0, 4.0 * sqrt(end_var_expected / R));
  }
}

TEST_F(SmoothMPPITest, UniformWeightsDoNotDriftTheMean)
{
  float* weights_d;
  std::vector<float> ones(R, 1.0f);
  HANDLE_ERROR(cudaMalloc(&weights_d, R * sizeof(float)));
  HANDLE_ERROR(cudaMemcpy(weights_d, ones.data(), R * sizeof(float), cudaMemcpyHostToDevice));
  Eigen::MatrixXf updated = mean_;
  const int iterations = 10;
  for (int k = 0; k < iterations; k++)
  {
    sampler_->copyImportanceSamplerToDevice(updated.data(), 0, true);
    sampler_->generateSamples(stride, 0, gen_, true);
    sampler_->updateDistributionParamsFromDevice(weights_d, R, 0, true);
    sampler_->setHostOptimalControlSequence(updated.data(), 0, true);
  }
  const float tolerance = 4.0f * sigma * dt * sqrtf((float)(T - stride) * iterations / R);
  EXPECT_LT((updated - mean_).cwiseAbs().maxCoeff(), tolerance);
  cudaFree(weights_d);
}

TEST_F(SmoothMPPITest, LikelihoodCostIsTheDerivativeSpaceCost)
{
  float* weights_d;
  std::vector<float> ones(R, 1.0f);
  HANDLE_ERROR(cudaMalloc(&weights_d, R * sizeof(float)));
  HANDLE_ERROR(cudaMemcpy(weights_d, ones.data(), R * sizeof(float), cudaMemcpyHostToDevice));
  sampler_->generateSamples(stride, 0, gen_, true);
  sampler_->updateDistributionParamsFromDevice(weights_d, R, 0, true);
  Eigen::MatrixXf m(C, T);
  sampler_->setHostOptimalControlSequence(m.data(), 0, true);
  cudaFree(weights_d);

  Eigen::MatrixXf u = m + 0.3f * Eigen::MatrixXf::Random(C, T);
  float cost = 0.0f, direct = 0.0f;
  for (int t = 0; t < T; t++)
  {
    Sampler::control_array u_t = u.col(t);
    cost += sampler_->computeLikelihoodRatioCost(u_t, 1, t, 0, 1.0f, 0.0f);
    for (int i = 0; t > 0 && i < C; i++)
    {
      const float a = (m(i, t) - m(i, t - 1)) / dt;
      const float du = (u(i, t) - u(i, t - 1)) / dt;
      direct += 0.5f * a * (a - 2.0f * du) / (sigma * sigma);
    }
  }
  EXPECT_NEAR(cost, direct, 1e-3f * fabsf(direct) + 1e-3f);
}
