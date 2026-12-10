#include <gtest/gtest.h>

#include "distributions.h"

#include <Eigen/Cholesky>

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

Eigen::Tensor<double, 3, Eigen::ColMajor> diagonalCovariance(
    Eigen::Index n_states,
    Eigen::Index dim,
    double first_variance,
    double second_variance
) {
    Eigen::Tensor<double, 3, Eigen::ColMajor> covariances(n_states, dim, dim);
    covariances.setZero();
    covariances(0, 0, 0) = first_variance;
    covariances(0, 1, 1) = second_variance;
    return covariances;
}

TEST(SingleDimensionalGaussianTest, InitializesMeansAndStandardDeviations) {
    const SingleDimensionalGaussian gaussian(2);

    EXPECT_EQ(gaussian.get_n_states(), 2);
    EXPECT_EQ(gaussian.get_dim(), 1);
    EXPECT_TRUE(gaussian.get_means().isZero());
    EXPECT_TRUE(gaussian.get_std_devs().isOnes());
}

TEST(SingleDimensionalGaussianTest, ComputesPdfAcrossStatesAndObservations) {
    SingleDimensionalGaussian gaussian(2);
    Eigen::Vector2d means;
    means << 0.0, 2.0;
    Eigen::Vector2d standard_deviations;
    standard_deviations << 1.0, 2.0;
    gaussian.set_means(means);
    gaussian.set_std_devs(standard_deviations);

    Eigen::MatrixXd observations(2, 1);
    observations << 0.0, 2.0;
    const Eigen::MatrixXd probabilities = gaussian.pdf(observations);
    constexpr double inv_sqrt_2pi = 0.3989422804014327;

    ASSERT_EQ(probabilities.rows(), 2);
    ASSERT_EQ(probabilities.cols(), 2);
    EXPECT_NEAR(probabilities(0, 0), inv_sqrt_2pi, 1e-12);
    EXPECT_NEAR(probabilities(0, 1), inv_sqrt_2pi * std::exp(-2.0), 1e-12);
    EXPECT_NEAR(probabilities(1, 0), inv_sqrt_2pi * 0.5 * std::exp(-0.5), 1e-12);
    EXPECT_NEAR(probabilities(1, 1), inv_sqrt_2pi * 0.5, 1e-12);
}

TEST(SingleDimensionalGaussianTest, RejectsParameterVectorsWithWrongSize) {
    SingleDimensionalGaussian gaussian(2);

    EXPECT_THROW(gaussian.set_means(Eigen::VectorXd::Zero(1)), std::invalid_argument);
    EXPECT_THROW(gaussian.set_std_devs(Eigen::VectorXd::Ones(3)), std::invalid_argument);
}

TEST(SingleDimensionalGaussianTest, RequiresFinitePositiveStandardDeviations) {
    SingleDimensionalGaussian gaussian(2);
    Eigen::Vector2d positive_values;
    positive_values << 0.5, 2.0;
    EXPECT_NO_THROW(gaussian.set_std_devs(positive_values));

    for (double invalid_value : {
             0.0,
             -1.0,
             std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::quiet_NaN()}) {
        Eigen::Vector2d values;
        values << 1.0, invalid_value;
        EXPECT_THROW(gaussian.set_std_devs(values), std::invalid_argument);
    }
}

TEST(SingleDimensionalGaussianTest, RejectsObservationsWithWrongDimension) {
    const SingleDimensionalGaussian gaussian(1);

    EXPECT_THROW(gaussian.pdf(Eigen::MatrixXd::Zero(2, 2)), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, InitializesSymmetricPositiveDefiniteCovarianceForEachState) {
    constexpr Eigen::Index n_states = 3;
    constexpr Eigen::Index dim = 4;
    const MultiDimensionalGaussian gaussian(n_states, dim, false);
    const auto& covariance_tensor = gaussian.get_covs();

    for (Eigen::Index state = 0; state < n_states; ++state) {
        Eigen::MatrixXd covariance(dim, dim);
        for (Eigen::Index row = 0; row < dim; ++row)
            for (Eigen::Index col = 0; col < dim; ++col)
                covariance(row, col) = covariance_tensor(state, row, col);

        EXPECT_TRUE(covariance.allFinite()) << "state " << state;
        EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1e-12)) << "state " << state;

        Eigen::LLT<Eigen::MatrixXd> decomposition(covariance);
        EXPECT_EQ(decomposition.info(), Eigen::Success) << "state " << state;
    }
}

TEST(MultiDimensionalGaussianTest, ComputesPdfForDiagonalCovariance) {
    MultiDimensionalGaussian gaussian(1, 2, true);
    gaussian.set_covs(diagonalCovariance(1, 2, 1.0, 4.0));

    Eigen::MatrixXd observations(2, 2);
    observations << 0.0, 0.0,
                    1.0, 2.0;
    const Eigen::MatrixXd probabilities = gaussian.pdf(observations);
    constexpr double normalizer = 1.0 / (4.0 * 3.14159265358979323846);

    ASSERT_EQ(probabilities.rows(), 1);
    ASSERT_EQ(probabilities.cols(), 2);
    EXPECT_NEAR(probabilities(0, 0), normalizer, 1e-12);
    EXPECT_NEAR(probabilities(0, 1), std::exp(-1.0) * normalizer, 1e-12);
}

TEST(MultiDimensionalGaussianTest, ComputesPdfNormalizerForCorrelatedCovariance) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> covariances(1, 2, 2);
    covariances(0, 0, 0) = 2.0;
    covariances(0, 0, 1) = 1.0;
    covariances(0, 1, 0) = 1.0;
    covariances(0, 1, 1) = 2.0;
    gaussian.set_covs(covariances);

    const Eigen::MatrixXd probability = gaussian.pdf(Eigen::MatrixXd::Zero(1, 2));
    const double normalizer = 1.0 / (2.0 * 3.14159265358979323846 * std::sqrt(3.0));

    EXPECT_NEAR(probability(0, 0), normalizer, 1e-12);
}

TEST(MultiDimensionalGaussianTest, RejectsCovarianceTensorWithWrongShape) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> invalid_covariances(1, 2, 1);

    EXPECT_THROW(gaussian.set_covs(invalid_covariances), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, RejectsNonSymmetricCovariances) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> covariances(1, 2, 2);
    covariances.setZero();
    covariances(0, 0, 0) = 1.0;
    covariances(0, 1, 1) = 1.0;
    covariances(0, 0, 1) = 0.5;

    EXPECT_THROW(gaussian.set_covs(covariances), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, RejectsIndefiniteCovariances) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> covariances(1, 2, 2);
    covariances.setZero();
    covariances(0, 0, 0) = -0.5;
    covariances(0, 1, 1) = 1.0;

    EXPECT_THROW(gaussian.set_covs(covariances), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, RejectsNonFiniteCovariances) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> covariances(1, 2, 2);
    covariances.setZero();
    covariances(0, 0, 0) = std::numeric_limits<double>::infinity();
    covariances(0, 1, 1) = 1.0;

    EXPECT_THROW(gaussian.set_covs(covariances), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, RejectsObservationsWithWrongDimension) {
    const MultiDimensionalGaussian gaussian(1, 2, false);

    EXPECT_THROW(gaussian.pdf(Eigen::MatrixXd::Zero(3, 1)), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, RejectsSingularCovariance) {
    MultiDimensionalGaussian gaussian(1, 2, false);
    Eigen::Tensor<double, 3, Eigen::ColMajor> singular_covariances(1, 2, 2);
    singular_covariances.setZero();

    EXPECT_THROW(gaussian.set_covs(singular_covariances), std::invalid_argument);
}

TEST(MultiDimensionalGaussianTest, ExposesConfigurationAndStreamsAsGaussian) {
    MultiDimensionalGaussian gaussian(1, 2, true);

    EXPECT_EQ(gaussian.get_n_states(), 1);
    EXPECT_EQ(gaussian.get_dim(), 2);
    EXPECT_TRUE(gaussian.is_diag());

    std::ostringstream output;
    output << gaussian;
    EXPECT_NE(output.str().find("means:"), std::string::npos);
}

}  // namespace
