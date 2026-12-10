#include "hmm_sv_gaussian.h"
#include "utils.h"

/**************************************** PRIVATE FXN ****************************************/
/*
 * update baum welch accumulators
 */
void HMMSV::update_baum_welch_accumulators_(
    const Eigen::MatrixXd& gamma,
    const Eigen::Tensor<double, 3>& xi,
    const Eigen::VectorXd& obs,
    HMMBaumWelchAccumulator& acc
) const {
    using namespace Eigen;
    auto& sv_acc = static_cast<HMMSVBaumWelchAccumulator&>(acc);
    
    sv_acc.start_priors += gamma.col(0);
    sv_acc.end_priors += gamma.col(gamma.cols() - 1);
    
    sv_acc.gamma += gamma.rowwise().sum();
    std::array<int, 1> time_dim = {0};
    Tensor<double, 2> xi_sum_t = xi.sum(time_dim);
    Map<MatrixXd> xi_sum(xi_sum_t.data(), xi.dimension(1), xi.dimension(2));
    sv_acc.xi += xi_sum;
    
    sv_acc.obs.noalias() += (gamma * obs);
    sv_acc.obs_sq.noalias() += (gamma * obs.array().square().matrix());
}

/**************************************** PUBLIC FXN ****************************************/
/*
 * Returns a heap allocated init accumulator object for SV Gaussian HMMs
 */
std::unique_ptr<HMMInitAccumulator> HMMSV::create_init_accumulator() const {
    return std::make_unique<HMMSVInitAccumulator>(n_states_);
}

/*
 * Returns a heap allocated baum welch accumulator object for SV Gaussian HMMs
 */
std::unique_ptr<HMMBaumWelchAccumulator> HMMSV::create_baum_welch_accumulator() const {
    return std::make_unique<HMMSVBaumWelchAccumulator>(n_states_);
}

/*
 * Initialize the Hidden Markov Model. For now it just initializes
 * emissions. The user is expected to initialize transp and start/end
 * priors.
 *
 * The user should call init_reset_accumulators before calling
 * this function.
 */
//TODO CHANGES BY SUBCLASS
void HMMSV::init_accumulate(
    const Eigen::VectorXd& obs,
    const std::vector<std::string>& labels,
    HMMInitAccumulator& acc
) const {
    // TODO add this to all functions using Eigen
    using namespace Eigen;
    auto& sv_acc = static_cast<HMMSVInitAccumulator&>(acc);
    
    // fpl is frames per label and fps is frames per state.
    // 1 label may correspond to a state or multiple.
    size_t fpl = obs.size() / labels.size();
    size_t fps = obs.size() / n_states_;
    
    if (fps <= HMM::MIN_FRAMES_PER_LABEL)
        std::invalid_argument("There are too few observations per label. Skipping this sequence.");
    if (fps <= HMM::MIN_FRAMES_PER_STATE)
        std::invalid_argument("There are too few observations per state. Skipping this sequence.");
    
    for (size_t i = 0; i < labels.size(); ++i) {
        size_t start_obs = i * fpl;
        size_t end_obs = start_obs + fpl - 1;
        if (i == labels.size() - 1)
            end_obs = obs.size() - 1;
        
        size_t start_state = label_map_.at(labels[i]) * states_per_label_;
        size_t end_state = start_state + states_per_label_ - 1;
        
        Refd acc_means = sv_acc.means(seq(start_state, end_state));
        Refd acc_std_devs = sv_acc.std_devs(seq(start_state, end_state));
        Refi acc_obs_count = sv_acc.obs_count(seq(start_state, end_state));
        ConstRefd obs_seg = obs(seq(start_obs, end_obs));
        
        acc_means.array() += obs_seg.sum();
        auto acc_means_mat = acc_means.replicate(1, obs_seg.size());
        auto obs_seg_mat = obs_seg.transpose().replicate(acc_means.size(), 1);
        auto mean_diffs = acc_means_mat - obs_seg_mat;
        
        acc_std_devs.array() += mean_diffs.array().square().rowwise().sum();
        
        // we don't add by fpl here because the last segment may be longer
        acc_obs_count.array() += (end_obs - start_obs + 1);
    }
}

/*
 * Updates emissions mean and std dev params.
 */
//TODO CHANGES BY SUBCLASS
void HMMSV::init_summarize(HMMInitAccumulator& acc) {
    auto& sv_acc = static_cast<HMMSVInitAccumulator&>(acc);
    auto& acc_obs_count_dbl = sv_acc.obs_count.cast<double>();

    emissions_.set_means(sv_acc.means.array() / acc_obs_count_dbl.array());
    emissions_.set_std_devs((sv_acc.std_devs.array() / acc_obs_count_dbl.array()).array().sqrt());
}

/*
 * Single iteration of baum welch. Takes an
 * observation and accumulates gamma, xi and obs/obs^2.
 */
void HMMSV::baum_welch_accumulate(
    const Eigen::VectorXd& obs,
    HMMBaumWelchAccumulator& acc
) const {
    using namespace Eigen;
    size_t T = obs.size();
    
    MatrixXd alpha = MatrixXd::Zero(n_states_, T);
    MatrixXd beta = MatrixXd::Zero(n_states_, T);
    
    MatrixXd B = emissions_.pdf(obs);
    
    VectorXd c = VectorXd::Zero(T);
    forward_(alpha, c, B);
    backward_(beta, c, B);
    
    MatrixXd gamma = MatrixXd::Zero(n_states_, T);
    compute_gamma_(gamma, alpha, beta);
    
    Tensor<double, 3> xi(T - 1, n_states_, n_states_);
    compute_xi_(xi, alpha, beta, B);
    
    update_baum_welch_accumulators_(gamma, xi, obs, acc);
}

/*
 * Updates params using accumulators. baum welch
 * automatically updates the accumulators by aggregating
 * data. This step fills in params after an entire batch
 * has been accumulated.
 */
//TODO CHANGES BY SUBCLASS
void HMMSV::baum_welch_summarize(
    HMMBaumWelchAccumulator& acc
) {
    using namespace Eigen;
    auto& sv_acc = static_cast<HMMSVBaumWelchAccumulator&>(acc);
    
    start_priors_ = sv_acc.start_priors / sv_acc.start_priors.sum();
    end_priors_ = sv_acc.end_priors / sv_acc.end_priors.sum();
    
    VectorXd transp_norm = (sv_acc.gamma.array() - sv_acc.end_priors.array()).cwiseMax(HMM::FLOOR_VAL);
    transp_ = sv_acc.xi.array().colwise() / transp_norm.array();
    
    emissions_.set_means(sv_acc.obs.array() / sv_acc.gamma.array());
    VectorXd variances = (sv_acc.obs_sq.array() / sv_acc.gamma.array()) - emissions_.get_means().array().square();
    log_debug() << "variances \n" << variances.cwiseMax(HMM::FLOOR_VAL);
    emissions_.set_std_devs(variances.cwiseMax(HMM::FLOOR_VAL).array().sqrt());
}

