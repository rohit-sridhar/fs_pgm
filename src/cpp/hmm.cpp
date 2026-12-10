#include "hmm.h"
#include "hmm_sv_gaussian.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <array>
#include <stdexcept>

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

#include "distributions.h"
#include "data_loader.h"
#include "utils.h"

/**************************************** CONSTRUCTOR ****************************************/
std::unique_ptr<HMM> HMM::create_hmm(size_t dim, size_t n_states, std::vector<std::string>& labels) {
    return std::make_unique<HMMSV>(n_states, labels);
}

/*
 * The constructor below is protected. It can't be called by third party code. Use the factory
 * function defined above instead.
 *
 * HMM Constructor. First, Checks validity of n_states (can't be 0 and must be a multiple of
 * len(labels)). Then sets states per label to the positive int states_per_label. Finally,
 * sets the reverse map (label -> index) from the forward map, label_vec_ (index -> label).
 */
HMM::HMM (
    size_t n_states,
    std::vector<std::string>& labels
) : n_states_(n_states),
    label_vec_(labels),
    emissions_(n_states) {
    
    if (n_states_ == 0) {
        log_error() << "n_states (" << n_states_ << ") must be > 0";
        throw std::invalid_argument("");
    }
    
    if (n_states_ % label_vec_.size() != 0) {
        log_error() << "The number of labels (" << label_vec_.size() << ")"
                    << " must divide n_states (" << n_states_ << ")"
                    << " with no remainder";
        throw std::invalid_argument("");
    }
    
    states_per_label_ = n_states_ / label_vec_.size();
    for (size_t i = 0; i < label_vec_.size(); ++i) {
        label_map_[label_vec_[i]] = i;
    }
}

/**************************************** PRIVATE FXN ****************************************/

/*
 * Run forward algorithm
 *
 * We fill the first col of alpha using the emissions matrix
 * and start priors. Later cols use the transition probability
 * from previous possible states, the emissions matrix and 
 * the inductive probability computed until that point (as a prior).
 *
 * We scale alpha at each timestep (normalizing by the col sum)
 * and store it in Eigen::VectorXd c. It is used by the backward
 * algorithm as well. When gamma and xi are computed, the scalars
 * cancel so that parameter updates are unaffected.
 */
void HMM::forward_(Eigen::MatrixXd& alpha, Eigen::VectorXd& c, const Eigen::MatrixXd& B) const {
    alpha.col(0) = B.col(0).array() * start_priors_.array();
    
    // scale alpha
    c(0) = 1.0 / alpha.col(0).sum();
    alpha.col(0) *= c(0);
    
    for (Eigen::Index t = 1; t < alpha.cols(); ++t) {
        auto prev = transp_.transpose() * alpha.col(t - 1);
        alpha.col(t) = B.col(t).array() * prev.array();
        
        // scale alpha
        c(t) = 1.0 / alpha.col(t).sum();
        alpha.col(t) *= c(t);
    }
}

/*
 * Run backward algorithm
 *
 * We fill the final col of beta using the alpha scalar value c(T)
 * and the end priors array.
 *
 * We iterate backwards over timesteps computing the new col of beta
 * using transition probabilities of transitioning to the next state,
 * emissions for the next state and the inductive prior from the next state.
 * We then scale that column of beta using c(t).
 */
void HMM::backward_(Eigen::MatrixXd& beta, Eigen::VectorXd& c, const Eigen::MatrixXd& B) const {
    size_t T = beta.cols() - 1;
    beta.col(T) = c(T) * end_priors_.array();

    for (size_t t = T - 1; t != SIZE_MAX; --t) {
        auto next = beta.col(t + 1).array() * B.col(t + 1).array();
        
        beta.col(t) = transp_ * next.matrix();
        beta.col(t) *= c(t);
    }
}

/*
 * Compute gamma
 *
 * Gamma is the probability of passing through a given state
 * for the sequence being examined. It combined forwards and backwards
 * probabilities to compute the probability of being in a given state
 * at a timestep t for that sequence (considering all state sequences passing
 * throuh that state).
 */
void HMM::compute_gamma_(Eigen::MatrixXd& gamma, const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta) const {
    gamma = alpha.array() * beta.array();
    gamma.array().rowwise() /= gamma.colwise().sum().array();
}

/*
 * Compute xi over every timestep in the observation sequence.
 */
void HMM::compute_xi_(Eigen::Tensor<double, 3>& xi, const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta, const Eigen::MatrixXd& B) const {
    using namespace Eigen;
    
    size_t T = xi.dimension(0);
    size_t num_lowsums = 0;
    
    for(size_t t = 0; t < T; ++t) {
        auto trans_to = beta.col(t + 1).array() * B.col(t + 1).array();
        auto trans_from = transp_.array().colwise() * alpha.col(t).array();
        
        // TensorMap<Tensor<double, 2>> xi_t(&xi(0, 0, t), n_states_, n_states_);
        MatrixXd xi_t = trans_from.array().rowwise() * trans_to.array().transpose();
        double total_sum = xi_t.sum();
        
        if (total_sum > HMM::FLOOR_VAL)
            xi_t /= total_sum;
        else {
            // Fallback strategy to protect the rest of the matrix math
            xi_t.setConstant(1.0 / (n_states_ * n_states_));
            num_lowsums++;
        }
        
        xi.chip(t, 0) = TensorMap<const Tensor<const double, 2>>(
            xi_t.data(),
            xi_t.rows(),
            xi_t.cols()
        );
    }
    
    // if (num_lowsums > 0) {
        // log_warning() << "Baum-Welch Underflow/Impossible Path at " << num_lowsums << " timesteps. "
        //           << "The observation sequence cannot be generated by the current model parameters. "
        //           << "Assigning uniform fallback to avoid NaNs.\n";
    // }
}

/**************************************** PUBLIC FXN ****************************************/

/*
 * Loads hmm from config file
 * For now, config file should contain
 *  -- start priors
 *  -- end priors
 *  -- transp matrix
 */
void HMM::load_from_config(fs::path config_file) {
    using namespace Eigen;

    log_info() << "Loading config file: " << config_file.filename();
    std::ifstream file(config_file);
    
    if (!file.is_open()) {
        log_error() << "Error: Could not open file at " << config_file;
        log_error() << "Could not load HMM config.";
        return;
    }
    
    std::string line;
    std::vector<double> flat_data;
    
    size_t num_rows = 0;
    // size_t num_cols = 0;
    
    while (std::getline(file, line)) {
        if (line.empty()) {
            log_error() << "Error: Found empty line in config file " << config_file;
            log_error() << "Could not load HMM config.";
            return;
        }
        
        std::stringstream ss(line);
        double value;
        size_t current_row_cols = 0;
        
        while (ss >> value) {
            flat_data.push_back(value);
            current_row_cols++;
        }
        
        if (current_row_cols != n_states_) {
            log_error() << "Error. Config must have " << n_states_ << " cols.";
            log_error() << "Could not load " << config_file;
            return;
        }
        num_rows++;
    }
    
    if (num_rows - 2 != n_states_) {
        log_error() << "Error. Config must have " << n_states_ + 2 << " rows.";
        log_error() << "Could not load " << config_file;
        return;
    }
    
    // Map first row into start priors
    const double* start = flat_data.data();
    start_priors_ = Map<const VectorXd>(start, n_states_);
    
    // Map next row into end priors
    start += n_states_;
    end_priors_ = Map<const VectorXd>(start, n_states_);
    
    // Map and copy the transp_ table
    start += n_states_;
    using mmatrix = Map<const Matrix<double, Dynamic, Dynamic, RowMajor>>;
    transp_ = mmatrix(start, n_states_, n_states_);
    
    log_info() << "Successfully loaded start priors, end priors and transp from: " << config_file.filename();
}

// overload ostream for clean print
std::ostream& operator<<(std::ostream& os, const HMM& hmm) {
    os << "Start prior probabilities: \n";
    os << hmm.get_start_priors() << "\n\n";

    os << "End prior probabilities: \n";
    os << hmm.get_end_priors() << "\n\n";

    os << "Transition probabilities \n";
    os << hmm.get_transp() << "\n\n";
    
    os << "Emission probabilities: \n";
    os << hmm.get_emissions() << "\n\n";

    os << "Label set: \n";
    os << hmm.get_labels() << "\n\n";
    return os;
}

