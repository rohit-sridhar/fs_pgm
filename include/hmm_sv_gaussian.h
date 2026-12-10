#include "hmm.h"

// The accumulators below work for initialization and baum welch.
// They accumulate (sums) of values in parallel and the HMM class
// aggregates (averages, or keeps the sum) them after the threads
// join. We keep these separate since each thread will work on its
// own copy.
struct HMMSVInitAccumulator : HMMInitAccumulator {
    Eigen::VectorXd means;
    Eigen::VectorXd std_devs;
    
    HMMSVInitAccumulator(size_t n_states) : HMMInitAccumulator(n_states) {
        clear();
    }

    void clear() override {
        HMMInitAccumulator::clear();

        means.setZero(n_states);
        std_devs.setZero(n_states);
    }

    HMMInitAccumulator& operator+=(const HMMInitAccumulator& acc) override {
        HMMInitAccumulator::operator+=(acc);

        const auto& sv_acc = static_cast<const HMMSVInitAccumulator&>(acc);

        means += sv_acc.means;
        std_devs += sv_acc.std_devs;

        return *this;
    }
};

struct HMMSVBaumWelchAccumulator : HMMBaumWelchAccumulator {
    Eigen::VectorXd obs;
    Eigen::VectorXd obs_sq;
    
    HMMSVBaumWelchAccumulator(size_t n_states) : HMMBaumWelchAccumulator(n_states) {
        clear();
    }
    
    void clear() override {
        HMMBaumWelchAccumulator::clear();
        
        obs.setZero(n_states);
        obs_sq.setZero(n_states);
    }
    
    HMMBaumWelchAccumulator& operator+=(const HMMBaumWelchAccumulator& acc) override {
        HMMBaumWelchAccumulator::operator+=(acc);
        
        const auto& sv_acc = static_cast<const HMMSVBaumWelchAccumulator&>(acc);

        obs += sv_acc.obs;
        obs_sq += sv_acc.obs_sq;
        
        return *this;
    }
};

class HMMSV : public HMM {
    public:
        explicit HMMSV(size_t n_states, std::vector<std::string>& labels) : HMM(n_states, labels) {};
        
        std::unique_ptr<HMMInitAccumulator> create_init_accumulator() const override;
        std::unique_ptr<HMMBaumWelchAccumulator> create_baum_welch_accumulator() const override;

        void init_accumulate(const Eigen::VectorXd& obs, const std::vector<std::string>& labels, HMMInitAccumulator& acc) const override;
        void init_summarize(HMMInitAccumulator& acc) override;
        
        void baum_welch_accumulate(const Eigen::VectorXd& obs, HMMBaumWelchAccumulator& acc) const override;
        void baum_welch_summarize(HMMBaumWelchAccumulator& acc) override;

    private:
        void update_baum_welch_accumulators_(const Eigen::MatrixXd& gamma, const Eigen::Tensor<double, 3>& xi, const Eigen::VectorXd& obs, HMMBaumWelchAccumulator& acc) const;
};

