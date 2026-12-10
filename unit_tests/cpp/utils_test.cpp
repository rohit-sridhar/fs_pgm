#include <gtest/gtest.h>

#include "utils.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class UtilsTest : public ::testing::Test {
protected:
    void SetUp() override {
        utils::CppLogger::set_debug_cb([this](std::string message) {
            debug_messages.push_back(std::move(message));
        });
        utils::CppLogger::set_info_cb([this](std::string message) {
            info_messages.push_back(std::move(message));
        });
        utils::CppLogger::set_warning_cb([this](std::string message) {
            warning_messages.push_back(std::move(message));
        });
        utils::CppLogger::set_error_cb([this](std::string message) {
            error_messages.push_back(std::move(message));
        });
    }

    void TearDown() override {
        utils::CppLogger::set_debug_cb({});
        utils::CppLogger::set_info_cb({});
        utils::CppLogger::set_warning_cb({});
        utils::CppLogger::set_error_cb({});
    }

    std::vector<std::string> debug_messages;
    std::vector<std::string> info_messages;
    std::vector<std::string> warning_messages;
    std::vector<std::string> error_messages;
};

TEST_F(UtilsTest, LogStreamsDispatchToTheCorrectCallbacks) {
    utils::CppLogger::log_debug() << "debug " << 1;
    utils::CppLogger::log_info() << "info " << 2;
    utils::CppLogger::log_warning() << "warning " << 3;
    utils::CppLogger::log_error() << "error " << 4;

    ASSERT_EQ(debug_messages, (std::vector<std::string>{"debug 1"}));
    ASSERT_EQ(info_messages, (std::vector<std::string>{"info 2"}));
    ASSERT_EQ(warning_messages, (std::vector<std::string>{"warning 3"}));
    ASSERT_EQ(error_messages, (std::vector<std::string>{"error 4"}));
}

TEST_F(UtilsTest, LogStreamAppliesStreamManipulators) {
    utils::CppLogger::log_info() << "first" << std::endl << "second";

    ASSERT_EQ(info_messages.size(), 1);
    EXPECT_EQ(info_messages.front(), "first\nsecond");
}

TEST_F(UtilsTest, ReportsCallbackExceptionsWithoutThrowingFromDestructor) {
    utils::CppLogger::set_info_cb([](std::string) {
        throw std::runtime_error("callback failure");
    });
    ::testing::internal::CaptureStderr();

    EXPECT_NO_THROW({
        auto stream = utils::CppLogger::log_info();
        stream << "message";
    });

    const std::string error_output = ::testing::internal::GetCapturedStderr();
    EXPECT_NE(error_output.find("Log callback failed: callback failure"), std::string::npos);
}

TEST_F(UtilsTest, ReportsUnknownCallbackExceptions) {
    utils::CppLogger::set_info_cb([](std::string) {
        throw 1;
    });
    ::testing::internal::CaptureStderr();

    {
        auto stream = utils::CppLogger::log_info();
        stream << "message";
    }

    const std::string error_output = ::testing::internal::GetCapturedStderr();
    EXPECT_NE(error_output.find("Log callback failed with an unknown exception"), std::string::npos);
}

TEST_F(UtilsTest, PrintDimsForVector) {
    Eigen::VectorXd vector(3);

    utils::print_dims(vector);

    ASSERT_EQ(info_messages.size(), 1);
    EXPECT_EQ(info_messages.front(), "Tensor Shape [Rank 1]: (3,)");
}

TEST_F(UtilsTest, PrintDimsForMatrix) {
    Eigen::MatrixXd matrix(2, 4);

    utils::print_dims(matrix);

    ASSERT_EQ(info_messages.size(), 1);
    EXPECT_EQ(info_messages.front(), "Tensor Shape [Rank 2]: (2, 4)");
}

TEST_F(UtilsTest, PrintDimsForTensor) {
    Eigen::Tensor<double, 2> tensor(2, 3);

    utils::print_dims(tensor);

    ASSERT_EQ(info_messages.size(), 1);
    EXPECT_EQ(info_messages.front(), "Tensor Shape [Rank 2]: (2, 3)");
}

TEST(VectorStreamTest, EmptyVector) {
    std::ostringstream output;
    output << std::vector<int>{};
    EXPECT_EQ(output.str(), "[]");
}

TEST(VectorStreamTest, SingleVector) {
    std::ostringstream output;
    output << std::vector<int>{42};
    EXPECT_EQ(output.str(), "[42]");
}

TEST(VectorStreamTest, MultipleVector) {
    std::ostringstream output;
    output << std::vector<std::string>{"a", "b", "c"};
    EXPECT_EQ(output.str(), "[a b c]");
}

}  // namespace
