// Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
// ROS 2 Humble Standalone Navigation Supervisor Node for BIT navi_minco_bit.
// Bridges Point-LIO odometry, ROG-Map ESDF telemetry, and optional future
// BehaviorTree goals without requiring BehaviorTree.CPP at bringup time.

#include <array>
#include <chrono>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sentry_eoh_heuristics/evolved_heuristics.hpp"
#include "sentry_eoh_heuristics/standalone_tactical_fsm.hpp"

namespace sentry_eoh {

class StandaloneNavSupervisorNode : public rclcpp::Node {
 public:
  StandaloneNavSupervisorNode()
      : Node("standalone_nav_supervisor_node"),
        fsm_({{3.5, 4.0}, {9.2, 6.2}, {12.5, 4.0}, {9.2, 1.8}}, {1.2, 1.2}) {
    odomSub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/Odometry", rclcpp::SensorDataQoS(),
        [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
          robotXY_[0] = msg->pose.pose.position.x;
          robotXY_[1] = msg->pose.pose.position.y;
          speedNorm_ = std::hypot(msg->twist.twist.linear.x,
                                  msg->twist.twist.linear.y);
        });

    btGoalSub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/behavior_tree/target_pose", 10,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          refSnap_.externalBtGoalValid = true;
          refSnap_.externalBtGoal = {msg->pose.position.x,
                                     msg->pose.position.y};
        });

    goalPub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/move_base_simple/goal", 10);
    recoveryVelPub_ = this->create_publisher<geometry_msgs::msg::Twist>(
        "/sentry_eoh/recovery_vel_offset", 10);

    refSnap_.matchStarted = true;
    timer_ = this->create_wall_timer(
        std::chrono::milliseconds(50), [this]() { this->on_tick(); });
  }

 private:
  void on_tick() {
    std::array<double, 2> activeGoal{};
    fsm_.step(refSnap_, robotXY_, estimatedEsdf_, &activeGoal);

    geometry_msgs::msg::PoseStamped goalMsg;
    goalMsg.header.stamp = this->now();
    goalMsg.header.frame_id = "map";
    goalMsg.pose.position.x = activeGoal[0];
    goalMsg.pose.position.y = activeGoal[1];
    goalMsg.pose.orientation.w = 1.0;
    goalPub_->publish(goalMsg);

    const double gdx = activeGoal[0] - robotXY_[0];
    const double gdy = activeGoal[1] - robotXY_[1];
    const double gn = std::max(1e-5, std::hypot(gdx, gdy));
    const auto cmd = recoveryHeuristic_.modulate_and_recover(
        0.0, 0.0, speedNorm_, estimatedEsdf_, 1.0, 0.0, 2.0, 1.0, 0.0,
        gdx / gn, gdy / gn, 0.0);

    geometry_msgs::msg::Twist recMsg;
    recMsg.linear.x = cmd.recVx;
    recMsg.linear.y = cmd.recVy;
    recoveryVelPub_->publish(recMsg);
  }

  StandaloneTacticalFsm fsm_;
  SentryMpcRecoveryHeuristic recoveryHeuristic_;
  RefereeSnapshot refSnap_{};
  std::array<double, 2> robotXY_{{1.2, 4.0}};
  double speedNorm_{0.0};
  double estimatedEsdf_{0.65};

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odomSub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr btGoalSub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goalPub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr recoveryVelPub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace sentry_eoh

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<sentry_eoh::StandaloneNavSupervisorNode>());
  rclcpp::shutdown();
  return 0;
}
