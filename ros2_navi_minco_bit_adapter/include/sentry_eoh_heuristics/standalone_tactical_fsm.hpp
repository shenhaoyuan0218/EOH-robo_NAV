// Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
// Standalone BehaviorTree-free Tactical & Planning Finite State Machine (FSM).
// Enables full autonomous operation of BIT navi_minco_bit (patrol, raid, retreat,
// and ESDF vortex recovery) before the team's custom BehaviorTree.CPP is integrated,
// while exposing a clean external goal override contract for future BT hookup.

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sentry_eoh {

enum class TacticalMode : std::uint8_t {
  kIdleWaitMatch = 0,
  kPatrolRoute = 1,
  kExternalBtGoal = 2,
  kLowHpRetreatSupply = 3,
  kEsdfVortexRecovery = 4,
  kEmergencyStop = 5,
};

struct RefereeSnapshot {
  bool matchStarted{false};
  int currentHp{400};
  int maxHp{400};
  int projectileAllowance{200};
  bool externalBtGoalValid{false};
  std::array<double, 2> externalBtGoal{{0.0, 0.0}};
};

class StandaloneTacticalFsm {
 public:
  StandaloneTacticalFsm(std::vector<std::array<double, 2>> patrolWaypoints,
                        std::array<double, 2> supplyZoneXY)
      : patrolWaypoints_(std::move(patrolWaypoints)),
        supplyZoneXY_(supplyZoneXY) {}

  TacticalMode step(const RefereeSnapshot& ref,
                    const std::array<double, 2>& robotXY,
                    double currentEsdfClearance,
                    std::array<double, 2>* activeGoalOut) noexcept {
    if (!ref.matchStarted) {
      mode_ = TacticalMode::kIdleWaitMatch;
      *activeGoalOut = robotXY;
      return mode_;
    }

    if (currentEsdfClearance < 0.05) {
      mode_ = TacticalMode::kEmergencyStop;
      *activeGoalOut = robotXY;
      return mode_;
    }

    if (currentEsdfClearance < 0.34) {
      mode_ = TacticalMode::kEsdfVortexRecovery;
    } else if (ref.currentHp < 0.30 * ref.maxHp ||
               ref.projectileAllowance <= 10) {
      mode_ = TacticalMode::kLowHpRetreatSupply;
      *activeGoalOut = supplyZoneXY_;
      return mode_;
    } else if (ref.externalBtGoalValid) {
      // Seamless future handoff when the team's BehaviorTree.CPP is plugged in
      mode_ = TacticalMode::kExternalBtGoal;
      *activeGoalOut = ref.externalBtGoal;
      return mode_;
    } else {
      mode_ = TacticalMode::kPatrolRoute;
    }

    if (patrolWaypoints_.empty()) {
      *activeGoalOut = robotXY;
      return mode_;
    }

    const auto& target = patrolWaypoints_[waypointIdx_];
    const double dist =
        std::hypot(target[0] - robotXY[0], target[1] - robotXY[1]);
    if (dist < 0.38) {
      waypointIdx_ = (waypointIdx_ + 1) % patrolWaypoints_.size();
    }
    *activeGoalOut = patrolWaypoints_[waypointIdx_];
    return mode_;
  }

  TacticalMode current_mode() const noexcept { return mode_; }

 private:
  std::vector<std::array<double, 2>> patrolWaypoints_;
  std::array<double, 2> supplyZoneXY_;
  std::size_t waypointIdx_{0};
  TacticalMode mode_{TacticalMode::kIdleWaitMatch};
};

}  // namespace sentry_eoh
