// Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
// Zero-allocation C++17 header-only co-evolved heuristics (H1*, H2*, H3*)
// transpiled from Nav-EoH for drop-in integration into BIT navi_minco_bit
// (ROG-Map + 20Hz MINCO + 100Hz SE(2) qpOASES MPC).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace sentry_eoh {

struct MincoSegmentAllocation {
  double segmentDurationSec;
  double corridorRepulsionGain;
};

struct MpcModulationCommand {
  double qLon;
  double qLat;
  double rDamp;
  double recVx;
  double recVy;
};

// ---------------------------------------------------------------------------
// Task H1* (Level-2 Multi-Function): ROG-Map Tactical Kinodynamic A* Scorer
// Hooks into: rog_map ProjectionLayer / A* node expansion priority queue
// ---------------------------------------------------------------------------
inline double compute_barrier_and_tactical_risk(
    double esdf_clearance, double terrain_slope, double tactical_exposure,
    double dyn_clearance, double dyn_closing_speed) noexcept {
  const double margin = esdf_clearance - 0.28;
  double static_cbf = 0.0;
  if (margin < 0.34) {
    const double clamped_m = std::max<double>(0.015, margin);
    const double inv_gap = 0.34 - clamped_m;
    static_cbf =
        5.4 * (inv_gap * inv_gap) / (std::max<double>(0.025, margin) + 0.035);
  } else {
    static_cbf = 0.06 * std::exp(-3.0 * (margin - 0.34));
  }

  double cone_threat = 0.0;
  if (dyn_clearance < 1.35) {
    const double ttc_denom = std::max<double>(0.18, dyn_clearance + 0.22);
    cone_threat = (1.35 - dyn_clearance) *
                  (1.35 + 1.15 * dyn_closing_speed) / ttc_denom;
  }

  const double terrain_tactical =
      0.95 * (terrain_slope * terrain_slope) +
      0.28 * tactical_exposure * (1.0 + 0.6 * terrain_slope);
  return static_cbf + cone_threat + terrain_tactical;
}

inline double score_tactical_node(
    double step_dist, double goal_dist, double esdf_clearance,
    double terrain_slope, double tactical_exposure, double dyn_clearance,
    double dyn_closing_speed, double heading_align) noexcept {
  const double risk = compute_barrier_and_tactical_risk(
      esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance,
      dyn_closing_speed);
  const double momentum_smoothing = 0.11 * (1.0 - heading_align);
  const double edge_cost = step_dist * (1.0 + risk + momentum_smoothing);
  return edge_cost + 1.035 * goal_dist;
}

// ---------------------------------------------------------------------------
// Task H2* (Level-1 Single-Function): MINCO Spatio-Temporal Time Allocator
// Hooks into: MINCO trajectory initial T_i vector & ESDF corridor penalty
// ---------------------------------------------------------------------------
inline MincoSegmentAllocation allocate_minco_segment_time(
    double seg_length, double turn_angle, double min_esdf,
    double terrain_slope, double dyn_risk, double entry_speed,
    double v_max) noexcept {
  const double net_clear = std::max<double>(0.02, min_esdf - 0.28);
  const double clear_scale = std::min<double>(1.0, 0.52 + 2.1 * net_clear);
  const double slope_scale = 1.0 - 0.26 * terrain_slope;
  const double v_cruise =
      std::max<double>(0.55, 0.93 * v_max * clear_scale * slope_scale);

  const double a_lat_safe =
      std::max<double>(1.1, 3.8 * clear_scale * slope_scale);
  const double t_centripetal =
      (turn_angle > 0.05)
          ? std::sqrt(seg_length * turn_angle / a_lat_safe)
          : 0.0;
  const double t_cruise = seg_length / v_cruise;

  const double inertia_blend =
      0.05 * std::abs(entry_speed - v_cruise) / std::max<double>(1.0, v_max);
  const double dyn_dilation = 0.09 * dyn_risk * (1.0 + 0.5 * turn_angle);
  const double seg_time =
      std::max<double>(t_cruise, 0.82 * t_cruise + 0.55 * t_centripetal) +
      inertia_blend + dyn_dilation;

  const double corridor_gain = std::min<double>(
      0.72, 0.24 + 0.34 * std::exp(-4.5 * net_clear) + 0.14 * dyn_risk);
  return {std::max<double>(0.14, seg_time), corridor_gain};
}

// ---------------------------------------------------------------------------
// Task H3* (Level-3 Stateful Class): SE(2) MPC Weight Modulator & Vortex Escape
// Hooks into: 100Hz SE(2) qpOASES MPC Q/R matrix builder & ESDF recovery loop
// ---------------------------------------------------------------------------
class SentryMpcRecoveryHeuristic {
 public:
  void reset() noexcept {
    stagnationEma_ = 0.0;
    chirality_ = 1.0;
    chiralityLockedSteps_ = 0;
  }

  MpcModulationCommand modulate_and_recover(
      double /*pos_err_lon*/, double pos_err_lat, double speed_norm,
      double esdf_dist, double esdf_gx, double esdf_gy, double dyn_dist,
      double dyn_ux, double dyn_uy, double goal_ux, double goal_uy,
      double terrain_slope) noexcept {
    const double net_clear = std::max<double>(0.01, esdf_dist - 0.28);
    const double is_slow = (speed_norm < 0.42) ? 1.0 : 0.0;
    stagnationEma_ = 0.90 * stagnationEma_ + 0.10 * is_slow;

    const double tightness = std::exp(-5.0 * net_clear);
    const double q_lat =
        5.6 + 6.8 * tightness +
        1.5 * std::min<double>(1.0, std::abs(pos_err_lat) / 0.25);
    const double q_lon = 5.2 * (1.0 - 0.28 * tightness);
    const double r_damp = 0.19 + 0.32 * terrain_slope + 0.16 * tightness;

    double rec_vx = 0.0;
    double rec_vy = 0.0;

    if (esdf_dist < 0.40) {
      const double pen = 0.40 - esdf_dist;
      const double n_gain =
          std::min<double>(1.9, 2.6 * pen / (net_clear + 0.045));
      rec_vx += n_gain * esdf_gx;
      rec_vy += n_gain * esdf_gy;
    }

    if (dyn_dist < 0.38) {
      const double d_pen = 0.38 - dyn_dist;
      double dt_x = -dyn_uy;
      double dt_y = dyn_ux;
      if ((dt_x * goal_ux + dt_y * goal_uy) < 0.0) {
        dt_x = -dt_x;
        dt_y = -dt_y;
      }
      rec_vx += 1.65 * d_pen * (0.65 * dyn_ux + 0.55 * dt_x);
      rec_vy += 1.65 * d_pen * (0.65 * dyn_uy + 0.55 * dt_y);
    }

    const double grad_dot_goal = esdf_gx * goal_ux + esdf_gy * goal_uy;
    if ((stagnationEma_ > 0.32 && esdf_dist < 0.85) ||
        (grad_dot_goal < -0.30 && esdf_dist < 0.52)) {
      const double tx = -esdf_gy;
      const double ty = esdf_gx;
      if (chiralityLockedSteps_ <= 0) {
        const double proj = tx * goal_ux + ty * goal_uy;
        chirality_ = (proj >= -0.02) ? 1.0 : -1.0;
        chiralityLockedSteps_ = 35;
      } else {
        --chiralityLockedSteps_;
      }
      const double vortex_mag =
          std::min<double>(1.65, 0.75 + 1.15 * stagnationEma_);
      rec_vx += vortex_mag * (chirality_ * tx + 0.25 * esdf_gx);
      rec_vy += vortex_mag * (chirality_ * ty + 0.25 * esdf_gy);
    } else if (chiralityLockedSteps_ > 0) {
      --chiralityLockedSteps_;
    }

    return {q_lon, q_lat, r_damp, rec_vx, rec_vy};
  }

 private:
  double stagnationEma_{0.0};
  double chirality_{1.0};
  int chiralityLockedSteps_{0};
};

}  // namespace sentry_eoh
