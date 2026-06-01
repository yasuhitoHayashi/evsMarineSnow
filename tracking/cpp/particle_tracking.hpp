#ifndef PARTICLE_TRACKING_HPP
#define PARTICLE_TRACKING_HPP

#include <cstdint>
#include <vector>

struct Event {
  int x;
  int y;
  std::int64_t t; // us
};

struct ParticleResult {
  int particle_id;
  std::vector<Event> events;
};

std::vector<ParticleResult>
track_particles(const std::vector<Event> &data,
                double sigma_x, double sigma_t, int m_threshold,
                std::int64_t recent_window_us, std::int64_t retire_window_us);

#endif // PARTICLE_TRACKING_HPP
