import math
import numpy as np
from py_training.utils import get_shortest_distance_on_torus
from py_training.config import config as WORLD_CONFIG

class BehaviorMetrics:
    """
    Compute per-step behavior/environment metrics.
    All distances are normalized by vision radius when used in progress metrics.
    """
    def __init__(self, config):
        self.cfg = getattr(config, "metrics", None)
        self.per_k_steps = self._get_cfg("per_k_steps", 1000)
        self.spin_speed_thresh = self._get_cfg("spin_speed_thresh", 0.2)
        self.spin_omega_thresh = self._get_cfg("spin_omega_thresh", 2.0)
        self.lunge_success_window = self._get_cfg("lunge_success_window", 20)
        self.lunge_success_min_gain_frac = self._get_cfg("lunge_success_min_gain_frac", 0.2)
        self.lunge_gain_buffer = self._get_cfg("lunge_gain_buffer", 1000)
        self.reset()

    def _get_cfg(self, key, default):
        if self.cfg is None:
            return default
        return getattr(self.cfg, key, default)

    def reset(self):
        self.last_food_dhat = {}
        self.last_pred_dhat = {}
        self.last_prey_dhat = {}
        self.last_pred_min_dist = {}
        self.last_energy_pred = {}
        self.last_energy_prey = {}
        self.pending_lunge = {}
        self.lunge_attempts = 0
        self.lunge_successes = 0
        self.lunge_distance_gains = []
        self._last_lunge_attempts = 0
        self._last_lunge_successes = 0

    def update(self, world, dt):
        preys = world.preys
        predators = world.predators
        foods = world.foods

        metrics = {}

        # Population
        metrics["prey_alive"] = len(preys)
        metrics["predator_alive"] = len(predators)
        metrics["prey_deaths"] = world.deaths_prey
        metrics["predator_deaths"] = world.deaths_predator

        # Resources
        metrics["food_count"] = len(foods)
        metrics["food_spawned"] = world.step_counters.get("food_spawned", 0)
        metrics["food_eaten_events"] = world.step_counters.get("food_eaten", 0)
        metrics["food_energy_consumed"] = world.step_counters.get("food_energy_consumed", 0.0)
        metrics["kills"] = world.step_counters.get("kills", 0)
        metrics["food_energy_mean"] = float(np.mean([f.energy for f in foods])) if foods else 0.0

        # Energy means and deltas
        prey_energy = [p.energy for p in preys]
        pred_energy = [p.energy for p in predators]
        metrics["prey_energy_mean"] = float(np.mean(prey_energy)) if prey_energy else 0.0
        metrics["predator_energy_mean"] = float(np.mean(pred_energy)) if pred_energy else 0.0

        prey_delta = []
        for p in preys:
            last = self.last_energy_prey.get(p.id)
            if last is not None:
                prey_delta.append((p.energy - last) / max(dt, 1e-6))
            self.last_energy_prey[p.id] = p.energy
        for pid in list(self.last_energy_prey.keys()):
            if not any(p.id == pid for p in preys):
                self.last_energy_prey.pop(pid, None)

        pred_delta = []
        for p in predators:
            last = self.last_energy_pred.get(p.id)
            if last is not None:
                pred_delta.append((p.energy - last) / max(dt, 1e-6))
            self.last_energy_pred[p.id] = p.energy
        for pid in list(self.last_energy_pred.keys()):
            if not any(p.id == pid for p in predators):
                self.last_energy_pred.pop(pid, None)

        metrics["prey_delta_energy_mean"] = float(np.mean(prey_delta)) if prey_delta else 0.0
        metrics["predator_delta_energy_mean"] = float(np.mean(pred_delta)) if pred_delta else 0.0

        # Encounters and progress
        # d_hat = clamp(d / R, 0, 1)
        # ForagingProgress = d_hat_prev - d_hat_now (prey -> nearest food)
        # EvasionProgress = d_hat_now - d_hat_prev (prey -> nearest predator)
        # ChaseProgress = d_hat_prev - d_hat_now (predator -> nearest prey)
        pred_encounters = 0
        prey_threats = 0
        pred_min_dists = []
        prey_min_dists = []
        closing_speeds = []
        chase_progress = []
        evasion_progress = []
        foraging_progress = []

        # Precompute for speed
        for pred in predators:
            min_dist = math.inf
            for prey in preys:
                d = get_shortest_distance_on_torus(pred.x, pred.y, prey.x, prey.y)
                if d < min_dist:
                    min_dist = d
            if min_dist < math.inf and min_dist <= pred.vision_radius:
                pred_encounters += 1
                pred_min_dists.append(min_dist)
                d_hat = min(1.0, max(0.0, min_dist / max(pred.vision_radius, 1e-6)))
                last_hat = self.last_prey_dhat.get(pred.id)
                if last_hat is not None:
                    chase_progress.append(last_hat - d_hat)
                self.last_prey_dhat[pred.id] = d_hat

                last_dist = self.last_pred_min_dist.get(pred.id)
                if last_dist is not None:
                    closing_speeds.append((last_dist - min_dist) / max(dt, 1e-6))
                self.last_pred_min_dist[pred.id] = min_dist
            else:
                self.last_prey_dhat.pop(pred.id, None)
                self.last_pred_min_dist.pop(pred.id, None)

        for prey in preys:
            # Threat from predators
            min_dist = math.inf
            for pred in predators:
                d = get_shortest_distance_on_torus(prey.x, prey.y, pred.x, pred.y)
                if d < min_dist:
                    min_dist = d
            if min_dist < math.inf and min_dist <= prey.vision_radius:
                prey_threats += 1
                prey_min_dists.append(min_dist)
                d_hat = min(1.0, max(0.0, min_dist / max(prey.vision_radius, 1e-6)))
                last_hat = self.last_pred_dhat.get(prey.id)
                if last_hat is not None:
                    evasion_progress.append(d_hat - last_hat)
                self.last_pred_dhat[prey.id] = d_hat
            else:
                self.last_pred_dhat.pop(prey.id, None)

            # Foraging (food)
            min_food = math.inf
            for food in foods:
                d = get_shortest_distance_on_torus(prey.x, prey.y, food.x, food.y)
                if d < min_food:
                    min_food = d
            if min_food < math.inf and min_food <= prey.vision_radius:
                d_hat = min(1.0, max(0.0, min_food / max(prey.vision_radius, 1e-6)))
                last_hat = self.last_food_dhat.get(prey.id)
                if last_hat is not None:
                    foraging_progress.append(last_hat - d_hat)
                self.last_food_dhat[prey.id] = d_hat
            else:
                self.last_food_dhat.pop(prey.id, None)

        metrics["predator_encounter_rate"] = (pred_encounters / len(predators)) if predators else 0.0
        metrics["prey_threat_rate"] = (prey_threats / len(preys)) if preys else 0.0
        metrics["predator_min_dist_mean"] = float(np.mean(pred_min_dists)) if pred_min_dists else 0.0
        metrics["prey_min_dist_mean"] = float(np.mean(prey_min_dists)) if prey_min_dists else 0.0
        metrics["closing_speed_mean"] = float(np.mean(closing_speeds)) if closing_speeds else 0.0

        metrics["chase_progress_mean"] = float(np.mean(chase_progress)) if chase_progress else 0.0
        metrics["evasion_progress_mean"] = float(np.mean(evasion_progress)) if evasion_progress else 0.0
        metrics["foraging_progress_mean"] = float(np.mean(foraging_progress)) if foraging_progress else 0.0

        # Group cohesion (prey nearest neighbor distance)
        nn_dists = []
        if len(preys) >= 2:
            for i, p in enumerate(preys):
                best = math.inf
                for j, q in enumerate(preys):
                    if i == j:
                        continue
                    d = get_shortest_distance_on_torus(p.x, p.y, q.x, q.y)
                    if d < best:
                        best = d
                if best < math.inf:
                    nn_dists.append(best)
        metrics["group_cohesion_mean"] = float(np.mean(nn_dists)) if nn_dists else 0.0
        if nn_dists:
            metrics["group_cohesion_p25"] = float(np.percentile(nn_dists, 25))
            metrics["group_cohesion_p50"] = float(np.percentile(nn_dists, 50))
            metrics["group_cohesion_p75"] = float(np.percentile(nn_dists, 75))
        else:
            metrics["group_cohesion_p25"] = 0.0
            metrics["group_cohesion_p50"] = 0.0
            metrics["group_cohesion_p75"] = 0.0

        # Stationary spin rate (prey)
        # spin if speed < v_thresh and |omega| > omega_thresh
        spin_count = 0
        speed_multiplier = WORLD_CONFIG['speed']['multiplier']
        for p in preys:
            speed = math.sqrt(p.vx * p.vx + p.vy * p.vy) / max(speed_multiplier, 1e-6)
            if speed < self.spin_speed_thresh and abs(p.omega) > self.spin_omega_thresh:
                spin_count += 1
        metrics["stationary_spin_rate"] = (spin_count / len(preys)) if preys else 0.0

        # Lunge metrics (predator)
        # LungeSuccessRate: lunge attempt that is followed by a kill within a window
        lunge_active = 0
        lunge_timer_sum = 0.0
        for pred in predators:
            if pred.is_lunging:
                lunge_active += 1
                lunge_timer_sum += pred.lunge_timer
            if getattr(pred, "lunge_started", False):
                self.lunge_attempts += 1
                # establish window for success and distance gain
                start_dist = math.inf
                for prey in preys:
                    d = get_shortest_distance_on_torus(pred.x, pred.y, prey.x, prey.y)
                    if d < start_dist:
                        start_dist = d
                self.pending_lunge[pred.id] = {
                    "remaining": self.lunge_success_window,
                    "start_dist": start_dist,
                    "best_dist": start_dist,
                }
                pred.lunge_started = False

        # Update lunge windows
        for pred_id in list(self.pending_lunge.keys()):
            state = self.pending_lunge[pred_id]
            if state["remaining"] <= 0:
                if math.isfinite(state["start_dist"]) and math.isfinite(state["best_dist"]):
                    self.lunge_distance_gains.append(state["start_dist"] - state["best_dist"])
                    if len(self.lunge_distance_gains) > self.lunge_gain_buffer:
                        self.lunge_distance_gains = self.lunge_distance_gains[-self.lunge_gain_buffer:]
                self.pending_lunge.pop(pred_id, None)
                continue
            # update best dist
            pred = next((p for p in predators if p.id == pred_id), None)
            if pred is not None and preys:
                min_dist = min(get_shortest_distance_on_torus(pred.x, pred.y, prey.x, prey.y) for prey in preys)
                if min_dist < state["best_dist"]:
                    state["best_dist"] = min_dist
            state["remaining"] -= 1

        # Success: kill within window
        kills = world.step_counters.get("kills", 0)
        if kills > 0 and self.pending_lunge:
            for pred_id in list(self.pending_lunge.keys()):
                if kills <= 0:
                    break
                self.lunge_successes += 1
                self.pending_lunge.pop(pred_id, None)
                kills -= 1

        metrics["predator_lunge_rate"] = (lunge_active / len(predators)) if predators else 0.0
        metrics["predator_lunge_mean_duration"] = (lunge_timer_sum / lunge_active) if lunge_active > 0 else 0.0
        # Record new attempts/successes in this step via deltas
        # We expose cumulative deltas to the logger by storing current totals on the instance.
        if not hasattr(self, "_last_lunge_attempts"):
            self._last_lunge_attempts = 0
            self._last_lunge_successes = 0
        metrics["predator_lunge_attempts"] = self.lunge_attempts - self._last_lunge_attempts
        metrics["predator_lunge_successes"] = self.lunge_successes - self._last_lunge_successes
        self._last_lunge_attempts = self.lunge_attempts
        self._last_lunge_successes = self.lunge_successes

        metrics["predator_lunge_distance_gain_mean"] = float(np.mean(self.lunge_distance_gains)) if self.lunge_distance_gains else 0.0

        # Births
        metrics["prey_births"] = world.step_counters.get("prey_births", 0)
        metrics["predator_births"] = world.step_counters.get("predator_births", 0)

        return metrics
