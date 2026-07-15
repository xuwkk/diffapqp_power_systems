import torch
import numpy as np
import psutil
import os
import time
import threading


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}

class AccuracyMetrics:
    
    def __init__(self) -> None:
        
        self.n_samples = 0
        
        self.load_mse = 0.0
        self.solar_mse = 0.0
        self.wind_mse = 0.0
        self.all_mse = 0.0

        self.load_ape_sum = 0.0
        self.solar_ape_sum = 0.0
        self.wind_ape_sum = 0.0
        
        self.load_nonzero_count = 0
        self.solar_nonzero_count = 0
        self.wind_nonzero_count = 0

    def update(
        self,
        predicted_dict: dict[str, torch.Tensor],
        true_dict: dict[str, torch.Tensor],
        *,
        mape_ignore_threshold: float,
        with_backward: bool = False,
    ) -> None:
        n_samples = int(predicted_dict["load"].shape[0])

        load_mse, load_ape_sum, load_nonzero_count = self.compute_forecast_accuracy(
            predicted_dict["load"],
            true_dict["load"],
            mape_ignore_threshold,
        )
        solar_mse, solar_ape_sum, solar_nonzero_count = self.compute_forecast_accuracy(
            predicted_dict["solar"],
            true_dict["solar"],
            mape_ignore_threshold,
        )
        wind_mse, wind_ape_sum, wind_nonzero_count = self.compute_forecast_accuracy(
            predicted_dict["wind"],
            true_dict["wind"],
            mape_ignore_threshold,
        )
        all_mse = (load_mse + solar_mse + wind_mse) / 3

        if with_backward:
            all_mse.backward()

        self.load_mse += load_mse.detach() * n_samples
        self.solar_mse += solar_mse.detach() * n_samples
        self.wind_mse += wind_mse.detach() * n_samples
        self.all_mse += all_mse.detach() * n_samples

        self.load_ape_sum += load_ape_sum.detach()
        self.solar_ape_sum += solar_ape_sum.detach()
        self.wind_ape_sum += wind_ape_sum.detach()
        self.load_nonzero_count += int(load_nonzero_count.item())
        self.solar_nonzero_count += int(solar_nonzero_count.item())
        self.wind_nonzero_count += int(wind_nonzero_count.item())
        
        self.n_samples += n_samples

    def average(self) -> None:
        n_samples = max(self.n_samples, 1)
        self.load_mse /= n_samples
        self.solar_mse /= n_samples
        self.wind_mse /= n_samples
        self.all_mse /= n_samples
        
        # Devide by the total number of nonzero elements in the actual values
        self.load_mape = self.load_ape_sum / max(self.load_nonzero_count, 1)
        self.solar_mape = self.solar_ape_sum / max(self.solar_nonzero_count, 1)
        self.wind_mape = self.wind_ape_sum / max(self.wind_nonzero_count, 1)
        self.all_mape = (self.load_mape + self.solar_mape + self.wind_mape) / 3

    @staticmethod
    def compute_forecast_accuracy(
        predicted: torch.Tensor,
        actual: torch.Tensor,
        mape_ignore_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = torch.abs(actual) > mape_ignore_threshold
        if torch.any(mask):
            # sum of the absolute percentage error with nonzero actual values
            ape_sum = torch.sum(
                torch.abs(predicted[mask] - actual[mask]) / torch.abs(actual[mask])
            )
        else:
            ape_sum = torch.zeros(
                (),
                dtype=predicted.dtype,
                device=predicted.device,
            )
        mse = torch.mean((predicted - actual) ** 2)
        return mse, ape_sum, mask.sum().detach()



class DecisionMetrics:
    
    # store the actual cost
    def __init__(self) -> None:
        self.n_samples = 0
        self.total_cost = 0.0
        self.cost = 0.0
    
    def update(self, cost: torch.Tensor, with_backward: bool = False, dfl_loss_scale: float = 1.0) -> torch.Tensor:
        # Cost is expected as per-sample values with shape (batch,).
        # cost is not scaled
        if cost.ndim != 1:
            raise ValueError(f"Expected per-sample cost tensor with shape (batch,), got {tuple(cost.shape)}")
        n_samples = int(cost.shape[0])
        self.n_samples += n_samples
        
        # ! backward pass is based on the scaled dfl loss
        loss = torch.mean(cost) / dfl_loss_scale
        
        # ! the reported cost is the actual RD cost
        self.total_cost += float(torch.sum(cost.detach()).item()) 
        return loss
    
    def average(self) -> float:
        self.cost = self.total_cost / max(self.n_samples, 1)

class DecisionMetricsCounterfactual:
    def __init__(self) -> None:
        self.n_samples = 0
        self.cost = 0.0
    
    def update(self, cost: torch.Tensor, true_cost: float, with_backward: bool = False, dfl_loss_scale: float = 1.0) -> torch.Tensor:
        # the cost is not scaled
        n_samples = int(cost.shape[0])
        self.n_samples += n_samples
        
        # rescaled cost for computing the cost mse
        loss = torch.mean((cost / dfl_loss_scale - true_cost / dfl_loss_scale) ** 2)
        
        self.cost += float(loss.detach().item() * n_samples)
        return loss
    
    def average(self) -> float:
        self.cost /= max(self.n_samples, 1)

class TimeMetrics:
    
    def __init__(self) -> None:
        self.forward_pass_nn_time = 0.0
        self.forward_pass_opt_time = 0.0
        self.backward_pass_opt_time = 0.0
        self.backward_pass_nn_time = 0.0
        self.backward_pass_time = 0.0
    
    def update(self, forward_pass_nn_time: float, 
            forward_pass_opt_time: float, 
            backward_pass_time: float = 0.0,
            backward_pass_opt_time: float = 0.0,
            backward_pass_nn_time: float = 0.0) -> None:
        self.forward_pass_nn_time += forward_pass_nn_time
        self.forward_pass_opt_time += forward_pass_opt_time
        self.backward_pass_opt_time += backward_pass_opt_time
        self.backward_pass_nn_time += backward_pass_nn_time
        self.backward_pass_time += backward_pass_time

class ResourceMetrics:
    def __init__(self):
        self.cpu_mean_percent = []
        self.cpu_peak_percent = []
        self.effective_cores_mean = []
        self.effective_cores_peak = []
        self.system_memory_baseline_mb = []
        self.system_memory_mean_mb = []
        self.system_memory_peak_mb = []
        self.system_memory_mean_delta_mb = []
        self.system_memory_peak_delta_mb = []
    
    def update(self, cpu_resource_stats: dict, memory_resource_stats: dict) -> None:
        self.cpu_mean_percent.append(cpu_resource_stats["cpu_mean_percent"])
        self.cpu_peak_percent.append(cpu_resource_stats["cpu_peak_percent"])
        self.effective_cores_mean.append(cpu_resource_stats["effective_cores_mean"])
        self.effective_cores_peak.append(cpu_resource_stats["effective_cores_peak"])
        self.system_memory_baseline_mb.append(memory_resource_stats["system_memory_baseline_mb"])
        self.system_memory_mean_mb.append(memory_resource_stats["system_memory_mean_mb"])
        self.system_memory_peak_mb.append(memory_resource_stats["system_memory_peak_mb"])
        self.system_memory_mean_delta_mb.append(memory_resource_stats["system_memory_mean_delta_mb"])
        self.system_memory_peak_delta_mb.append(memory_resource_stats["system_memory_peak_delta_mb"])
    
    def average(self):
        
        self.cpu_mean_percent = np.mean(self.cpu_mean_percent)
        self.cpu_peak_percent = np.max(self.cpu_peak_percent)
        self.effective_cores_mean = np.mean(self.effective_cores_mean)
        self.effective_cores_peak = np.max(self.effective_cores_peak)
        self.system_memory_baseline_mb = np.mean(self.system_memory_baseline_mb)
        self.system_memory_mean_mb = np.mean(self.system_memory_mean_mb)
        self.system_memory_peak_mb = np.max(self.system_memory_peak_mb)
        self.system_memory_mean_delta_mb = np.mean(self.system_memory_mean_delta_mb)
        self.system_memory_peak_delta_mb = np.max(self.system_memory_peak_delta_mb)

RESOURCE_SAMPLE_INTERVAL_SECONDS = 0.05

class ResourceUsageSampler:
    """Sample process CPU usage and system-wide memory usage."""

    def __init__(self, interval=RESOURCE_SAMPLE_INTERVAL_SECONDS):
        self.interval = interval
        self.cpu_samples = []
        self.cpu_sample_durations = []
        self.memory_samples_mb = []
        self.baseline_memory_mb = np.nan
        self._running = False
        self._thread = None
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._last_cpu_times = {}
        self._last_cpu_sample_time = None
        self._last_cpu_sample_duration = np.nan

    def _child_processes(self):
        if self._process is None:
            return []
        try:
            return self._process.children(recursive=True)
        except psutil.Error:
            return []

    @staticmethod
    def _process_key(process):
        try:
            return process.pid, process.create_time()
        except psutil.Error:
            return None

    @staticmethod
    def _process_cpu_time(process):
        try:
            cpu_times = process.cpu_times()
        except psutil.Error:
            return None
        return float(cpu_times.user + cpu_times.system)

    def _sample_cpu_percent(self):
        if self._process is None:
            return np.nan

        now = time.monotonic()
        wall_delta = (
            None
            if self._last_cpu_sample_time is None
            else now - self._last_cpu_sample_time
        )
        current_cpu_times = {}
        cpu_time_delta = 0.0

        # Compute CPU usage from process CPU-time deltas instead of
        # psutil.cpu_percent(interval=None). cpu_percent is stateful per
        # Process object, so rediscovering child processes on every sample can
        # severely undercount multiprocessing workers.
        for process in [self._process, *self._child_processes()]:
            key = self._process_key(process)
            if key is None:
                continue
            cpu_time = self._process_cpu_time(process)
            if cpu_time is None:
                continue
            current_cpu_times[key] = cpu_time

            previous_cpu_time = self._last_cpu_times.get(key)
            if previous_cpu_time is not None:
                cpu_time_delta += max(0.0, cpu_time - previous_cpu_time)

        self._last_cpu_times = current_cpu_times
        self._last_cpu_sample_time = now

        if wall_delta is None or wall_delta <= 0:
            self._last_cpu_sample_duration = np.nan
            return np.nan
        self._last_cpu_sample_duration = wall_delta
        return 100.0 * cpu_time_delta / wall_delta

    def _sample_memory_mb(self):
        if psutil is None:
            return np.nan
        try:
            return psutil.virtual_memory().used / (1024.0**2)
        except psutil.Error:
            return np.nan

    def _run(self):
        while self._running:
            time.sleep(self.interval)
            if not self._running:
                break
            self.cpu_samples.append(self._sample_cpu_percent())
            self.cpu_sample_durations.append(self._last_cpu_sample_duration)
            self.memory_samples_mb.append(self._sample_memory_mb())

    def __enter__(self):
        if self._process is None:
            return self
        self.baseline_memory_mb = self._sample_memory_mb()
        self._sample_cpu_percent()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._running = False
        if self._thread is not None:
            self._thread.join()
        if self._process is not None:
            self.cpu_samples.append(self._sample_cpu_percent())
            self.cpu_sample_durations.append(self._last_cpu_sample_duration)
            self.memory_samples_mb.append(self._sample_memory_mb())

    def summary(self):
        cpu_samples = np.asarray(self.cpu_samples, dtype=float)
        cpu_durations = np.asarray(self.cpu_sample_durations, dtype=float)
        cpu_mask = (
            np.isfinite(cpu_samples)
            & np.isfinite(cpu_durations)
            & (cpu_durations > 0)
        )
        cpu_samples = cpu_samples[cpu_mask]
        cpu_durations = cpu_durations[cpu_mask]
        memory_samples = np.asarray(self.memory_samples_mb, dtype=float)
        memory_samples = memory_samples[np.isfinite(memory_samples)]

        mean_percent = (
            float(np.average(cpu_samples, weights=cpu_durations))
            if cpu_samples.size > 0
            else np.nan
        )
        peak_percent = float(np.max(cpu_samples)) if cpu_samples.size > 0 else np.nan
        memory_mean_mb = float(np.mean(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_peak_mb = float(np.max(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_mean_delta_mb = memory_mean_mb - self.baseline_memory_mb
        memory_peak_delta_mb = memory_peak_mb - self.baseline_memory_mb

        return {
            "cpu_mean_percent": mean_percent,
            "cpu_peak_percent": peak_percent,
            "effective_cores_mean": mean_percent / 100.0,
            "effective_cores_peak": peak_percent / 100.0,
            "system_memory_baseline_mb": float(self.baseline_memory_mb),
            "system_memory_mean_mb": memory_mean_mb,
            "system_memory_peak_mb": memory_peak_mb,
            "system_memory_mean_delta_mb": memory_mean_delta_mb,
            "system_memory_peak_delta_mb": memory_peak_delta_mb,
        }


def cpu_stats_from_sampler(resource_sampler):
    """Extract process CPU statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "cpu_mean_percent": resource_stats["cpu_mean_percent"],
        "cpu_peak_percent": resource_stats["cpu_peak_percent"],
        "effective_cores_mean": resource_stats["effective_cores_mean"],
        "effective_cores_peak": resource_stats["effective_cores_peak"],
    }


def memory_stats_from_sampler(resource_sampler):
    """Extract system-memory statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "system_memory_baseline_mb": resource_stats["system_memory_baseline_mb"],
        "system_memory_mean_mb": resource_stats["system_memory_mean_mb"],
        "system_memory_peak_mb": resource_stats["system_memory_peak_mb"],
        "system_memory_mean_delta_mb": resource_stats["system_memory_mean_delta_mb"],
        "system_memory_peak_delta_mb": resource_stats["system_memory_peak_delta_mb"],
    }
