"""Tests for hardware service layer.

Tests hardware detection, profile management, and score calculations
through the service layer.
"""

import pytest
from unittest.mock import Mock, patch
from src.domains.hardware.services import Hardware_Service, PROFILING_LOGIC_VERSION
from src.domains.hardware.repository import Hardware_Repository
from src.entities.HardwareProfile import HardwareProfile
from src.core import config


class TestHardwareService:
    """Test Hardware_Service business logic."""

    @pytest.fixture
    def mock_repository(self):
        """Create mock repository for testing."""
        return Mock(spec=Hardware_Repository)

    @pytest.fixture
    def service(self, mock_repository):
        """Create service instance with mock repository."""
        return Hardware_Service(mock_repository)

    def test_get_or_create_profile_returns_cached_when_backend_matches(
        self, service, mock_repository
    ):
        """Test that cached profile is returned when backend matches."""
        # Setup mock profile
        mock_profile = Mock(spec=HardwareProfile)
        mock_profile.backend_type = "mlx"
        mock_profile.profiling_version = PROFILING_LOGIC_VERSION
        mock_repository.get_profile.return_value = mock_profile

        # Mock current engine with __name__
        mock_engine = Mock()
        mock_engine.__name__ = "MLX_Engine"

        with patch.object(config, "LLM_Engine", mock_engine):
            result = service.get_or_create_profile()

            assert result == mock_profile
            mock_repository.get_profile.assert_called_once()
            mock_repository.create_profile.assert_not_called()

    @pytest.mark.parametrize(
        "stored_version",
        [
            PROFILING_LOGIC_VERSION - 1,
            None,
            # Profiled before the CUDA Driver API was read on Linux: a Linux
            # NVIDIA machine holds 0 CUDA cores and a GPU score of 0.
            2,
        ],
    )
    def test_get_or_create_profile_reprofiles_when_logic_version_changed(
        self, service, mock_repository, stored_version
    ):
        """A profile produced by superseded profiling logic must be redone.

        The profile is written once at first boot and read forever after, so
        without this #365 -- a 448 GB/s card profiled at 13 GB/s because NVML
        was read for the idle clock -- would keep serving the stored 13 on every
        machine that had already run the app. NULL is what every pre-existing
        row carries, so it counts as stale too.
        """
        stale = Mock(spec=HardwareProfile)
        stale.backend_type = "cuda"
        stale.profiling_version = stored_version
        mock_repository.get_profile.return_value = stale

        fresh_data = {"backend_type": "cuda", "memory_bandwidth_gbs": 448.0}
        fresh = Mock(spec=HardwareProfile)
        mock_repository.create_profile.return_value = fresh

        mock_engine = Mock()
        mock_engine.__name__ = "CUDA_Engine"
        mock_engine.get_flat_hardware_data.return_value = fresh_data

        with patch.object(config, "LLM_Engine", mock_engine):
            result = service.get_or_create_profile()

        assert result == fresh
        mock_repository.delete_profile.assert_called_once_with(stale)
        mock_repository.create_profile.assert_called_once()

    def test_detect_hardware_stamps_the_profiling_version(self, service):
        """Whatever the engine reports gets tagged with the logic that read it."""
        mock_engine = Mock()
        mock_engine.get_flat_hardware_data.return_value = {"backend_type": "cuda"}

        with patch.object(config, "LLM_Engine", mock_engine):
            data = service._detect_hardware()

        assert data["profiling_version"] == PROFILING_LOGIC_VERSION

    def test_calculate_boosted_scores_caps_at_100(self, service):
        """Test that the boosted score is capped at 100."""
        mock_profile = Mock(spec=HardwareProfile)
        mock_profile.global_inference_score = 85.0
        mock_profile.cpu_score = 40.0
        mock_profile.memory_score = 60.0
        mock_profile.gpu_score = 70.0
        mock_profile.backend_type = "cpu"
        mock_profile.total_memory_gb = 16.0
        mock_profile.unified_memory = False
        mock_profile.memory_bandwidth_gbs = None

        result = service.calculate_boosted_scores(mock_profile)

        assert result["boosted_inference_score"] == 100.0  # min(85 + 20, 100)


class TestRecommendedParamRange:
    """The hardware-fit model size window (#199 Part 2).

    Two independent physical constraints, whichever binds first: how much fits
    in memory, and how fast bandwidth can stream it. The old score-tier lookup
    collapsed both into one 0-100 bucket, so a 16GB and a 48GB machine landed on
    the same 7-12B. Capacity alone was no better: it promised ~17B on a 16GB Mac
    where 12B measurably lags.

    Rows below pin real machines so the calibration is checkable without owning
    the hardware.
    """

    @staticmethod
    def _profile(**overrides):
        defaults = dict(
            backend_type="cpu",
            vram_total_gb=None,
            unified_memory=False,
            total_memory_gb=16.0,
            memory_bandwidth_gbs=None,
        )
        defaults.update(overrides)
        return Mock(spec=HardwareProfile, **defaults)

    # ---- capacity-bound machines: bandwidth is ample, memory decides ----

    def test_cuda_5060ti_is_memory_bound(self):
        from src.domains.hardware.services import recommended_param_range

        # 16GB VRAM, 448 GB/s. mem (16-1.5)/0.6 = 24.2; bw 448/(0.6*20) = 37.3.
        # Memory binds. Validated against this machine's real behaviour.
        profile = self._profile(backend_type="cuda", vram_total_gb=16.0, memory_bandwidth_gbs=448.0)
        assert recommended_param_range(profile) == (8.0, 24.2)

    def test_cuda_48gb_is_memory_bound_and_floor_is_capped(self):
        from src.domains.hardware.services import recommended_param_range

        # mem (48-1.5)/0.6 = 77.5; bw 900/12 = 75 -> 75. An uncapped max/2 floor
        # would ask for 37B minimum and empty the ideal tier on the best
        # machines, so the floor caps at 8B.
        profile = self._profile(backend_type="cuda", vram_total_gb=48.0, memory_bandwidth_gbs=900.0)
        assert recommended_param_range(profile) == (8.0, 75.0)

    # ---- bandwidth-bound machines: it fits, but it would crawl ----

    def test_cuda_slow_memory_is_bandwidth_bound(self):
        from src.domains.hardware.services import recommended_param_range

        # Same 16GB as the 5060 Ti but 200 GB/s: bw 200/12 = 16.7 < mem 24.2.
        # Same capacity, smaller recommendation. This is the dimension a
        # capacity-only window cannot see.
        profile = self._profile(backend_type="cuda", vram_total_gb=16.0, memory_bandwidth_gbs=200.0)
        assert recommended_param_range(profile) == (8.0, 16.7)

    def test_mlx_m4_16gb_matches_measured_behaviour(self):
        from src.domains.hardware.services import recommended_param_range

        # usable = 16*0.75 - 4 (fixed OS share) = 8; mem (8-1.5)/0.6 = 10.8;
        # bw 120/12 = 10 -> 10. Capacity-only gave 8.8-17.5B on this machine,
        # where 8B is comfortable and 12B measurably lags.
        profile = self._profile(
            backend_type="mlx",
            unified_memory=True,
            total_memory_gb=16.0,
            memory_bandwidth_gbs=120.0,
        )
        assert recommended_param_range(profile) == (5.0, 10.0)

    def test_mlx_large_unified_memory_stays_generous(self):
        from src.domains.hardware.services import recommended_param_range

        # usable = 48*0.75 - 4 = 32; mem (32-1.5)/0.6 = 50.8; bw 400/12 = 33.3.
        # The fixed OS reserve must not punish big machines.
        profile = self._profile(
            backend_type="mlx",
            unified_memory=True,
            total_memory_gb=48.0,
            memory_bandwidth_gbs=400.0,
        )
        assert recommended_param_range(profile) == (8.0, 33.3)

    # ---- unknown bandwidth degrades to capacity, never to zero ----

    def test_zero_bandwidth_is_treated_as_unknown(self):
        from src.domains.hardware.services import recommended_param_range

        # A 0 reading must not collapse the window to the 1B floor.
        profile = self._profile(backend_type="cpu", total_memory_gb=16.0, memory_bandwidth_gbs=0.0)
        assert recommended_param_range(profile) == (5.4, 10.8)

    def test_cpu_small_laptop(self):
        from src.domains.hardware.services import recommended_param_range

        # 8GB laptop: usable 4, (4-1.5)/0.6 = 4.2; bw 50/12 = 4.2.
        profile = self._profile(backend_type="cpu", total_memory_gb=8.0, memory_bandwidth_gbs=50.0)
        min_p, max_p = recommended_param_range(profile)
        assert (min_p, max_p) == (2.1, 4.2)

    # ---- guards ----

    def test_floor_never_goes_below_one_billion(self):
        from src.domains.hardware.services import recommended_param_range

        profile = self._profile(backend_type="cpu", total_memory_gb=1.0)
        min_p, max_p = recommended_param_range(profile)
        assert min_p >= 1.0
        assert max_p >= 1.0

    def test_min_never_exceeds_max(self):
        from src.domains.hardware.services import recommended_param_range

        # Bandwidth-starved machine: the 8B floor cap must not invert the window.
        profile = self._profile(backend_type="cuda", vram_total_gb=16.0, memory_bandwidth_gbs=10.0)
        min_p, max_p = recommended_param_range(profile)
        assert min_p <= max_p

    def test_ceiling_is_capped(self):
        from src.domains.hardware.services import recommended_param_range

        profile = self._profile(
            backend_type="cuda", vram_total_gb=1000.0, memory_bandwidth_gbs=10000.0
        )
        _, max_p = recommended_param_range(profile)
        assert max_p == 120.0


class TestBuildBackendSpecificSchema:
    """/hardware/detailed schema construction from the entity, per backend (#165)."""

    SCORES = {
        "raw_inference_score": 17.6,
        "cpu_score": 50.0,
        "memory_score": 60.0,
        "gpu_score": 70.0,
    }

    @staticmethod
    def _profile(**overrides):
        common = dict(
            backend_type="cpu",
            cpu_model="Test CPU",
            total_memory_gb=16.0,
            available_memory_gb=8.0,
            disk_total_gb=512.0,
            disk_available_gb=256.0,
            global_inference_score=40.0,
            global_inference_label="Medium",
            cpu_score=50.0,
            memory_score=60.0,
            architecture="x86_64",
            system_platform="Windows",
        )
        common.update(overrides)
        return HardwareProfile(**common)

    def test_cpu_branch_defaults_to_one_unit_when_unset(self):
        from src.domains.hardware.endpoints import _build_backend_specific_schema

        info = _build_backend_specific_schema(
            self._profile(cpu_performance_units=None), self.SCORES
        )
        assert info.compute_units == 1
        assert info.cpu_performance_units == 1


class TestLargestModelGb:
    """The heaviest weights a model can have here: what each engine lets a model
    use (its own budget, not the total memory), less the context reserve."""

    @staticmethod
    def _largest(engine=None, **profile):
        from src.domains.hardware.services import largest_model_gb

        with patch.object(config, "LLM_Engine", engine):
            return largest_model_gb(TestRecommendedParamRange._profile(**profile))

    def test_mlx_reads_the_working_set_metal_gives_the_gpu(self):
        class MLX_Like:
            FORMAT_TAG = "mlx"

            @staticmethod
            def max_recommended_working_set_bytes():
                return 12_000_000_000

        # 0.9 x 12 GB - 1.5 GB of context
        got = self._largest(
            engine=MLX_Like, backend_type="mlx", unified_memory=True, total_memory_gb=16.0
        )
        assert got == 9.3

    def test_mlx_falls_back_to_the_window_s_own_estimate(self):
        class Unreadable:
            FORMAT_TAG = "mlx"

            @staticmethod
            def max_recommended_working_set_bytes():
                return None

        # (0.75 x 16 - 4) GiB = 8.59 GB, - 1.5
        got = self._largest(
            engine=Unreadable, backend_type="mlx", unified_memory=True, total_memory_gb=16.0
        )
        assert got == 7.1

    def test_cuda_counts_the_graphics_card_alone(self):
        # (0.9 x 16 - 1) GiB = 14.39 GB, - 1.5
        got = self._largest(backend_type="cuda", vram_total_gb=16.0, total_memory_gb=64.0)
        assert got == 12.9

    def test_the_processor_engine_counts_its_share_of_the_ram(self):
        # 0.75 x 16 GiB = 12.88 GB, - 1.5
        assert self._largest(total_memory_gb=16.0) == 11.4

    def test_never_negative(self):
        assert self._largest(total_memory_gb=1.0) == 0.0
