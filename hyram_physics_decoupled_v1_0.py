"""
HyRAM+ Analysis Interface - DECOUPLED VERSION with Interactive Plots
"""

import os
import sys
import json
import base64
import io
import tempfile
import shutil
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Optional, Dict, Any, Union, Literal
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# HyRAM imports
try:
    from hyram.phys.api import (
        create_fluid,
        compute_mass_flow,
        analyze_jet_plume,
        jet_flame_analysis,
    )
    from hyram.phys import Fluid, Jet, Orifice
    from hyram.phys._comps import NozzleFlow
    from hyram.phys._fuel_props import FuelProperties
    HYRAM_AVAILABLE = True
except ImportError as e:
    print(f"ERROR: HyRAM+ library not installed: {e}")
    sys.exit(1)

# Plotly for interactive plots
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError as e:
    PLOTLY_AVAILABLE = False
    print(f"Warning: plotly not installed: {e}. pip install plotly")


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("hyram_api")

# Hazard thresholds, defined once and reused everywhere.
PROPERTY_LINE_KW_M2 = 1.577
PERSONNEL_HAZARD_KW_M2 = 4.732
EQUIPMENT_DAMAGE_KW_M2 = 25.237
DEFAULT_HEAT_FLUX_CONTOURS = (
    PROPERTY_LINE_KW_M2,
    PERSONNEL_HAZARD_KW_M2,
    EQUIPMENT_DAMAGE_KW_M2,
)
THRESHOLD_LABELS = {
    EQUIPMENT_DAMAGE_KW_M2: 'Equipment damage (100% lethality)',
    PERSONNEL_HAZARD_KW_M2: 'Personnel hazard (pain, 1st degree burn)',
    PROPERTY_LINE_KW_M2: 'Property line (no harm, long exposure)',
}


# ============================================================================
# CORE LAYER: Data Structures
# ============================================================================

@dataclass(frozen=True)
class ScenarioConfig:
    species: str
    d_orifice: float
    P_tank: float = 700e5
    T_tank: float = 298.15
    P_ambient: float = 101325
    T_ambient: float = 298.15
    Cd: float = 0.85
    rel_angle_deg: float = 0.0
    rel_humidity: float = 0.89
    nozzle_model: str = 'YuceilOtugen'
    heat_flux_contours: List[float] = field(default_factory=lambda: list(DEFAULT_HEAT_FLUX_CONTOURS))
    query_distance: float = 5.0
    lfl_value: Optional[float] = None
    
    def __post_init__(self):
        lfl = self._get_lfl(self.species)
        object.__setattr__(self, 'lfl_value', lfl)
    
    @staticmethod
    def _get_lfl(species: str) -> float:
        species_map = {'hydrogen': 'H2', 'methane': 'CH4', 'propane': 'C3H8'}
        coolprop_species = species_map.get(species.lower(), species.upper())
        try:
            fuel_props = FuelProperties(coolprop_species)
            return fuel_props.LFL
        except Exception:
            fallback = {'hydrogen': 0.04, 'methane': 0.05, 'propane': 0.021}
            return fallback.get(species.lower(), 0.04)
    
    @property
    def rel_angle(self) -> float:
        return np.radians(self.rel_angle_deg)
    
    @property
    def d_orifice_mm(self) -> float:
        return self.d_orifice * 1000
    
    @property
    def P_tank_bar(self) -> float:
        return self.P_tank / 1e5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'species': self.species,
            'd_orifice_m': self.d_orifice,
            'd_orifice_mm': self.d_orifice_mm,
            'P_tank_Pa': self.P_tank,
            'P_tank_bar': self.P_tank_bar,
            'T_tank_K': self.T_tank,
            'P_ambient_Pa': self.P_ambient,
            'T_ambient_K': self.T_ambient,
            'Cd': self.Cd,
            'rel_angle_deg': self.rel_angle_deg,
            'rel_humidity': self.rel_humidity,
            'nozzle_model': self.nozzle_model,
            'heat_flux_contours_kW_m2': self.heat_flux_contours,
            'query_distance_m': self.query_distance,
            'lfl_value': self.lfl_value,
        }


@dataclass
class ThresholdDistance:
    """Distance at which a specific heat flux threshold occurs."""
    threshold_kW_m2: float
    distance_m: float
    label: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'threshold_kW_m2': self.threshold_kW_m2,
            'distance_m': self.distance_m,
            'label': self.label
        }


@dataclass
class DispersionResult:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    downstream_distance: float
    streamline_distance: float
    jet_object: Any = field(repr=False)
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'min_x_m': self.min_x,
            'max_x_m': self.max_x,
            'min_y_m': self.min_y,
            'max_y_m': self.max_y,
            'downstream_distance_m': self.downstream_distance,
            'streamline_distance_m': self.streamline_distance,
        }


@dataclass
class FireResult:
    heat_flux_values: np.ndarray
    flux_locations: List[Tuple[float, float, float]]
    srad: float
    visible_length: float
    radiant_fraction: float
    threshold_distances: List[ThresholdDistance] = field(default_factory=list)  # NEW
    hyram_temp_plot_path: Optional[str] = None
    hyram_flux_plot_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'heat_flux_at_locations_W_m2': self.heat_flux_values.tolist(),
            'locations': self.flux_locations,
            'srad_kW': self.srad / 1000,
            'visible_length_m': self.visible_length,
            'radiant_fraction': self.radiant_fraction,
            'threshold_distances': [t.to_dict() for t in self.threshold_distances],  # NEW
        }


@dataclass
class MassFlowResult:
    mass_flow_rate: float
    is_choked: bool
    P_critical: Optional[float]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'mass_flow_rate_kg_s': self.mass_flow_rate,
            'mass_flow_rate_g_s': self.mass_flow_rate * 1000,
            'is_choked': self.is_choked,
            'P_critical_bar': self.P_critical / 1e5 if self.P_critical else None,
        }


@dataclass
class PlumeResult:
    grid_data: Optional[Dict[str, Any]] = None
    hyram_plume_plot_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'has_grid_data': self.grid_data is not None,
        }


@dataclass
class AnalysisResult:
    config: ScenarioConfig
    mass_flow: MassFlowResult
    dispersion: DispersionResult
    fire: FireResult
    plume: PlumeResult = field(default_factory=PlumeResult)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'config': self.config.to_dict(),
            'mass_flow': self.mass_flow.to_dict(),
            'dispersion': self.dispersion.to_dict(),
            'fire': self.fire.to_dict(),
            'plume': self.plume.to_dict(),
        }


# ============================================================================
# CORE LAYER: Physics Engines
# ============================================================================

class PhysicsUtils:
    @staticmethod
    def to_scalar(val, default: Optional[float] = None) -> float:
        """Convert a HyRAM+ scalar-like value to float.

        Raises ValueError instead of silently substituting a number, so a
        malformed physics result cannot turn into a plausible-looking zero.
        A default is only used when the caller passes one explicitly.
        """
        if val is None:
            if default is not None:
                return default
            raise ValueError("Expected a numeric value, got None")
        if isinstance(val, np.ndarray):
            if val.size == 1:
                return float(val.item())
            raise ValueError(f"Expected a scalar, got an array with {val.size} elements")
        try:
            return float(val)
        except (TypeError, ValueError) as exc:
            if default is not None:
                return default
            raise ValueError(f"Cannot convert {val!r} to float") from exc


class NozzleModelMapper:
    MODELS = {
        'YuceilOtugen': (True, 'solve_energy'),
        'Birch': (False, 'T0'),
        'Birch2': (True, 'T0'),
        'EwanMoodie': (False, 'Tthroat'),
        'Molkov': (False, 'solve_energy'),
    }
    
    @classmethod
    def get_params(cls, model_name: str) -> Tuple[bool, str]:
        if model_name not in cls.MODELS:
            raise ValueError(
                f"Unknown nozzle model {model_name!r}. "
                f"Choose from: {', '.join(cls.MODELS)}"
            )
        return cls.MODELS[model_name]
    
    @classmethod
    def list_models(cls) -> List[str]:
        return list(cls.MODELS.keys())


class MassFlowAnalyzer:
    def analyze(self, config: ScenarioConfig) -> MassFlowResult:
        rel_fluid = create_fluid(species=config.species, temp=config.T_tank, pres=config.P_tank)
        is_choked, P_critical = self._check_choked(rel_fluid, config.P_ambient)
        
        mf_result = compute_mass_flow(
            fluid=rel_fluid,
            orif_diam=config.d_orifice,
            amb_pres=config.P_ambient,
            dis_coeff=config.Cd,
            create_plot=False
        )
        mass_flow = PhysicsUtils.to_scalar(mf_result['rates'][0])
        
        return MassFlowResult(
            mass_flow_rate=mass_flow,
            is_choked=is_choked,
            P_critical=P_critical
        )
    
    def _check_choked(self, fluid: Fluid, P_ambient: float) -> Tuple[bool, Optional[float]]:
        try:
            nozzle_flow = NozzleFlow(fluid, Orifice(d=0.001), P_ambient)
            return nozzle_flow.choked, None
        except Exception as exc:
            logger.info("NozzleFlow choked check unavailable, using gamma ratio: %s", exc)
            try:
                gamma = fluid.gamma
                critical_ratio = ((gamma + 1) / 2) ** (gamma / (gamma - 1))
                P_critical = P_ambient * critical_ratio
                is_choked = fluid.P > P_critical
                return is_choked, P_critical
            except Exception as exc2:
                # Conservative fallback: report choked, but log it loudly so a
                # missing choked state never passes unnoticed.
                logger.warning("Could not determine choked flow state, assuming choked: %s", exc2)
                return True, None


class DispersionAnalyzer:
    def analyze(self, config: ScenarioConfig) -> DispersionResult:
        rel_fluid = create_fluid(species=config.species, temp=config.T_tank, pres=config.P_tank)
        amb_fluid = create_fluid(species='air', temp=config.T_ambient, pres=config.P_ambient)
        orifice = Orifice(d=config.d_orifice, Cd=config.Cd)
        
        nn_conserve_momentum, nn_T = NozzleModelMapper.get_params(config.nozzle_model)
        
        jet = Jet(
            rel_fluid, orifice, amb_fluid,
            theta0=config.rel_angle,
            nn_conserve_momentum=nn_conserve_momentum,
            nn_T=nn_T,
            verbose=False
        )
        
        lfl_dists = jet.get_xy_distances_to_mole_fractions(config.lfl_value)
        (min_x, max_x), (min_y, max_y) = lfl_dists[config.lfl_value]
        
        downstream = self._calculate_downstream_distance(config.rel_angle, max_x, max_y, min_y)
        streamline_dist = jet.get_streamline_distances_to_mole_fractions(config.lfl_value)
        
        return DispersionResult(
            min_x=float(min_x),
            max_x=float(max_x),
            min_y=float(min_y),
            max_y=float(max_y),
            downstream_distance=float(downstream),
            streamline_distance=float(streamline_dist),
            jet_object=jet
        )
    
    def _calculate_downstream_distance(self, theta: float, max_x: float, max_y: float, min_y: float) -> float:
        PI_HALF = np.pi / 2
        
        if abs(theta) < 0.1:
            return max_x
        elif abs(theta - PI_HALF) < 0.1:
            return max_y
        elif abs(theta + PI_HALF) < 0.1:
            return abs(min_y) if min_y < 0 else max_y
        else:
            return np.sqrt(max_x**2 + max_y**2)


class PlumeAnalyzer:
    def __init__(self):
        self._temp_dir: Optional[str] = None
    
    def analyze(self, config: ScenarioConfig) -> PlumeResult:
        self._temp_dir = tempfile.mkdtemp(prefix="hyram_plume_")
        
        try:
            amb_fluid = create_fluid(species='air', temp=config.T_ambient, pres=config.P_ambient)
            rel_fluid = create_fluid(species=config.species, temp=config.T_tank, pres=config.P_tank)
            
            plume_result = analyze_jet_plume(
                amb_fluid=amb_fluid,
                rel_fluid=rel_fluid,
                orif_diam=config.d_orifice,
                rel_angle=config.rel_angle,
                nozzle_model=config.nozzle_model.lower(),
                create_plot=True,
                output_dir=self._temp_dir,
                verbose=False
            )
            
            hyram_plot_path = self._find_plume_plot(self._temp_dir)
            
            return PlumeResult(
                grid_data=plume_result,
                hyram_plume_plot_path=hyram_plot_path
            )
            
        except Exception:
            self.cleanup()
            raise
    
    def _find_plume_plot(self, directory: str) -> Optional[str]:
        if not os.path.exists(directory):
            return None
        
        patterns = ["plume_*.png", "concentration_*.png", "mole_fraction_*.png", "jet_plume_*.png", "*plume*.png"]
        
        import fnmatch
        for pattern in patterns:
            for filename in os.listdir(directory):
                if fnmatch.fnmatch(filename.lower(), pattern.lower()):
                    return os.path.join(directory, filename)
        
        pngs = [f for f in os.listdir(directory) if f.endswith('.png')]
        for png in pngs:
            lower_name = png.lower()
            if 'temp' not in lower_name and 'flux' not in lower_name and 'heat' not in lower_name:
                return os.path.join(directory, png)
        
        return None
    
    def cleanup(self):
        if self._temp_dir and os.path.exists(self._temp_dir):
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


class JetFireAnalyzer:
    def __init__(self):
        self._temp_dir: Optional[str] = None
    
    def analyze(
        self, 
        config: ScenarioConfig, 
        flux_locations: List[Tuple[float, float, float]]
    ) -> FireResult:
        rel_fluid = create_fluid(species=config.species, temp=config.T_tank, pres=config.P_tank)
        amb_fluid = create_fluid(species='air', temp=config.T_ambient, pres=config.P_ambient)
        
        self._temp_dir = tempfile.mkdtemp(prefix="hyram_fire_")
        
        try:
            flame_result = jet_flame_analysis(
                amb_fluid=amb_fluid,
                rel_fluid=rel_fluid,
                orif_diam=config.d_orifice,
                nozzle_key=config.nozzle_model.lower(),
                rel_angle=config.rel_angle,
                rel_humid=config.rel_humidity,
                analyze_flux=True,
                flux_coordinates=flux_locations,
                flux_contours=config.heat_flux_contours,
                create_temp_plot=True,
                create_flux_plot=True,
                output_dir=self._temp_dir,
                verbose=False
            )
            
            fire_result = self._unpack_result(flame_result, flux_locations)
            
            # Calculate threshold distances
            fire_result.threshold_distances = self._calculate_threshold_distances(
                fire_result, config.heat_flux_contours
            )
            
            fire_result.hyram_temp_plot_path = self._find_fire_plot(self._temp_dir, "temp")
            fire_result.hyram_flux_plot_path = self._find_fire_plot(self._temp_dir, "flux")
            
            return fire_result
            
        except Exception:
            self.cleanup()
            raise
    
    def _calculate_threshold_distances(
        self, 
        fire_result: FireResult, 
        thresholds: List[float]
    ) -> List[ThresholdDistance]:
        """
        Calculate the distance at which each heat flux threshold occurs.
        Uses interpolation on the heat flux curve.
        """
        if len(fire_result.heat_flux_values) == 0:
            return []
        
        distances = np.array([loc[0] for loc in fire_result.flux_locations])
        flux_kw = fire_result.heat_flux_values / 1000.0  # Convert to kW/m²
        
        threshold_distances = []
        
        for threshold in sorted(thresholds, reverse=True):
            # Find where flux crosses this threshold
            # Since flux decreases with distance, find first point below threshold
            below_threshold = flux_kw < threshold
            above_threshold = flux_kw >= threshold
            
            if not np.any(above_threshold):
                # Never reaches this threshold (flux always below)
                continue
            
            if not np.any(below_threshold):
                # Always above this threshold, use max distance
                distance = float(distances[-1])
            else:
                # Find crossing point
                # Get last point above and first point below
                idx_above = np.where(above_threshold)[0]
                idx_below = np.where(below_threshold)[0]
                
                if len(idx_above) > 0 and len(idx_below) > 0:
                    # Linear interpolation between points
                    idx1 = idx_above[-1]  # Last point above
                    idx2 = idx_below[0]   # First point below
                    
                    if idx2 > idx1:
                        # Interpolate
                        f1, f2 = flux_kw[idx1], flux_kw[idx2]
                        d1, d2 = distances[idx1], distances[idx2]
                        
                        # Linear interpolation: d = d1 + (threshold - f1) * (d2 - d1) / (f2 - f1)
                        if f2 != f1:
                            distance = d1 + (threshold - f1) * (d2 - d1) / (f2 - f1)
                        else:
                            distance = d1
                    else:
                        distance = float(distances[idx1])
                else:
                    distance = float(distances[0]) if len(distances) > 0 else 0.0
            
            # Find closest standard label
            label = None
            for std_val, std_label in THRESHOLD_LABELS.items():
                if abs(threshold - std_val) < 0.1:
                    label = std_label
                    break
            
            if label is None:
                label = f'Custom threshold'
            
            threshold_distances.append(ThresholdDistance(
                threshold_kW_m2=round(threshold, 3),
                distance_m=round(float(distance), 2),
                label=label
            ))
        
        return threshold_distances
    
    def _find_fire_plot(self, directory: str, plot_type: str) -> Optional[str]:
        if not os.path.exists(directory):
            return None
        
        patterns = {
            "temp": ["temp_profile_*.png", "*temperature*.png", "*temp*.png"],
            "flux": ["heat_flux_*.png", "*flux*.png", "*radiative*.png"]
        }
        
        import fnmatch
        for pattern in patterns.get(plot_type, []):
            for filename in os.listdir(directory):
                if fnmatch.fnmatch(filename.lower(), pattern.lower()):
                    return os.path.join(directory, filename)
        
        pngs = [f for f in os.listdir(directory) if f.endswith('.png')]
        if pngs:
            return os.path.join(directory, pngs[0])
        return None
    
    def _unpack_result(
        self, 
        flame_result: Union[Tuple, Dict], 
        flux_locations: List[Tuple[float, float, float]]
    ) -> FireResult:
        if not isinstance(flame_result, tuple) or len(flame_result) < 7:
            raise ValueError(
                "Unexpected jet_flame_analysis result: expected a tuple with at "
                f"least 7 elements, got {type(flame_result).__name__}"
            )
        pos_flux = flame_result[2]
        if isinstance(pos_flux, np.ndarray):
            heat_flux = pos_flux.astype(float)
        else:
            heat_flux = np.array([PhysicsUtils.to_scalar(x) for x in pos_flux])

        srad = PhysicsUtils.to_scalar(flame_result[4])
        visible_len = PhysicsUtils.to_scalar(flame_result[5])
        radiant_frac = PhysicsUtils.to_scalar(flame_result[6])
        
        return FireResult(
            heat_flux_values=heat_flux,
            flux_locations=flux_locations,
            srad=srad,
            visible_length=visible_len,
            radiant_fraction=radiant_frac,
            threshold_distances=[],  # Will be populated by _calculate_threshold_distances
            hyram_temp_plot_path=None,
            hyram_flux_plot_path=None
        )
    
    def cleanup(self):
        if self._temp_dir and os.path.exists(self._temp_dir):
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


# ============================================================================
# WORKFLOW LAYER
# ============================================================================

class HyRAMWorkflow:
    def __init__(self):
        self.mass_analyzer = MassFlowAnalyzer()
        self.dispersion_analyzer = DispersionAnalyzer()
        self.plume_analyzer = PlumeAnalyzer()
        self.fire_analyzer = JetFireAnalyzer()
    
    def run(self, config: ScenarioConfig) -> AnalysisResult:
        mass_result = self.mass_analyzer.analyze(config)
        disp_result = self.dispersion_analyzer.analyze(config)
        
        plume_result = self.plume_analyzer.analyze(config)
        
        flux_locations = self._build_flux_locations(config, disp_result)
        fire_result = self.fire_analyzer.analyze(config, flux_locations)
        
        return AnalysisResult(
            config=config,
            mass_flow=mass_result,
            dispersion=disp_result,
            fire=fire_result,
            plume=plume_result
        )
    
    def _build_flux_locations(
        self, 
        config: ScenarioConfig, 
        disp: DispersionResult
    ) -> List[Tuple[float, float, float]]:
        base_distances = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0]
        
        key_distances = sorted(set(base_distances + [
            config.query_distance,
            disp.downstream_distance
        ]))
        
        return [(d, 0.0, 0.0) for d in key_distances]


# ============================================================================
# VISUALIZATION LAYER: Static and Interactive
# ============================================================================

class VisualizationEngine:
    @staticmethod
    def create_dispersion_figure(result: AnalysisResult, show_jet_contour: bool = True) -> plt.Figure:
        config = result.config
        plume = result.plume.grid_data
        disp = result.dispersion
        
        if plume is None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            ax.text(0.5, 0.5, 'No plume grid data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        xs = plume['xs']
        ys = plume['ys']
        mole_fracs = plume['mole_fracs']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        mole_fracs_pct = mole_fracs * 100
        levels = [0.5, 1, 2, 4, 10, 20, 30, 50, 75, 100]
        contour = ax1.contourf(xs, ys, mole_fracs_pct, levels=levels, 
                              cmap='YlOrRd', alpha=0.8)
        
        if show_jet_contour and disp.jet_object is not None:
            try:
                x_c, y_c, X_c, Y_c, v_c, T_c = disp.jet_object._contourdata
                from contourpy import contour_generator
                cg = contour_generator(x_c, y_c, X_c)
                lines = cg.lines(config.lfl_value)
                
                if len(lines) > 0:
                    xs_line, ys_line = lines[0].T
                    ax1.plot(xs_line, ys_line, 'b--', linewidth=3, 
                            label=f'LFL ({config.lfl_value*100:.1f}%) - Jet ODE')
            except Exception:
                pass
        
        if abs(config.rel_angle) < 0.1:
            ax1.axvline(disp.max_x, color='cyan', linestyle=':', 
                       linewidth=2, alpha=0.7, 
                       label=f'LFL dist: {disp.max_x:.2f} m')
        elif abs(config.rel_angle - np.pi/2) < 0.1:
            ax1.axhline(disp.max_y, color='cyan', linestyle=':',
                       linewidth=2, alpha=0.7,
                       label=f'LFL dist: {disp.max_y:.2f} m')
        
        ax1.plot(0, 0, 'k*', markersize=15, label='Release Point', zorder=5)
        ax1.set_xlabel('Axial Distance [m]', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Radial Distance [m]', fontsize=11, fontweight='bold')
        ax1.set_title('Gas Plume Dispersion', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=8)
        plt.colorbar(contour, ax=ax1, label='Concentration [vol%]')
        
        center_idx = mole_fracs.shape[0] // 2
        centerline_conc = mole_fracs[center_idx, :] * 100
        
        ax2.semilogy(xs[center_idx, :] if xs.ndim >= 2 else xs, centerline_conc, 
                    'b-', linewidth=2.5, label='Plume grid centerline')
        
        if disp.jet_object is not None:
            ax2.semilogy(disp.jet_object.x, disp.jet_object.X_cl * 100, 
                        'g--', linewidth=2, label='Jet ODE centerline', alpha=0.7)
        
        ax2.axhline(config.lfl_value*100, color='orange', linestyle='--', 
                   linewidth=2, label=f'LFL ({config.lfl_value*100:.1f}%)', alpha=0.7)
        
        ax2.axvline(disp.downstream_distance, color='red', linestyle=':', 
                   linewidth=2, alpha=0.7, 
                   label=f'LFL dist (Jet): {disp.downstream_distance:.2f} m')
        ax2.axvline(disp.streamline_distance, color='purple', 
                   linestyle='-.', linewidth=1.5, alpha=0.5,
                   label=f'Streamline S: {disp.streamline_distance:.2f} m')
        
        ax2.set_xlabel('Axial Distance [m]', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Concentration [vol%]', fontsize=11, fontweight='bold')
        ax2.set_title('Centerline Concentration Comparison', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, which='both')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.set_ylim([0.1, 100])
        
        angle_str = f"{config.rel_angle_deg:.0f}°"
        fig.suptitle(f'{config.species.title()} Dispersion ({angle_str})', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def create_jet_fire_figure(result: AnalysisResult) -> plt.Figure:
        """
        Create static matplotlib jet fire figure with threshold annotations.
        """
        config = result.config
        mass = result.mass_flow
        disp = result.dispersion
        fire = result.fire
        
        distances = np.array([loc[0] for loc in fire.flux_locations])
        flux_kw = np.maximum(fire.heat_flux_values / 1000.0, 1e-6)
        
        query_flux_kw = VisualizationEngine._interpolate_flux(
            config.query_distance, distances, flux_kw
        )
        
        zone_label, zone_color = VisualizationEngine._classify_flux(
            query_flux_kw, config.heat_flux_contours
        )
        
        fig = plt.figure(figsize=(18, 7))  # Slightly wider for threshold table
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 2.0, 1.2],
                             left=0.04, right=0.97, wspace=0.35)
        ax_sum = fig.add_subplot(gs[0])
        ax_flux = fig.add_subplot(gs[1])
        ax_thresh = fig.add_subplot(gs[2])  # NEW: Threshold distances panel
        
        # Main heat flux curve with threshold lines
        VisualizationEngine._draw_flux_curve_with_thresholds(
            ax_flux, distances, flux_kw, config, fire.threshold_distances, query_flux_kw
        )
        
        # Summary panel (modified to include thresholds)
        VisualizationEngine._draw_summary_panel_with_thresholds(ax_sum, result, query_flux_kw)
        
        # NEW: Threshold distances table
        VisualizationEngine._draw_threshold_table(ax_thresh, fire.threshold_distances)
        
        fig.suptitle(
            f'{config.species.title()} Jet Fire Analysis\n'
            f'{datetime.now().strftime("%Y-%m-%d %H:%M")}',
            fontsize=12, fontweight='bold', y=1.01
        )
        
        return fig
    
    @staticmethod
    def _draw_flux_curve_with_thresholds(ax, distances, flux_kw, config, 
                                        threshold_distances, query_flux):
        """Draw heat flux curve with threshold lines and annotations."""
        if len(flux_kw) > 0:
            ax.semilogy(distances, flux_kw, 'o-', color='#d62728', 
                       linewidth=2.5, markersize=7, label='Radiative Heat Flux', zorder=4)
            
            # Query point
            ax.axvline(config.query_distance, color='steelblue', linewidth=1.5,
                      linestyle=':', alpha=0.85)
            ax.plot(config.query_distance, query_flux, 's',
                   color='steelblue', markersize=10, zorder=5,
                   label=f'Query @ {config.query_distance:.1f}m = {query_flux:.3f} kW/m²')
        
        # Draw threshold lines with distance annotations
        colors = ['#2ca02c', '#ff7f0e', '#d62728', '#9467bd', '#8c564b']
        linestyles = ['--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 1))]
        
        for i, thresh_dist in enumerate(sorted(threshold_distances, key=lambda x: x.threshold_kW_m2)):
            val = thresh_dist.threshold_kW_m2
            dist = thresh_dist.distance_m
            
            color = colors[i % len(colors)]
            ls = linestyles[i % len(linestyles)]
            
            # Horizontal threshold line
            ax.axhline(val, color=color, linestyle=ls, linewidth=1.8,
                      alpha=0.75, label=f'{val:.3f} kW/m² @ {dist:.2f}m')
            
            # Vertical line at intersection
            ax.axvline(dist, color=color, linestyle='-', linewidth=1.0, alpha=0.4)
            
            # Annotation
            ax.annotate(f'{dist:.2f}m', xy=(dist, val), xytext=(dist*1.1, val*1.5),
                       fontsize=8, color=color, fontweight='bold',
                       arrowprops=dict(arrowstyle='->', color=color, lw=0.5))
        
        ax.set_xlabel('Distance from Release [m]', fontsize=10, fontweight='bold')
        ax.set_ylabel('Heat Flux [kW/m²]', fontsize=10, fontweight='bold')
        ax.set_title('Radiative Heat Flux vs Distance\n(with Threshold Distances)', 
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(loc='upper right', fontsize=7.5)
        ax.set_ylim([0.05, max(flux_kw.max() * 5 if len(flux_kw) else 10000, 100)])
    
    @staticmethod
    def _draw_summary_panel_with_thresholds(ax, result: AnalysisResult, query_flux: float):
        """Draw summary panel including threshold information."""
        ax.axis('off')
        config = result.config
        mass = result.mass_flow
        disp = result.dispersion
        fire = result.fire
        
        # Build rows with threshold info
        rows = [
            ('INPUTS', ''),
            ('Fuel', config.species.title()),
            ('Orifice', f'{config.d_orifice_mm:.1f} mm'),
            ('Tank P', f'{config.P_tank_bar:.1f} bar'),
            ('Cd', f'{config.Cd:.2f}'),
            ('Angle', f'{config.rel_angle_deg:.0f}°'),
            ('', ''),
            ('RESULTS', ''),
            ('Mass flow', f'{mass.mass_flow_rate*1000:.2f} g/s'),
            ('Flame length', f'{fire.visible_length:.2f} m'),
            ('LFL dist', f'{disp.downstream_distance:.2f} m'),
            (f'Flux @ query', f'{query_flux:.3f} kW/m²'),
        ]
        
        # Add threshold distances to summary
        if fire.threshold_distances:
            rows.append(('', ''))
            rows.append(('THRESHOLDS', ''))
            for td in sorted(fire.threshold_distances, key=lambda x: x.threshold_kW_m2):
                rows.append((f'{td.threshold_kW_m2:.3f} kW/m²', f'{td.distance_m:.2f} m'))
        
        y = 0.98
        dy = 0.98 / len(rows)
        
        for label, value in rows:
            if label in ('INPUTS', 'RESULTS', 'THRESHOLDS'):
                ax.text(0.04, y, label, transform=ax.transAxes,
                       fontsize=9, fontweight='bold', color='#333333', va='top')
            elif label == '':
                pass
            else:
                ax.text(0.04, y, label, transform=ax.transAxes,
                       fontsize=8, color='#555555', va='top')
                ax.text(0.96, y, value, transform=ax.transAxes,
                       fontsize=8, color='#111111', va='top', ha='right',
                       fontweight='bold')
            y -= dy
        
        ax.set_title('Summary', fontsize=10, fontweight='bold', pad=4)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_edgecolor('#cccccc')
    
    @staticmethod
    def _draw_threshold_table(ax, threshold_distances: List[ThresholdDistance]):
        """Draw a dedicated panel showing threshold distances in table format."""
        ax.axis('off')
        ax.set_title('Hazard Threshold Distances', fontsize=10, fontweight='bold', pad=4)
        
        if not threshold_distances:
            ax.text(0.5, 0.5, 'No threshold data available', 
                   transform=ax.transAxes, ha='center', va='center')
            return
        
        # Create table data
        table_data = []
        for td in sorted(threshold_distances, key=lambda x: x.threshold_kW_m2, reverse=True):
            table_data.append([
                f"{td.threshold_kW_m2:.3f}",
                f"{td.distance_m:.2f}",
                td.label[:30]  # Truncate long labels
            ])
        
        # Add header
        header = ['Flux [kW/m²]', 'Distance [m]', 'Hazard Level']
        
        # Create table
        table = ax.table(
            cellText=table_data,
            colLabels=header,
            loc='center',
            cellLoc='center',
            colColours=['#4472C4']*3,
            colWidths=[0.3, 0.25, 0.45]
        )
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(3):
            table[(0, i)].set_text_props(color='white', fontweight='bold')
            table[(0, i)].set_facecolor('#4472C4')
        
        # Color cells by hazard level
        colors = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd']
        for i in range(len(table_data)):
            color = colors[min(i, len(colors)-1)]
            for j in range(3):
                table[(i+1, j)].set_facecolor(color)
                table[(i+1, j)].set_alpha(0.15)
    
    @staticmethod
    def _interpolate_flux(query_dist: float, distances: np.ndarray, flux_kw: np.ndarray) -> float:
        if len(flux_kw) == 0:
            return 0.0
        if len(flux_kw) == 1:
            return float(flux_kw[0])
        return float(np.interp(query_dist, distances, flux_kw, 
                              left=flux_kw[0], right=flux_kw[-1]))
    
    @staticmethod
    def _classify_flux(flux: float, contours: List[float]) -> Tuple[str, str]:
        sorted_c = sorted(contours, reverse=True)
        THRESHOLD_STYLES = {
            EQUIPMENT_DAMAGE_KW_M2: ('Equipment damage', '#d62728'),
            PERSONNEL_HAZARD_KW_M2: ('Personnel hazard', '#ff7f0e'),
            PROPERTY_LINE_KW_M2: ('Property line', '#2ca02c'),
        }

        for limit in sorted_c:
            if flux >= limit:
                for std_val, (label, color) in THRESHOLD_STYLES.items():
                    if abs(limit - std_val) < 0.1:
                        return label, color
                return f'Above {limit} kW/m²', '#d62728'
        
        return 'Below all limits', '#1f77b4'
    
    @staticmethod
    def create_interactive_jet_fire_plot(result: AnalysisResult) -> Optional[str]:
        """
        Create interactive Plotly HTML plot with hover capabilities.
        Returns HTML string.
        """
        if not PLOTLY_AVAILABLE:
            return None
        
        config = result.config
        fire = result.fire
        
        distances = np.array([loc[0] for loc in fire.flux_locations])
        flux_kw = fire.heat_flux_values / 1000.0
        
        # Create figure
        fig = go.Figure()
        
        # Main heat flux curve with hover template
        fig.add_trace(go.Scatter(
            x=distances,
            y=flux_kw,
            mode='lines+markers',
            name='Heat Flux',
            line=dict(color='#d62728', width=3),
            marker=dict(size=8),
            hovertemplate=(
                '<b>Distance:</b> %{x:.2f} m<br>' +
                '<b>Heat Flux:</b> %{y:.4f} kW/m²<br>' +
                '<extra></extra>'
            )
        ))
        
        # Add threshold lines with annotations
        colors = ['#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
        for i, td in enumerate(sorted(fire.threshold_distances, key=lambda x: x.threshold_kW_m2)):
            color = colors[i % len(colors)]
            
            # Horizontal line at threshold value
            fig.add_hline(
                y=td.threshold_kW_m2,
                line_dash="dash",
                line_color=color,
                annotation_text=f"{td.threshold_kW_m2:.3f} kW/m² @ {td.distance_m:.2f}m",
                annotation_position="right",
                annotation_font_color=color,
                annotation_font_size=10
            )
            
            # Vertical line at threshold distance
            fig.add_vline(
                x=td.distance_m,
                line_dash="dot",
                line_color=color,
                opacity=0.5
            )
            
            # Marker at intersection
            fig.add_trace(go.Scatter(
                x=[td.distance_m],
                y=[td.threshold_kW_m2],
                mode='markers',
                marker=dict(size=12, color=color, symbol='diamond'),
                name=f'{td.label} ({td.threshold_kW_m2:.3f} kW/m²)',
                hovertemplate=(
                    f'<b>{td.label}</b><br>' +
                    f'Threshold: {td.threshold_kW_m2:.3f} kW/m²<br>' +
                    f'Distance: {td.distance_m:.2f} m<br>' +
                    '<extra></extra>'
                ),
                showlegend=True
            ))
        
        # Query point
        query_flux = np.interp(config.query_distance, distances, flux_kw,
                              left=flux_kw[0] if len(flux_kw) else 0,
                              right=flux_kw[-1] if len(flux_kw) else 0)
        
        fig.add_trace(go.Scatter(
            x=[config.query_distance],
            y=[query_flux],
            mode='markers',
            marker=dict(size=15, color='steelblue', symbol='star'),
            name=f'Query Point ({config.query_distance:.1f}m)',
            hovertemplate=(
                '<b>Query Point</b><br>' +
                f'Distance: {config.query_distance:.2f} m<br>' +
                f'Heat Flux: {query_flux:.4f} kW/m²<br>' +
                '<extra></extra>'
            )
        ))
        
        # Layout
        fig.update_layout(
            title=dict(
                text=f'{config.species.title()} Jet Fire - Interactive Heat Flux Analysis<br>' +
                     f'<sub>{config.nozzle_model} | {config.d_orifice_mm:.1f}mm orifice | ' +
                     f'{config.P_tank_bar:.0f} bar</sub>',
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                title='Distance from Release [m]',
                type='linear',
                gridcolor='lightgray',
                showgrid=True
            ),
            yaxis=dict(
                title='Heat Flux [kW/m²]',
                type='log',
                gridcolor='lightgray',
                showgrid=True,
                range=[np.log10(0.05), np.log10(max(flux_kw.max() * 2, 100))]
            ),
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            template='plotly_white',
            height=600,
            width=1000
        )
        
        # Add annotation with threshold summary
        if fire.threshold_distances:
            thresh_text = "<b>Hazard Thresholds:</b><br>"
            for td in sorted(fire.threshold_distances, key=lambda x: x.threshold_kW_m2, reverse=True):
                thresh_text += f"• {td.threshold_kW_m2:.3f} kW/m²: {td.distance_m:.2f} m<br>"
            
            fig.add_annotation(
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                text=thresh_text,
                showarrow=False,
                font=dict(size=10),
                align='left',
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='gray',
                borderwidth=1,
                borderpad=4
            )
        
        return fig.to_html(include_plotlyjs='cdn', full_html=True)
    
    @staticmethod
    def figure_to_base64(fig: plt.Figure, format: str = 'png', dpi: int = 150) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format=format, dpi=dpi, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)
        return f'data:image/{format};base64,{img_base64}'


# ============================================================================
# PRESENTATION LAYER: CLI
# ============================================================================

class HyRAMCLI:
    def __init__(self, output_dir: str = "hyram_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.workflow = HyRAMWorkflow()
        self.viz = VisualizationEngine()
    
    def run_interactive(self):
        print("\n" + "="*70)
        print("HYRAM+ PHYSICS INTERFACE (Decoupled)")
        print("="*70)
        
        while True:
            options = ["Define Scenario", "Run Analysis", "Batch Analysis", "Exit"]
            choice = self._get_choice("Select:", options)
            
            if choice == 0:
                config = self._define_scenario()
                self._last_config = config
                print(f"\n✓ Scenario defined: {config.species}")
                
            elif choice == 1:
                if not hasattr(self, '_last_config'):
                    print("\n⚠ Define scenario first!")
                    continue
                
                result = self._run_analysis(self._last_config)
                if result:
                    self._save_results(result)
                    input("\nPress Enter to continue...")
                    
            elif choice == 2:
                self._run_batch_analysis()
                
            else:
                break
    
    def _define_scenario(self) -> ScenarioConfig:
        print("\n📋 SCENARIO DEFINITION")
        print("-" * 70)
        
        fuels = ['Hydrogen', 'Methane', 'Propane']
        fuel_idx = self._get_choice("Select fuel:", fuels)
        species = fuels[fuel_idx].lower()
        
        scenarios = [
            'Small leak (1 mm @ 350 bar)',
            'Medium leak (5 mm @ 700 bar)',
            'Large leak (10 mm @ 100 bar)',
            'Custom scenario'
        ]
        scenario_idx = self._get_choice("Select scenario:", scenarios)
        
        if scenario_idx == 0:
            d_orifice, P_tank, T_tank = 1e-3, 350e5, 298.15
        elif scenario_idx == 1:
            d_orifice, P_tank, T_tank = 5e-3, 700e5, 298.15
        elif scenario_idx == 2:
            d_orifice, P_tank, T_tank = 10e-3, 100e5, 298.15
        else:
            d_mm = self._get_number("Orifice diameter (mm)", default=5, min_val=0.1, max_val=100)
            d_orifice = d_mm / 1000
            P_bar = self._get_number("Tank pressure (bar)", default=700, min_val=1, max_val=1000)
            P_tank = P_bar * 1e5
            T_tank = self._get_number("Tank temperature (K)", default=298.15, min_val=200, max_val=400)
        
        models = NozzleModelMapper.list_models()
        model_idx = self._get_choice("Select nozzle model:", models)
        nozzle_model = models[model_idx]
        
        print("\n  Release angle: 0°=horizontal, 90°=up, -90°=down")
        angle = self._get_number("Release angle (deg)", default=0, min_val=-90, max_val=90)
        
        Cd = self._get_number("Discharge coefficient", default=0.85, min_val=0.1, max_val=1.0)
        P_amb = self._get_number("Ambient pressure (Pa)", default=101325, min_val=50000, max_val=120000)
        T_amb = self._get_number("Ambient temperature (K)", default=298.15, min_val=250, max_val=320)
        RH = self._get_number("Relative humidity (0-1)", default=0.89, min_val=0, max_val=1)
        
        contours = self._get_heat_flux_contours()
        query_dist = self._get_number("Query distance for heat flux (m)", default=5, min_val=0.1, max_val=500)
        
        return ScenarioConfig(
            species=species,
            d_orifice=d_orifice,
            P_tank=P_tank,
            T_tank=T_tank,
            P_ambient=P_amb,
            T_ambient=T_amb,
            Cd=Cd,
            rel_angle_deg=angle,
            rel_humidity=RH,
            nozzle_model=nozzle_model,
            heat_flux_contours=contours,
            query_distance=query_dist
        )
    
    def _run_analysis(self, config: ScenarioConfig) -> Optional[AnalysisResult]:
        print("\n🔬 RUNNING ANALYSIS...")
        print("="*70)
        
        try:
            result = self.workflow.run(config)
            
            # Print threshold distances
            print(f"\n{'='*70}")
            print("HAZARD THRESHOLD DISTANCES")
            print(f"{'='*70}")
            for td in sorted(result.fire.threshold_distances, key=lambda x: x.threshold_kW_m2, reverse=True):
                print(f"  {td.threshold_kW_m2:>8.3f} kW/m²  →  {td.distance_m:>6.2f} m  ({td.label})")
            print(f"{'='*70}")
            
            print(f"\n✓ Mass flow: {result.mass_flow.mass_flow_rate*1000:.2f} g/s "
                  f"({'Choked' if result.mass_flow.is_choked else 'Subsonic'})")
            print(f"✓ LFL downstream distance: {result.dispersion.downstream_distance:.2f} m")
            print(f"✓ Flame visible length: {result.fire.visible_length:.2f} m")
            print(f"✓ Radiant fraction: {result.fire.radiant_fraction:.3f}")
            
            query_flux = VisualizationEngine._interpolate_flux(
                config.query_distance,
                np.array([loc[0] for loc in result.fire.flux_locations]),
                np.maximum(result.fire.heat_flux_values / 1000.0, 1e-6)
            )
            print(f"✓ Heat flux @ {config.query_distance:.1f} m: {query_flux:.3f} kW/m²")
            
            return result
            
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _save_results(self, result: AnalysisResult):
        """Save all outputs including interactive HTML plot."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results (now includes threshold_distances)
        json_path = self.output_dir / f"results_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\n✓ Saved JSON: {json_path.name}")
        
        # Save static dispersion plot
        fig1 = self.viz.create_dispersion_figure(result)
        disp_path = self.output_dir / f"dispersion_{timestamp}.png"
        fig1.savefig(disp_path, dpi=300, bbox_inches='tight')
        plt.close(fig1)
        print(f"✓ Saved dispersion plot: {disp_path.name}")
        
        # Save HyRAM native plume plot
        if result.plume.hyram_plume_plot_path and os.path.exists(result.plume.hyram_plume_plot_path):
            plume_dest = self.output_dir / f"plume_mole_fraction_{timestamp}.png"
            shutil.copy(result.plume.hyram_plume_plot_path, plume_dest)
            print(f"✓ Saved HyRAM plume plot: {plume_dest.name}")
        
        # Save static jet fire plot with thresholds
        fig2 = self.viz.create_jet_fire_figure(result)
        fire_path = self.output_dir / f"jetfire_static_{timestamp}.png"
        fig2.savefig(fire_path, dpi=300, bbox_inches='tight')
        plt.close(fig2)
        print(f"✓ Saved static jet fire plot: {fire_path.name}")
        
        # Save interactive HTML plot (NEW)
        if PLOTLY_AVAILABLE:
            html_plot = self.viz.create_interactive_jet_fire_plot(result)
            if html_plot:
                html_path = self.output_dir / f"jetfire_interactive_{timestamp}.html"
                with open(html_path, 'w', encoding='utf-8') as f:
                    f.write(html_plot)
                print(f"✓ Saved interactive plot: {html_path.name}")
                print(f"  → Open in browser to hover over data points")
        else:
            print("  ⚠ Plotly not installed. Interactive plot skipped.")
            print("    pip install plotly to enable")
        
        # Save HyRAM native fire plots
        if result.fire.hyram_temp_plot_path and os.path.exists(result.fire.hyram_temp_plot_path):
            temp_dest = self.output_dir / f"temperature_profile_{timestamp}.png"
            shutil.copy(result.fire.hyram_temp_plot_path, temp_dest)
            print(f"✓ Saved HyRAM temperature profile: {temp_dest.name}")
        
        if result.fire.hyram_flux_plot_path and os.path.exists(result.fire.hyram_flux_plot_path):
            flux_dest = self.output_dir / f"heatflux_contour_{timestamp}.png"
            shutil.copy(result.fire.hyram_flux_plot_path, flux_dest)
            print(f"✓ Saved HyRAM heat flux contour: {flux_dest.name}")
        
        # Cleanup
        self.workflow.plume_analyzer.cleanup()
        self.workflow.fire_analyzer.cleanup()
        
        print(f"\n✓ All outputs saved to: {self.output_dir.absolute()}")
    
    def _run_batch_analysis(self):
        print("\n📁 BATCH ANALYSIS")
        print("-" * 70)
        print("Enter path to JSON file with scenario array, or 'demo' for example:")
        
        path = input("Path: ").strip()
        
        if path.lower() == 'demo':
            configs = [
                ScenarioConfig(species='hydrogen', d_orifice=0.001, P_tank=350e5),
                ScenarioConfig(species='hydrogen', d_orifice=0.005, P_tank=700e5),
                ScenarioConfig(species='hydrogen', d_orifice=0.010, P_tank=100e5),
            ]
            print(f"Running {len(configs)} demo scenarios...")
        else:
            try:
                with open(path) as f:
                    data = json.load(f)
                configs = [ScenarioConfig(**item) for item in data]
            except Exception as e:
                print(f"Error loading file: {e}")
                return
        
        results = []
        for i, config in enumerate(configs):
            print(f"\n[{i+1}/{len(configs)}] {config.species}, d={config.d_orifice_mm}mm, P={config.P_tank_bar}bar")
            result = self._run_analysis(config)
            if result:
                results.append(result)
        
        print(f"\n{'='*70}")
        print(f"BATCH COMPLETE: {len(results)}/{len(configs)} successful")
        
        if results:
            csv_path = self.output_dir / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            with open(csv_path, 'w') as f:
                f.write("species,d_mm,P_bar,mass_flow_g_s,lfl_m,flame_m,query_dist_m,query_flux_kW_m2,property_line_m,personal_hazard_m,equipment_damage_m\n")
                for r in results:
                    query_flux = VisualizationEngine._interpolate_flux(
                        r.config.query_distance,
                        np.array([loc[0] for loc in r.fire.flux_locations]),
                        np.maximum(r.fire.heat_flux_values / 1000.0, 1e-6)
                    )    
                    # Standard hazard thresholds, defined once at module level.
                    property_line = PROPERTY_LINE_KW_M2
                    personal_hazard = PERSONNEL_HAZARD_KW_M2
                    equipment_damage = EQUIPMENT_DAMAGE_KW_M2
                    
                    pl_dist = None
                    ph_dist = None
                    ed_dist = None

                    if r.fire.threshold_distances:
                        for td in r.fire.threshold_distances:
                            if abs(td.threshold_kW_m2 - property_line) < 0.1:
                                pl_dist = td.distance_m
                            elif abs(td.threshold_kW_m2 - personal_hazard) < 0.1:
                                ph_dist = td.distance_m
                            elif abs(td.threshold_kW_m2 - equipment_damage) < 0.1:
                                ed_dist = td.distance_m
                    
                    pl_dist_str = f"{pl_dist:.2f}" if pl_dist is not None else ""
                    ph_dist_str = f"{ph_dist:.2f}" if ph_dist is not None else ""
                    ed_dist_str = f"{ed_dist:.2f}" if ed_dist is not None else ""

                    f.write(f"{r.config.species},{r.config.d_orifice_mm:.1f},"
                        f"{r.config.P_tank_bar:.1f},{r.mass_flow.mass_flow_rate*1000:.2f},"
                        f"{r.dispersion.downstream_distance:.2f},{r.fire.visible_length:.2f},"
                        f"{r.config.query_distance:.1f},{query_flux:.3f},"
                        f"{pl_dist_str},{ph_dist_str},{ed_dist_str}\n")
                
            print(f"✓ Saved summary: {csv_path.name}")
    
    def _get_number(self, prompt: str, default: Optional[float] = None, 
                   min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
        while True:
            try:
                if default is not None:
                    user_input = input(f"{prompt} [{default}]: ").strip()
                    if user_input == "":
                        return default
                else:
                    user_input = input(f"{prompt}: ").strip()
                
                value = float(user_input)
                if min_val is not None and value < min_val:
                    print(f"  ⚠ Value must be >= {min_val}")
                    continue
                if max_val is not None and value > max_val:
                    print(f"  ⚠ Value must be <= {max_val}")
                    continue
                return value
            except ValueError:
                print("  ⚠ Please enter a valid number")
    
    def _get_choice(self, prompt: str, options: List[str]) -> int:
        while True:
            print(f"\n{prompt}")
            for i, option in enumerate(options, 1):
                print(f"  {i}. {option}")
            try:
                choice = int(input("\nEnter choice: ").strip())
                if 1 <= choice <= len(options):
                    return choice - 1
                print(f"  ⚠ Enter 1-{len(options)}")
            except ValueError:
                print("  ⚠ Please enter a valid number")
    
    def _get_heat_flux_contours(self) -> List[float]:
        print("\n  Heat Flux Contour Levels (kW/m²)")
        print(f"  Standard: {PROPERTY_LINE_KW_M2} (property), {PERSONNEL_HAZARD_KW_M2} (personnel), {EQUIPMENT_DAMAGE_KW_M2} (equipment)")
        
        use_default = input("  Use defaults? [Y/n]: ").strip().lower()
        if use_default in ['', 'y', 'yes']:
            return list(DEFAULT_HEAT_FLUX_CONTOURS)
        
        contours = []
        print("  Enter custom values, blank to finish:")
        while True:
            val = input(f"    Contour {len(contours)+1}: ").strip()
            if val == "":
                break
            try:
                v = float(val)
                if v > 0:
                    contours.append(v)
                else:
                    print("      ⚠ Must be positive")
            except ValueError:
                print("      ⚠ Invalid number")
        
        return sorted(set(contours)) if contours else list(DEFAULT_HEAT_FLUX_CONTOURS)


# ============================================================================
# PRESENTATION LAYER: FastAPI Web API
# ============================================================================

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import JSONResponse, Response, HTMLResponse
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

if FASTAPI_AVAILABLE:
    class ScenarioRequest(BaseModel):
        species: str = Field(..., pattern="^(hydrogen|methane|propane)$")
        d_orifice_mm: float = Field(..., gt=0, le=100)
        P_tank_bar: float = Field(700, gt=0, le=1000)
        T_tank_K: float = Field(298.15, gt=200, le=400)
        P_ambient_Pa: float = Field(101325, gt=50000, le=120000)
        T_ambient_K: float = Field(298.15, gt=250, le=320)
        Cd: float = Field(0.85, gt=0.1, le=1.0)
        rel_angle_deg: float = Field(0, ge=-90, le=90)
        rel_humidity: float = Field(0.89, ge=0, le=1)
        nozzle_model: Literal["YuceilOtugen", "Birch", "Birch2", "EwanMoodie", "Molkov"] = "YuceilOtugen"
        heat_flux_contours: List[float] = Field(default_factory=lambda: list(DEFAULT_HEAT_FLUX_CONTOURS))
        query_distance_m: float = Field(5.0, gt=0.1, le=500)
        
        def to_config(self) -> ScenarioConfig:
            return ScenarioConfig(
                species=self.species,
                d_orifice=self.d_orifice_mm / 1000,
                P_tank=self.P_tank_bar * 1e5,
                T_tank=self.T_tank_K,
                P_ambient=self.P_ambient_Pa,
                T_ambient=self.T_ambient_K,
                Cd=self.Cd,
                rel_angle_deg=self.rel_angle_deg,
                rel_humidity=self.rel_humidity,
                nozzle_model=self.nozzle_model,
                heat_flux_contours=self.heat_flux_contours,
                query_distance=self.query_distance_m
            )
    
    class BatchRequest(BaseModel):
        scenarios: List[ScenarioRequest] = Field(..., min_length=1, max_length=10)
    
    app = FastAPI(
        title="HyRAM+ Physics API",
        description="Hydrogen risk assessment calculations with interactive plots",
        version="2.1.0"
    )

    from fastapi.middleware.cors import CORSMiddleware
 
    # Comma-separated list of allowed origins, e.g. "https://example.github.io".
    # Empty by default: no cross-origin browser calls until you opt in.
    _allowed_origins = [
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    _viz = VisualizationEngine()

    @contextmanager
    def _workflow_session():
        """Give each request its own workflow and always free temp directories."""
        workflow = HyRAMWorkflow()
        try:
            yield workflow
        finally:
            workflow.plume_analyzer.cleanup()
            workflow.fire_analyzer.cleanup()

    def _http_error(exc: Exception) -> HTTPException:
        logger.exception("Request failed")
        if isinstance(exc, ValueError):
            return HTTPException(status_code=422, detail=str(exc))
        return HTTPException(status_code=500, detail="Internal analysis error, see server logs")
    
    @app.get("/")
    def root():
        return {"message": "HyRAM+ Physics API", "docs": "/docs", "interactive_plots": PLOTLY_AVAILABLE}
    
    @app.get("/models")
    def list_models():
        return {
            "nozzle_models": NozzleModelMapper.list_models(),
            "fuels": ["hydrogen", "methane", "propane"]
        }
    
    @app.post("/analyze")
    def analyze(request: ScenarioRequest):
        try:
            config = request.to_config()
            with _workflow_session() as workflow:
                result = workflow.run(config)
                return result.to_dict()
        except HTTPException:
            raise
        except Exception as exc:
            raise _http_error(exc)
    
    @app.post("/analyze/interactive")
    def analyze_interactive(request: ScenarioRequest):
        """Return interactive HTML plot with threshold distances."""
        if not PLOTLY_AVAILABLE:
            raise HTTPException(status_code=503, detail="Plotly not installed. pip install plotly")
        
        try:
            config = request.to_config()
            with _workflow_session() as workflow:
                result = workflow.run(config)
                html_plot = _viz.create_interactive_jet_fire_plot(result)

            if html_plot:
                return HTMLResponse(content=html_plot)
            raise HTTPException(status_code=500, detail="Failed to generate plot")

        except HTTPException:
            raise
        except Exception as exc:
            raise _http_error(exc)
    
    @app.post("/analyze/full")
    def analyze_with_plots(request: ScenarioRequest, dpi: int = Query(150, ge=50, le=300)):
        try:
            config = request.to_config()
            with _workflow_session() as workflow:
                result = workflow.run(config)

                # Static plots
                fig_disp = _viz.create_dispersion_figure(result)
                fig_fire = _viz.create_jet_fire_figure(result)

                img_disp = VisualizationEngine.figure_to_base64(fig_disp, dpi=dpi)
                img_fire = VisualizationEngine.figure_to_base64(fig_fire, dpi=dpi)

                # Interactive plot
                interactive_html = None
                if PLOTLY_AVAILABLE:
                    interactive_html = _viz.create_interactive_jet_fire_plot(result)

                # HyRAM native plots, read before the session cleanup removes them
                hyram_plots = {}
                if result.plume.hyram_plume_plot_path and os.path.exists(result.plume.hyram_plume_plot_path):
                    with open(result.plume.hyram_plume_plot_path, 'rb') as f:
                        hyram_plots['plume_mole_fraction'] = f"data:image/png;base64,{base64.b64encode(f.read()).decode()}"

                if result.fire.hyram_temp_plot_path and os.path.exists(result.fire.hyram_temp_plot_path):
                    with open(result.fire.hyram_temp_plot_path, 'rb') as f:
                        hyram_plots['temperature_profile'] = f"data:image/png;base64,{base64.b64encode(f.read()).decode()}"

                if result.fire.hyram_flux_plot_path and os.path.exists(result.fire.hyram_flux_plot_path):
                    with open(result.fire.hyram_flux_plot_path, 'rb') as f:
                        hyram_plots['heatflux_contour'] = f"data:image/png;base64,{base64.b64encode(f.read()).decode()}"

                response = {
                    "results": result.to_dict(),
                    "plots": {
                        "dispersion": img_disp,
                        "jet_fire_static": img_fire,
                        "hyram_native": hyram_plots
                    }
                }

                if interactive_html:
                    response["plots"]["jet_fire_interactive_html"] = interactive_html

                return response

        except HTTPException:
            raise
        except Exception as exc:
            raise _http_error(exc)
    
    @app.post("/batch")
    def batch_analyze(request: BatchRequest):
        results = []
        errors = []
        
        for i, req in enumerate(request.scenarios):
            try:
                config = req.to_config()
                with _workflow_session() as workflow:
                    result = workflow.run(config)
                    results.append(result.to_dict())
            except Exception as exc:
                logger.exception("Batch scenario %d failed", i)
                errors.append({"index": i, "error": str(exc)})
        
        return {
            "successful": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors
        }
    
    @app.get("/health")
    def health_check():
        return {
            "status": "ok",
            "hyram_available": HYRAM_AVAILABLE,
            "plotly_available": PLOTLY_AVAILABLE,
            "timestamp": datetime.now().isoformat()
        }


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    cli = HyRAMCLI()
    cli.run_interactive()


if __name__ == "__main__":
    main()
