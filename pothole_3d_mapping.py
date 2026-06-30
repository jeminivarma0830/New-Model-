"""
=============================================================================
  POTHOLE 3D MAPPING ML MODEL - TF02-Pro LiDAR Ray Analysis
=============================================================================
  Project: Smart Pothole Detection System (RC Car Demo)
  Hardware: TF02-Pro LiDAR + Raspberry Pi 4B + ESP32-CAM
  Author  : Generated for Smart Pothole Project
  
  DESCRIPTION:
    - Simulates/processes multi-ray LiDAR scans over road surface
    - Detects anomalous rays (those hitting a pothole cavity)
    - Reconstructs 3D point cloud of pothole
    - Estimates: depth, diameter, volume, severity score
    - Visualizes 3D mesh + ray plot (normal vs anomalous)
    - Exports JSON payload for web dashboard
=============================================================================
"""

import numpy as np
import json
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from scipy.interpolate import griddata
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
class LidarConfig:
    """TF02-Pro LiDAR Configuration"""
    LIDAR_HEIGHT_M    = 0.45      # Height of LiDAR above road (metres)
    FOV_DEG           = 60        # Total field-of-view (degrees)
    NUM_RAYS          = 32        # Number of rays per scan
    NUM_SCANS         = 20        # Scans as vehicle moves forward
    SCAN_SPACING_M    = 0.05      # Distance between consecutive scans
    MAX_RANGE_M       = 12.0      # Max range of TF02-Pro
    NOISE_STD_M       = 0.005     # Sensor noise (5 mm std)
    ANOMALY_THRESHOLD = 2.5       # Std-devs beyond mean → anomalous ray

class PotholeConfig:
    """Simulated pothole parameters (for demo/training)"""
    CENTER_X      = 0.0           # metres
    CENTER_Y      = 1.2           # metres forward
    DIAMETER_M    = 0.45          # ~45 cm wide
    DEPTH_M       = 0.08          # ~8 cm deep
    SHAPE         = "elliptical"  # circular / elliptical / irregular


# ─────────────────────────────────────────────
#  STEP 1: RAY DATA SIMULATION / ACQUISITION
# ─────────────────────────────────────────────
class LidarRaySimulator:
    """
    Simulates TF02-Pro LiDAR scanning a road with a pothole.
    In real deployment, replace with serial data from TF02-Pro.
    """

    def __init__(self, lidar_cfg: LidarConfig, pothole_cfg: PotholeConfig):
        self.lcfg = lidar_cfg
        self.pcfg = pothole_cfg

    def _road_height(self, x: float, y: float) -> float:
        """Returns the true road surface height at (x, y). 0 = flat road."""
        dx = x - self.pcfg.CENTER_X
        dy = y - self.pcfg.CENTER_Y
        r  = self.pcfg.DIAMETER_M / 2.0
        dist = np.sqrt(dx**2 + dy**2)
        if dist < r:
            # Paraboloid depression
            depth = self.pcfg.DEPTH_M * (1 - (dist / r) ** 2)
            return -depth          # negative = below road level
        return 0.0

    def scan(self) -> dict:
        """
        Returns a dict of ray scan data:
          rays[scan_idx][ray_idx] = {
              'angle': degrees, 'distance': metres,
              'x': m, 'y': m, 'z': m, 'is_anomalous': bool
          }
        """
        angles = np.linspace(-self.lcfg.FOV_DEG/2,
                              self.lcfg.FOV_DEG/2,
                              self.lcfg.NUM_RAYS)
        scans = []

        for s in range(self.lcfg.NUM_SCANS):
            y_vehicle = s * self.lcfg.SCAN_SPACING_M   # vehicle advances forward
            scan_rays = []

            for ang in angles:
                ang_rad = np.radians(ang)
                # Horizontal hit position
                x_hit = self.lcfg.LIDAR_HEIGHT_M * np.tan(ang_rad)
                y_hit = y_vehicle
                z_road = self._road_height(x_hit, y_hit)

                # True slant distance
                vert_dist  = self.lcfg.LIDAR_HEIGHT_M - z_road
                true_range = vert_dist / np.cos(ang_rad)
                # Add sensor noise
                measured   = true_range + np.random.normal(0, self.lcfg.NOISE_STD_M)
                measured   = np.clip(measured, 0, self.lcfg.MAX_RANGE_M)

                # Reconstruct 3D hit point from measured range
                x_rec = measured * np.sin(ang_rad)
                z_rec = self.lcfg.LIDAR_HEIGHT_M - measured * np.cos(ang_rad)

                scan_rays.append({
                    'angle':       ang,
                    'distance':    measured,
                    'x':           x_rec,
                    'y':           y_hit,
                    'z':           z_rec,
                    'z_true':      z_road,
                    'is_anomalous': False    # filled in below
                })

            scans.append(scan_rays)

        return scans


# ─────────────────────────────────────────────
#  STEP 2: ANOMALOUS RAY DETECTION (ML)
# ─────────────────────────────────────────────
class AnomalyDetector:
    """
    Uses Isolation Forest to detect rays that deviate from the
    expected flat road surface — these hit the pothole cavity.
    """

    def __init__(self, threshold_std: float = 2.5):
        self.threshold_std = threshold_std
        self.model = IsolationForest(
            n_estimators=200,
            contamination=0.15,   # ~15% of rays expected inside pothole
            random_state=42
        )
        self.scaler = StandardScaler()

    def fit_predict(self, scans: list) -> list:
        """
        Labels each ray as normal (0) or anomalous (1).
        Anomalous = the ray measured MORE distance than expected
                    (it went deeper into the pothole cavity).
        """
        # Flatten all rays
        all_rays   = [r for s in scans for r in s]
        distances  = np.array([r['distance'] for r in all_rays])
        angles     = np.array([r['angle']    for r in all_rays])

        # Feature: residual from per-angle mean distance
        angle_means = {}
        for ang in np.unique(angles):
            mask = angles == ang
            angle_means[ang] = distances[mask].mean()

        residuals = np.array([
            r['distance'] - angle_means[r['angle']]
            for r in all_rays
        ])

        # --- Method A: Statistical threshold ---
        mean_r, std_r = residuals.mean(), residuals.std()
        stat_anomaly  = residuals > (mean_r + self.threshold_std * std_r)

        # --- Method B: Isolation Forest on (angle, residual) ---
        X = self.scaler.fit_transform(
            np.column_stack([angles, residuals])
        )
        iso_labels = self.model.fit_predict(X)   # -1 = anomaly

        # Combine: anomalous if EITHER method flags it
        combined = stat_anomaly | (iso_labels == -1)

        # Write back into scan structure
        idx = 0
        for s in scans:
            for r in s:
                r['is_anomalous'] = bool(combined[idx])
                r['residual']     = float(residuals[idx])
                idx += 1

        return scans


# ─────────────────────────────────────────────
#  STEP 3: 3D POINT CLOUD RECONSTRUCTION
# ─────────────────────────────────────────────
class PointCloudReconstructor:
    """
    Separates road points from pothole points and builds
    a dense 3D surface mesh of the pothole.
    """

    def __init__(self, lidar_height: float):
        self.h = lidar_height

    def extract(self, scans: list):
        road_pts    = []
        pothole_pts = []

        for s in scans:
            for r in s:
                pt = (r['x'], r['y'], r['z'])
                if r['is_anomalous']:
                    pothole_pts.append(pt)
                else:
                    road_pts.append(pt)

        return np.array(road_pts), np.array(pothole_pts)

    def interpolate_surface(self, pothole_pts: np.ndarray,
                            road_pts: np.ndarray,
                            grid_res: int = 50):
        """
        Creates an interpolated 3D surface grid for the pothole.
        Fills the cavity with a smooth mesh.
        """
        if len(pothole_pts) < 4:
            return None, None, None

        all_pts = np.vstack([road_pts, pothole_pts])
        xi      = np.linspace(all_pts[:, 0].min(), all_pts[:, 0].max(), grid_res)
        yi      = np.linspace(all_pts[:, 1].min(), all_pts[:, 1].max(), grid_res)
        Xi, Yi  = np.meshgrid(xi, yi)

        Zi = griddata(
            all_pts[:, :2], all_pts[:, 2],
            (Xi, Yi), method='cubic', fill_value=0
        )
        return Xi, Yi, Zi


# ─────────────────────────────────────────────
#  STEP 4: POTHOLE METRICS ENGINE
# ─────────────────────────────────────────────
class PotholeMetrics:
    """Computes pothole geometry and severity from point cloud."""

    @staticmethod
    def compute(pothole_pts: np.ndarray, road_pts: np.ndarray) -> dict:
        if len(pothole_pts) < 3:
            return {"error": "Not enough points to compute metrics"}

        road_z   = np.median(road_pts[:, 2]) if len(road_pts) else 0.0
        min_z    = pothole_pts[:, 2].min()
        depth_m  = float(road_z - min_z)

        # Bounding box in XY
        x_span   = pothole_pts[:, 0].max() - pothole_pts[:, 0].min()
        y_span   = pothole_pts[:, 1].max() - pothole_pts[:, 1].min()
        diameter = float(np.sqrt(x_span**2 + y_span**2))    # diagonal estimate

        # Approximate volume via ConvexHull of depression
        try:
            below_road = pothole_pts[pothole_pts[:, 2] < (road_z - 0.005)]
            if len(below_road) >= 4:
                hull    = ConvexHull(below_road)
                volume  = float(hull.volume)
            else:
                volume  = depth_m * (np.pi * (diameter/2)**2) * 0.5   # cone approx
        except Exception:
            volume  = depth_m * (np.pi * (diameter/2)**2) * 0.5

        # Severity index (0–10)
        severity = min(10.0, round(
            (depth_m / 0.05) * 3 +          # 5 cm → 3 pts
            (diameter / 0.5)  * 3 +          # 50 cm → 3 pts
            (volume   / 0.01) * 4,           # 10L  → 4 pts
        2))

        severity_label = (
            "LOW"      if severity < 3 else
            "MODERATE" if severity < 6 else
            "HIGH"     if severity < 8 else
            "CRITICAL"
        )

        return {
            "depth_m":        round(depth_m,  4),
            "depth_cm":       round(depth_m * 100, 2),
            "diameter_m":     round(diameter, 4),
            "diameter_cm":    round(diameter * 100, 2),
            "width_m":        round(x_span,   4),
            "length_m":       round(y_span,   4),
            "volume_m3":      round(volume,   6),
            "volume_liters":  round(volume * 1000, 3),
            "severity_score": severity,
            "severity_label": severity_label,
            "num_pothole_pts": len(pothole_pts),
        }


# ─────────────────────────────────────────────
#  STEP 5: VISUALISER
# ─────────────────────────────────────────────
class Visualizer:
    """Produces 3-panel 3D visualization."""

    @staticmethod
    def plot(scans, road_pts, pothole_pts, Xi, Yi, Zi,
             metrics: dict, save_path: str = None):

        fig = plt.figure(figsize=(20, 7))
        fig.patch.set_facecolor('#0d1117')

        # ── Panel 1: Ray plot (showing anomalous rays) ──
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.set_facecolor('#0d1117')
        ax1.set_title("LiDAR Ray Scan\n(orange = anomalous)",
                       color='white', fontsize=11)

        for s in scans:
            for r in s:
                lidar_pos = np.array([0, r['y'], 0.45])
                hit_pos   = np.array([r['x'], r['y'], r['z']])
                color     = '#FF6B35' if r['is_anomalous'] else '#4FC3F7'
                alpha     = 0.9      if r['is_anomalous'] else 0.25
                ax1.plot([lidar_pos[0], hit_pos[0]],
                         [lidar_pos[1], hit_pos[1]],
                         [lidar_pos[2], hit_pos[2]],
                         color=color, alpha=alpha, linewidth=0.8)

        ax1.scatter(*pothole_pts.T, c='#FF6B35', s=8, alpha=0.9, label='Pothole')
        if len(road_pts): ax1.scatter(*road_pts.T, c='#4FC3F7', s=2, alpha=0.15)
        _style_3d(ax1)

        # ── Panel 2: 3D Surface Mesh ──
        ax2 = fig.add_subplot(132, projection='3d')
        ax2.set_facecolor('#0d1117')
        ax2.set_title("3D Pothole Surface\n(interpolated mesh)",
                       color='white', fontsize=11)

        if Xi is not None:
            surf = ax2.plot_surface(Xi, Yi, Zi, cmap='RdYlGn_r',
                                    alpha=0.85, linewidth=0, antialiased=True)
            fig.colorbar(surf, ax=ax2, shrink=0.4, label='Height (m)')

        ax2.scatter(*pothole_pts.T, c='#FF6B35', s=10, alpha=0.8, zorder=5)
        _style_3d(ax2)

        # ── Panel 3: Metrics Dashboard ──
        ax3 = fig.add_subplot(133)
        ax3.set_facecolor('#0d1117')
        ax3.axis('off')
        ax3.set_title("Pothole Metrics", color='white', fontsize=13, pad=15)

        sev_color = {
            'LOW': '#4CAF50', 'MODERATE': '#FFC107',
            'HIGH': '#FF5722', 'CRITICAL': '#F44336'
        }.get(metrics.get('severity_label', ''), 'white')

        lines = [
            ("Severity",     f"  {metrics.get('severity_label','?')}  ",  sev_color),
            ("Score",        f"{metrics.get('severity_score', '?')} / 10", 'white'),
            ("Depth",        f"{metrics.get('depth_cm','?')} cm",          '#FF6B35'),
            ("Diameter",     f"{metrics.get('diameter_cm','?')} cm",       '#FF6B35'),
            ("Width",        f"{round(metrics.get('width_m',0)*100,1)} cm",'#4FC3F7'),
            ("Length",       f"{round(metrics.get('length_m',0)*100,1)} cm",'#4FC3F7'),
            ("Volume",       f"{metrics.get('volume_liters','?')} L",      '#CE93D8'),
            ("Points (hole)",f"{metrics.get('num_pothole_pts','?')}",      'grey'),
        ]

        for i, (label, value, col) in enumerate(lines):
            y = 0.92 - i * 0.11
            ax3.text(0.05, y, label + ":",  transform=ax3.transAxes,
                     color='#AAAAAA', fontsize=11, va='top')
            bg = dict(boxstyle='round,pad=0.3', facecolor=col, alpha=0.25) \
                 if col != 'grey' else None
            ax3.text(0.55, y, value, transform=ax3.transAxes,
                     color=col, fontsize=12, va='top', fontweight='bold',
                     bbox=bg)

        plt.tight_layout(pad=1.5)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor='#0d1117')
            print(f"  [✓] Plot saved → {save_path}")
        plt.show()


def _style_3d(ax):
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor('#333333')
    ax.tick_params(colors='#888888', labelsize=7)
    ax.xaxis.label.set_color('#888888')
    ax.yaxis.label.set_color('#888888')
    ax.zaxis.label.set_color('#888888')
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')


# ─────────────────────────────────────────────
#  STEP 6: DASHBOARD PAYLOAD GENERATOR
# ─────────────────────────────────────────────
class DashboardExporter:
    """Generates JSON payload for web/app dashboard."""

    @staticmethod
    def export(metrics: dict,
               gps_lat: float = 18.5204, gps_lon: float = 73.8567,
               pothole_id: str = None) -> dict:

        pothole_id = pothole_id or f"PTH-{int(time.time())}"

        payload = {
            "pothole_id":       pothole_id,
            "timestamp_utc":    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "location": {
                "latitude":     gps_lat,
                "longitude":    gps_lon,
                "map_status":   "RED",   # RED until repaired; GREEN after re-scan
            },
            "geometry": {
                "depth_cm":     metrics.get("depth_cm"),
                "diameter_cm":  metrics.get("diameter_cm"),
                "width_cm":     round(metrics.get("width_m", 0) * 100, 2),
                "length_cm":    round(metrics.get("length_m", 0) * 100, 2),
                "volume_liters":metrics.get("volume_liters"),
            },
            "severity": {
                "score":        metrics.get("severity_score"),
                "label":        metrics.get("severity_label"),
                "alert_sent":   True,
            },
            "repair_status": {
                "reported_at":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "repaired_at":  None,
                "days_to_fix":  None,
                "verified_by_sensor": False,
            },
            "3d_model_url": f"/api/potholes/{pothole_id}/3d_model",
        }

        return payload


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────
def run_pothole_mapping_pipeline(
    save_plot: str = "pothole_3d_map.png",
    gps_lat: float = 18.5204,
    gps_lon: float = 73.8567,
    export_json: str = "pothole_report.json",
    verbose: bool = True
):
    """
    Full pipeline:
      1. Simulate / acquire LiDAR scans
      2. Detect anomalous rays with ML
      3. Reconstruct 3D point cloud
      4. Compute pothole geometry & severity
      5. Visualize
      6. Export dashboard JSON
    """
    lcfg = LidarConfig()
    pcfg = PotholeConfig()

    print("\n" + "="*60)
    print("  POTHOLE 3D MAPPING PIPELINE")
    print("="*60)

    # ── 1. Simulate scans ──
    print("\n[1/5] Simulating LiDAR ray scans...")
    simulator = LidarRaySimulator(lcfg, pcfg)
    scans = simulator.scan()
    total_rays = sum(len(s) for s in scans)
    print(f"      Scans: {len(scans)}  |  Total rays: {total_rays}")

    # ── 2. Anomaly detection ──
    print("\n[2/5] Running anomaly detection (Isolation Forest + Statistical)...")
    detector = AnomalyDetector(threshold_std=lcfg.ANOMALY_THRESHOLD)
    scans    = detector.fit_predict(scans)
    n_anom   = sum(1 for s in scans for r in s if r['is_anomalous'])
    print(f"      Anomalous rays detected: {n_anom} / {total_rays}")

    # ── 3. Point cloud ──
    print("\n[3/5] Reconstructing 3D point cloud...")
    reconstructor = PointCloudReconstructor(lcfg.LIDAR_HEIGHT_M)
    road_pts, pothole_pts = reconstructor.extract(scans)
    Xi, Yi, Zi = reconstructor.interpolate_surface(pothole_pts, road_pts)
    print(f"      Road points: {len(road_pts)}  |  Pothole points: {len(pothole_pts)}")

    # ── 4. Metrics ──
    print("\n[4/5] Computing pothole geometry metrics...")
    metrics = PotholeMetrics.compute(pothole_pts, road_pts)
    if verbose:
        for k, v in metrics.items():
            print(f"      {k:22s}: {v}")

    # ── 5. Visualize ──
    print(f"\n[5/5] Generating 3D visualization → {save_plot}")
    Visualizer.plot(scans, road_pts, pothole_pts, Xi, Yi, Zi,
                    metrics, save_path=save_plot)

    # ── 6. Export JSON ──
    payload = DashboardExporter.export(metrics, gps_lat, gps_lon)
    with open(export_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\n  [✓] Dashboard JSON → {export_json}")
    print(json.dumps(payload, indent=2))

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60 + "\n")

    return scans, road_pts, pothole_pts, metrics, payload


# ─────────────────────────────────────────────
#  HOW TO INTEGRATE WITH REAL TF02-PRO DATA
# ─────────────────────────────────────────────
"""
REAL HARDWARE INTEGRATION (Raspberry Pi 4B + TF02-Pro):

    import serial

    def read_tf02_pro(port='/dev/ttyS0', baudrate=115200):
        ser = serial.Serial(port, baudrate, timeout=1)
        while True:
            if ser.in_waiting >= 9:
                raw = ser.read(9)
                if raw[0] == 0x59 and raw[1] == 0x59:
                    dist_cm = (raw[3] << 8) | raw[2]
                    strength = (raw[5] << 8) | raw[4]
                    yield dist_cm / 100.0  # convert to metres

    # Then feed distances into the pipeline instead of simulated values.
    # Mount TF02-Pro on a servo to sweep across FOV angles,
    # record (angle, distance) pairs per scan position.
"""

if __name__ == "__main__":
    run_pothole_mapping_pipeline(
        save_plot="pothole_3d_map.png",
        export_json="pothole_report.json",
        gps_lat=18.5204,
        gps_lon=73.8567,
        verbose=True
    )
