"""
Procedural Corruptions & Physics-Informed Perturbation Generator.
Provides deterministic, zero-cost, reproducible environmental and sensor corruptions
for Autonomous Driving (IDD-AW) and PCB Defect Inspection.
Preserves spatial coordinate alignment for YOLO bounding boxes while attenuating SNR.
"""

import os
import shutil
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from src.generation.base import BaseScenarioGenerator

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class ProceduralScenarioGenerator(BaseScenarioGenerator):
    """
    Applies controlled atmospheric, optical, and sensor perturbations to images.
    Implements standard models:
    - Driving: Fog (Koschmieder scattering), Rain (streak convolution + droplet scatter),
               Night Glare (non-linear attenuation + localized Gaussian bloom),
               Low Light (gamma expansion + sensor noise), Occlusion (lens smear/wiper streak).
    - PCB: Lighting Variations (illumination gradient), Reflections (specular glints/bloom),
           Blur (defocus / motion blur), Occlusion (particulate contamination / solder dust).
    """

    def __init__(self):
        self.has_cv2 = HAS_CV2

    def generate(
        self,
        image_path: str,
        condition: str,
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        seed: int = 42,
        **kwargs
    ) -> Dict[str, Any]:
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(f"Source image not found: {image_path}")

        # Clip severity to [0.1, 1.0]
        sev = max(0.1, min(1.0, float(severity)))
        cond_norm = condition.lower().strip()
        cond_tag = cond_norm.replace(" ", "_")

        out_dir = Path(output_dir or "outputs/procedural") / domain / f"{cond_tag}_sev{sev:.1f}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img_path = out_dir / f"{img_p.stem}_{cond_tag}_sev{sev:.1f}.png"
        meta_out_path = out_dir / f"{img_p.stem}_{cond_tag}_sev{sev:.1f}_meta.json"

        # Check for paired YOLO label file
        label_path = self._find_paired_label(img_p)
        ambiguous_boxes, ambiguity_flag = self._assess_visual_ambiguity(
            label_path=label_path,
            condition=cond_norm,
            severity=sev
        )

        if not self.has_cv2:
            # Fallback if OpenCV/NumPy are missing in environment
            shutil.copy2(img_p, out_img_path)
            res = {
                "status": "fallback_copy",
                "backend": "procedural_cv",
                "domain": domain,
                "condition": condition,
                "severity": sev,
                "seed": seed,
                "source_image": str(img_p),
                "output_image": str(out_img_path),
                "output_video": None,
                "paired_label": str(label_path) if label_path else None,
                "annotation_status": "preserved_exact",
                "annotation_note": "OpenCV not found. Image copied unperturbed.",
                "visual_ambiguity_flag": False,
                "ambiguous_annotations": [],
                "metadata": {"severity": sev, "cv2_available": False, "seed": seed}
            }
            meta_out_path.write_text(json.dumps(res, indent=2))
            return res

        img = cv2.imread(str(img_p))
        if img is None:
            raise ValueError(f"Failed to read image with OpenCV: {image_path}")

        orig_h, orig_w = img.shape[:2]

        # Use seeded NumPy generator for 100% deterministic reproducibility
        rng = np.random.default_rng(seed)

        # Route by domain and condition
        params_used = {"seed": seed, "severity": sev}
        if domain.lower() in ("driving", "idd", "idd_aw"):
            perturbed, specific_params = self._apply_driving_condition(img, cond_norm, sev, rng)
        elif domain.lower() in ("pcb", "defect"):
            perturbed, specific_params = self._apply_pcb_condition(img, cond_norm, sev, rng)
        else:
            perturbed, specific_params = self.apply_fog(img, sev)

        params_used.update(specific_params)

        # STRICT VERIFICATION: Dimensions must remain exactly unchanged
        assert perturbed.shape[:2] == (orig_h, orig_w), (
            f"Dimension mismatch: expected ({orig_w}, {orig_h}), got ({perturbed.shape[1]}, {perturbed.shape[0]})"
        )

        cv2.imwrite(str(out_img_path), perturbed)

        annotation_note = (
            "NOTICE ON SIMULATION FIDELITY & ANNOTATION PRESERVATION: "
            "Procedural transformations apply 2D mathematical image perturbations (contrast reduction, "
            "convolution kernels, synthetic additive artifacts). Bounding box spatial coordinates "
            "remain strictly pixel-aligned with the original annotations. However, synthetic perturbation "
            "does not guarantee complete physical optical realism, nor does it model 3D scene depth "
            "or non-Lambertian multi-bounce light transport."
        )

        result_dict = {
            "status": "success",
            "backend": "procedural_cv",
            "domain": domain,
            "condition": condition,
            "severity": sev,
            "seed": seed,
            "source_image": str(img_p),
            "output_image": str(out_img_path),
            "output_video": None,
            "paired_label": str(label_path) if label_path else None,
            "annotation_status": "preserved_exact",
            "annotation_note": annotation_note,
            "visual_ambiguity_flag": ambiguity_flag,
            "ambiguous_annotations": ambiguous_boxes,
            "metadata": {
                "original_dimensions": [orig_w, orig_h],
                "transformed_dimensions": [orig_w, orig_h],
                "params_used": params_used
            }
        }

        # Write audit trail
        try:
            meta_out_path.write_text(json.dumps(result_dict, indent=2))
        except Exception:
            pass

        return result_dict

    # -------------------------------------------------------------------------
    # Helper: Locate Paired Annotation & Flag Visual Ambiguity
    # -------------------------------------------------------------------------

    def _find_paired_label(self, img_path: Path) -> Optional[Path]:
        parts = list(img_path.parts)
        if "images" in parts:
            idx = parts.index("images")
            label_parts = list(parts)
            label_parts[idx] = "labels"
            candidate = Path(*label_parts).with_suffix(".txt")
            if candidate.exists():
                return candidate
        return None

    def _assess_visual_ambiguity(
        self,
        label_path: Optional[Path],
        condition: str,
        severity: float
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Flag objects whose bounding box contrast or spatial resolution is degraded
        to the point where ground-truth verification becomes visually ambiguous.
        """
        if not label_path or not label_path.exists():
            return [], False

        ambiguous = []
        try:
            lines = label_path.read_text().splitlines()
            for line_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    area_fraction = bw * bh

                    # Flag condition 1: Severe blur on tiny objects (micro-defects or distant pedestrians)
                    if "blur" in condition and severity >= 0.5 and area_fraction < 0.005:
                        ambiguous.append({
                            "annotation_index": line_idx,
                            "class_id": cls_id,
                            "bbox": [xc, yc, bw, bh],
                            "reason": f"Defocus blur kernel exceeds object spatial extent (area fraction: {area_fraction:.5f})"
                        })
                    # Flag condition 2: Severe fog or low light on distant objects
                    elif ("fog" in condition or "low light" in condition or "dark" in condition) and severity >= 0.7 and area_fraction < 0.003:
                        ambiguous.append({
                            "annotation_index": line_idx,
                            "class_id": cls_id,
                            "bbox": [xc, yc, bw, bh],
                            "reason": f"Atmospheric scattering reduces local contrast below human/detector discrimination threshold"
                        })
                    # Flag condition 3: Specular glint directly overlapping annotation
                    elif ("reflection" in condition or "glare" in condition) and severity >= 0.7:
                        # Upper or center area where glare typically concentrates
                        if 0.35 <= xc <= 0.65 and 0.40 <= yc <= 0.70:
                            ambiguous.append({
                                "annotation_index": line_idx,
                                "class_id": cls_id,
                                "bbox": [xc, yc, bw, bh],
                                "reason": "High-intensity specular bloom saturation covers annotation bounding box"
                            })
        except Exception:
            pass

        return ambiguous, len(ambiguous) > 0

    # -------------------------------------------------------------------------
    # Domain 2: Autonomous Driving Transformations
    # -------------------------------------------------------------------------

    def _apply_driving_condition(
        self, img: "np.ndarray", condition: str, sev: float, rng: "np.random.Generator"
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        if "fog" in condition:
            return self.apply_fog(img, sev)
        elif "rain" in condition:
            return self.apply_rain(img, sev, rng)
        elif "glare" in condition:
            return self.apply_glare(img, sev, rng)
        elif "low light" in condition or "low_light" in condition or "dark" in condition:
            return self.apply_lowlight(img, sev, rng)
        elif "occlusion" in condition or "wiper" in condition:
            return self.apply_driving_occlusion(img, sev, rng)
        else:
            return self.apply_fog(img, sev)

    def apply_fog(self, img: "np.ndarray", severity: float = 0.5) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Koschmieder's atmospheric scattering approximation:
        I(x, y) = I_0(x, y) * t(y) + A * (1 - t(y))
        where transmission t(y) decreases with simulated distance/depth.
        """
        h, w, c = img.shape
        y = np.linspace(1.0, 0.2, h, dtype=np.float32)[:, None]
        beta = 0.8 + 2.2 * severity
        transmission = np.exp(-beta * y)
        transmission = np.repeat(transmission[:, :, None], c, axis=2)
        transmission = np.tile(transmission, (1, w, 1))

        airlight_val = [210.0, 215.0, 220.0]
        airlight = np.array(airlight_val, dtype=np.float32)
        airlight = np.tile(airlight, (h, w, 1))

        foggy = img.astype(np.float32) * transmission + airlight * (1.0 - transmission)
        res = np.clip(foggy, 0, 255).astype(np.uint8)
        params = {"beta": beta, "airlight": airlight_val}
        return res, params

    def apply_rain(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates rain streaks via directional motion kernel + subtle contrast attenuation.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        h, w, _ = img.shape
        alpha = 1.0 - 0.2 * severity
        beta = 10 * severity
        res = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        streak_density = int(450 * severity)
        streak_mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(streak_density):
            x1 = rng.integers(0, w)
            y1 = rng.integers(0, h)
            length = rng.integers(15, 35)
            x2 = int(x1 - length * 0.35)
            y2 = int(y1 + length)
            intensity = float(rng.uniform(160, 255))
            cv2.line(streak_mask, (x1, y1), (x2, y2), intensity, 1)

        streak_blur = cv2.GaussianBlur(streak_mask, (3, 7), 0)
        streak_bgr = cv2.merge([streak_blur, streak_blur, streak_blur])

        res = np.clip(res.astype(np.float32) + 0.6 * streak_bgr, 0, 255).astype(np.uint8)
        params = {"streak_density": streak_density, "contrast_alpha": alpha, "brightness_beta": beta}
        return res, params

    def apply_glare(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates nighttime oncoming headlight / streetlamp glare:
        Darkens surrounding scene (low ambient illumination) and adds localized high-intensity bloom.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        h, w, _ = img.shape
        gamma = 1.4 + 1.2 * severity
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        darkened = cv2.LUT(img, table)

        glare_mask = np.zeros((h, w), dtype=np.float32)
        num_glare_sources = max(1, int(3 * severity))
        centers = [
            (int(w * 0.42), int(h * 0.58)),  # Oncoming vehicle lane
            (int(w * 0.38), int(h * 0.58)),
            (int(w * 0.55), int(h * 0.35))   # Elevated streetlamp
        ]
        centers_used = []
        for idx in range(min(num_glare_sources, len(centers))):
            cx, cy = centers[idx]
            radius = int((60 + 80 * severity) * (h / 720.0))
            cv2.circle(glare_mask, (cx, cy), radius, 255.0, -1)
            centers_used.append({"cx": cx, "cy": cy, "radius": radius})

        glare_bloom = cv2.GaussianBlur(glare_mask, (99, 99), 0)
        glare_bgr = cv2.merge([glare_bloom * 0.8, glare_bloom * 0.95, glare_bloom])

        res = np.clip(darkened.astype(np.float32) + glare_bgr, 0, 255).astype(np.uint8)
        params = {"gamma": gamma, "glare_sources": centers_used}
        return res, params

    def apply_lowlight(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates non-linear sensor underexposure and sensor shot/thermal noise.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        gamma = 1.5 + 2.0 * severity
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        darkened = cv2.LUT(img, table)

        noise_sigma = 8.0 * severity
        noise = rng.normal(0, noise_sigma, darkened.shape)
        noisy = np.clip(darkened.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        params = {"gamma": gamma, "noise_sigma": noise_sigma}
        return noisy, params

    def apply_driving_occlusion(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates camera wiper streaks and windshield smudge occluding parts of the frame.
        """
        h, w, _ = img.shape
        res = img.copy()
        mask = np.ones((h, w, 1), dtype=np.float32)

        center = (int(w * 0.5), int(h * 1.1))
        axes = (int(w * 0.65), int(h * 0.85))
        thickness = int(15 * severity) + 5
        cv2.ellipse(mask, center, axes, 0, 190, 350, 0.4, thickness)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)[:, :, None]

        res = np.clip(res.astype(np.float32) * mask + (1.0 - mask) * 140.0, 0, 255).astype(np.uint8)
        params = {"center": center, "axes": axes, "thickness": thickness}
        return res, params

    # -------------------------------------------------------------------------
    # Domain 1: PCB Defect Inspection Transformations
    # -------------------------------------------------------------------------

    def _apply_pcb_condition(
        self, img: "np.ndarray", condition: str, sev: float, rng: "np.random.Generator"
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        if "lighting" in condition or "illumination" in condition:
            return self.apply_pcb_lighting_variation(img, sev, rng)
        elif "reflection" in condition or "glare" in condition or "specular" in condition:
            return self.apply_pcb_reflections(img, sev, rng)
        elif "blur" in condition:
            return self.apply_pcb_blur(img, sev, rng)
        elif "occlusion" in condition or "dust" in condition or "contaminat" in condition:
            return self.apply_pcb_occlusion(img, sev, rng)
        else:
            return self.apply_pcb_lighting_variation(img, sev, rng)

    def apply_pcb_lighting_variation(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates non-uniform industrial inspection light distribution
        (uneven ring-light illumination or corner shadow falloff).
        """
        h, w, c = img.shape
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        dist = np.sqrt(X**2 + Y**2)
        falloff = 1.0 - (0.5 * severity) * dist
        falloff = np.clip(falloff, 0.2, 1.3)[:, :, None]
        res = np.clip(img.astype(np.float32) * falloff, 0, 255).astype(np.uint8)
        params = {"max_falloff_scale": 0.5 * severity}
        return res, params

    def apply_pcb_reflections(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates specular highlights and harsh glints on metallic traces, copper pads, and solder joints.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        h, w, _ = img.shape
        glint_mask = np.zeros((h, w), dtype=np.float32)

        num_glints = int(4 + 8 * severity)
        glint_coords = []
        for _ in range(num_glints):
            gx = int(rng.integers(int(w * 0.1), int(w * 0.9)))
            gy = int(rng.integers(int(h * 0.1), int(h * 0.9)))
            radius = int(rng.integers(8, 25) * severity + 5)
            cv2.circle(glint_mask, (gx, gy), radius, 255.0, -1)
            glint_coords.append({"x": gx, "y": gy, "radius": radius})

        glint_bloom = cv2.GaussianBlur(glint_mask, (31, 31), 0)
        glint_bgr = cv2.merge([glint_bloom, glint_bloom, glint_bloom])

        res = np.clip(img.astype(np.float32) + glint_bgr * (0.8 + 0.4 * severity), 0, 255).astype(np.uint8)
        params = {"num_glints": num_glints, "glints": glint_coords}
        return res, params

    def apply_pcb_blur(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates optical defocus or camera vibration on a high-speed inspection conveyor.
        """
        ksize = int(5 + 14 * severity)
        if ksize % 2 == 0:
            ksize += 1

        blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
        params = {"ksize": ksize}
        return blurred, params

    def apply_pcb_occlusion(
        self, img: "np.ndarray", severity: float = 0.5, rng: Optional["np.random.Generator"] = None
    ) -> Tuple["np.ndarray", Dict[str, Any]]:
        """
        Simulates particulate contamination (airborne dust, solder flux residue, fiber specks)
        settled on PCB surfaces.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        h, w, _ = img.shape
        res = img.copy()

        num_particles = int(25 + 75 * severity)
        particles = []
        for _ in range(num_particles):
            px = int(rng.integers(0, w))
            py = int(rng.integers(0, h))
            prad = int(rng.integers(1, 4))
            color = (int(rng.integers(20, 60)), int(rng.integers(20, 60)), int(rng.integers(20, 60)))
            cv2.circle(res, (px, py), prad, color, -1)
            particles.append({"x": px, "y": py, "r": prad})

        params = {"num_particles": num_particles}
        return res, params
