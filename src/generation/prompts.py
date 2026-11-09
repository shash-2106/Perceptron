"""Domain-specific prompt construction for synthetic perception scenarios."""
from __future__ import annotations

from typing import Literal

Domain = Literal["pcb", "driving"]

DRIVING_SYSTEM = """Create a photorealistic forward-facing dash-camera image for an autonomous-driving perception dataset. Preserve realistic road geometry, camera perspective, object scale, lane layout, traffic interactions and physically plausible lighting. Include naturally occurring road users and vehicles; do not add text, watermarks, UI overlays, artificial bounding boxes or labels. The image must look like a real camera frame, not an illustration or a game screenshot. Relevant dataset classes include car, motorcycle, rider, person, bus, truck and auto_rickshaw. Keep vulnerable road users visually plausible and appropriately scaled."""

PCB_SYSTEM = """Create a photorealistic, high-resolution, top-down industrial machine-vision photograph of a printed circuit board (PCB) on a neutral inspection surface. Preserve realistic copper traces, solder mask, pads, vias, component geometry, manufacturing texture and optical inspection lighting. Show physically plausible manufacturing defects only when requested. Do not add text, labels, arrows, bounding boxes, rulers, watermarks or artistic effects. The image must look like a real PCB inspection image, not a CAD rendering. Relevant DeepPCB defect categories include Open, Short, Mousebite, Spur, Missing-hole and Copper. Depict only the defect explicitly requested; do not invent multiple defect types."""

DRIVING_NEGATIVE = "cartoon, illustration, CGI, game screenshot, fisheye distortion, impossible road geometry, duplicated vehicles, floating objects, malformed pedestrians, text, watermark, UI, bounding boxes, labels"
PCB_NEGATIVE = "cartoon, illustration, CAD rendering, impossible traces, melted components, duplicated pads, random text, watermark, UI, bounding boxes, labels, extreme perspective, low resolution"


def build_prompt(domain: Domain | str, user_prompt: str) -> tuple[str, str]:
    """Return (positive_prompt, negative_prompt) for the selected domain."""
    domain = domain.lower().strip()
    user_prompt = user_prompt.strip()
    if not user_prompt:
        raise ValueError("prompt must not be empty")

    if domain in {"driving", "idd", "idd_aw", "autonomous_driving"}:
        return f"{DRIVING_SYSTEM}\nScenario requirements: {user_prompt}", DRIVING_NEGATIVE
    if domain in {"pcb", "industrial_pcb", "deeppcb"}:
        return f"{PCB_SYSTEM}\nInspection scenario requirements: {user_prompt}", PCB_NEGATIVE
    raise ValueError(f"Unsupported domain: {domain!r}. Use 'driving' or 'pcb'.")

# Prompt recipes are examples for the agent/user to specialize; they are not
# guarantees that the generator will produce correctly labelled objects.
PROMPT_RECIPES = {
    "driving": {
        "fog": "Dense early-morning fog on a realistic urban road, reduced visibility and softened distant contrast, with clearly plausible pedestrians, riders and motorcycles at different distances. Forward-facing dash-camera perspective.",
        "rain": "Heavy monsoon rain on a realistic city road, visible windshield droplets and wet-road reflections, reduced visibility, pedestrians and two-wheelers moving naturally. Forward-facing dash-camera perspective.",
        "low_light": "Nighttime urban arterial road with low ambient illumination, realistic headlight glare and dark road edges, pedestrians and motorcycle riders partially illuminated but physically plausible. Forward-facing dash-camera perspective.",
        "snow": "A realistic road scene during moderate snowfall, snowflakes at varied distances, partially wet road surface and reduced visibility, with plausible cars, pedestrians and motorcycles. Forward-facing dash-camera perspective.",
    },
    "pcb": {
        "open": "A single clearly localized open-circuit defect interrupting one copper trace on an otherwise realistic PCB.",
        "short": "A single localized short-circuit defect connecting adjacent copper traces on an otherwise realistic PCB.",
        "mousebite": "A single mousebite edge defect with small semicircular material loss along the PCB edge.",
        "spur": "A single small copper spur extending from a trace into the clearance area.",
        "missing_hole": "A single missing drilled via or through-hole at a location where a hole is expected.",
        "copper": "A localized excess-copper defect in the solder-mask or trace region, with realistic manufacturing texture.",
    },
}


def get_prompt_recipe(domain: str, condition: str) -> str:
    """Fetch a curated starting prompt; caller should add scene-specific detail."""
    domain_key = "driving" if domain.lower() in {"driving", "idd", "idd_aw"} else "pcb"
    try:
        return PROMPT_RECIPES[domain_key][condition.lower().replace("-", "_")]
    except KeyError as exc:
        raise ValueError(f"No prompt recipe for {domain!r}/{condition!r}") from exc
