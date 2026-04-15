"""
HealthSaarthi — Ambulance Route Optimization & Hospital Dispatch Algorithm
===========================================================================
Innothon 3.0  | SKITM Indore
Team: Aditya Kumrawat · Aarushi Shah · Aditya Tiwari · Shreyansh Sharma

ALGORITHM OVERVIEW
------------------
This is a multi-stage weighted scoring algorithm that selects the OPTIMAL
hospital for an incoming emergency patient — not just the nearest one.

Stage 1 → Compute Triage Score (0–100) from live IoT vitals
          Lower score = more critical. Driven by SpO2, HR, BP, age, conditions.

Stage 2 → Derive Patient Needs from triage score + medical conditions
          What does this patient actually need? ICU? Ventilator? Cardiologist?

Stage 3 → Fetch OSRM ETAs for all hospitals in parallel (async HTTP)
          Real road-network travel time, not straight-line distance.

Stage 4 → Score every hospital using a dynamic weighted formula
          Weights shift automatically based on triage severity:
          CRITICAL -> ETA and ICU matter most (speed = survival)
          STABLE   -> Specialist precision matters more than speed

Stage 5 → Conflict Resolution
          If two ambulances need the same last ICU bed:
          Priority = (100 - triageScore) + (1 / etaMinutes) * 10
          Sicker patient always wins.

Stage 6 → Return full DispatchResult with reasoning, confidence score,
          OSRM route polyline, and top alternatives.

Usage:
    import asyncio
    result = asyncio.run(dispatch_optimal_ambulance(patient, ambulance_location, hospitals))
    print(result["selected_hospital"].name)
"""

import asyncio
import aiohttp
import math
import logging
from dataclasses import dataclass, field
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("HealthSaarthi.Dispatch")


# ---------------------------------------------------------------------------
# SECTION 1 — CONFIGURATION
# ---------------------------------------------------------------------------

OSRM_BASE_URL          = "http://router.project-osrm.org/route/v1/driving"
GEOFENCE_RADIUS_METERS  = 500   # Bed Reserved->Occupied trigger distance
BED_EXPIRY_MINUTES      = 20    # Auto-release if ambulance doesn't arrive
MAX_HOSPITALS_TO_SCORE  = 15    # Cap to avoid OSRM flood
MIN_ACCEPTABLE_SCORE    = 10.0  # Below this → emergency fallback
OSRM_TIMEOUT_SECONDS    = 5


# ---------------------------------------------------------------------------
# SECTION 2 — DATA CLASSES
# ---------------------------------------------------------------------------

@dataclass
class Vitals:
    """
    Live vitals streamed from the IoT patch (ESP32 + MAX30102 + MPU6050).
    Published over MQTT to HiveMQ broker every 1 second.
    """
    hr: float             # Heart rate (bpm) — normal: 60–100
    spo2: float           # Oxygen saturation (%) — normal: 95–100
    bp_sys: float         # Systolic BP (mmHg) — normal: <120
    bp_dia: float         # Diastolic BP (mmHg) — normal: <80
    temp: float = 37.0    # Body temperature (°C) — normal: 36.5–37.5
    motion: str = "still" # "still" | "moving" | "fall_detected"


@dataclass
class PatientProfile:
    """
    Combined patient data from QR scan (health resume) + live IoT vitals.
    QR provides static medical history; IoT provides real-time vitals.
    """
    patient_id: str
    age: int
    blood_type: str                             # e.g. "A+", "B+", "O-"
    conditions: list = field(default_factory=list)   # e.g. ["cardiac", "diabetes"]
    allergies: list  = field(default_factory=list)   # e.g. ["penicillin"]
    medications: list= field(default_factory=list)   # Current medications
    vitals: Optional[Vitals] = None


@dataclass
class HospitalResource:
    """
    Real-time resource state of a hospital (from Firebase RT DB).
    Resource counts auto-decrement when patients arrive via geofence trigger.
    """
    hospital_id: str
    name: str
    lat: float
    lng: float
    icu_beds_free: int

    
    icu_beds_total: int
    ventilators_free: int
    o2_cylinders_free: int
    blood_bank_stock: list          # e.g. ["A+", "O+", "B-"]
    specialists_on_duty: list       # e.g. ["cardio", "neuro", "ortho"]
    er_doctors_on_duty: int
    stress_index: float             # 0–100. Higher = more overwhelmed
    incoming_ambulances: int = 0    # Already-dispatched ambulances en route here


@dataclass
class Location:
    """Geographic coordinate pair."""
    lat: float
    lng: float


@dataclass
class PatientNeeds:
    """
    Derived from triage score + conditions.
    Answers: what does this patient specifically need from a hospital?
    """
    requires_icu: bool
    requires_ventilator: bool
    required_specialist: Optional[str]  # e.g. "cardio", None if not needed
    required_blood_type: str
    urgency_multiplier: float           # 1.0 | 1.5 | 2.0 scales ETA weight


@dataclass
class RouteResult:
    """OSRM route data for a specific ambulance-to-hospital path."""
    eta_minutes: float
    distance_km: float
    polyline: list   # [[lng, lat], ...] for Leaflet.js map rendering
    steps: list      # Turn-by-turn directions for driver app


@dataclass
class HospitalScore:
    """Full weighted scoring result for one hospital."""
    hospital_id: str
    total_score: float       # Final score — higher is better
    reasons: list            # Positive factors shown as green chips in UI
    penalties: list          # Negative factors shown as amber chips in UI
    eta_minutes: float


# ---------------------------------------------------------------------------
# SECTION 3 — STAGE 1: TRIAGE SCORE COMPUTATION
# ---------------------------------------------------------------------------

def compute_triage_score(vitals: Vitals, patient: PatientProfile) -> float:
    """
    Compute a severity score (0–100) from live IoT vitals.
    Score starts at 100 (healthy) and deductions are applied for danger signs.
    Lower score = more critical patient.

    SpO2 carries the highest single deduction because oxygen deprivation
    causes irreversible brain damage in minutes. All other vitals are
    secondary to maintaining oxygen saturation.
    """
    score = 100.0

    # SpO2 (Oxygen Saturation) — highest priority vital
    # <90% = respiratory failure; brain damage begins within minutes
    if vitals.spo2 < 90:
        score -= 35    # CRITICAL — immediate life threat
    elif vitals.spo2 < 94:
        score -= 20    # Serious hypoxia
    elif vitals.spo2 < 97:
        score -= 8     # Mild hypoxia

    # Heart Rate — extremes indicate shock or arrhythmia
    # Normal range: 60–100 bpm
    if vitals.hr > 130:
        score -= 25    # Severe tachycardia — shock, heart failure
    elif vitals.hr < 50:
        score -= 25    # Severe bradycardia — heart block
    elif vitals.hr > 110:
        score -= 15    # Moderate tachycardia
    elif vitals.hr < 60:
        score -= 10    # Mild bradycardia

    # Blood Pressure (Systolic)
    # <80 mmHg = hypotensive shock; >180 = hypertensive crisis
    if vitals.bp_sys < 80:
        score -= 25    # Shock — organs losing perfusion
    elif vitals.bp_sys < 90:
        score -= 15    # Borderline hypotension
    elif vitals.bp_sys > 180:
        score -= 20    # Hypertensive crisis — stroke risk

    # Temperature deviations
    if vitals.temp > 40.0:
        score -= 8     # Hyperpyrexia
    elif vitals.temp < 35.0:
        score -= 12    # Hypothermia

    # Fall detection (MPU6050 accelerometer)
    if vitals.motion == "fall_detected":
        score -= 10    # Possible trauma

    # Pre-existing conditions from QR health resume
    # These amplify risk from vital deviations
    condition_deductions = {
        "cardiac":        10,
        "hypertension":    5,
        "diabetes":        5,
        "copd":            8,
        "asthma":          5,
        "stroke_history":  8,
        "kidney_disease":  6,
    }
    for cond in patient.conditions:
        score -= condition_deductions.get(cond.lower(), 0)

    # Age risk factor
    if patient.age > 70:
        score -= 8     # Elderly: slower recovery, more comorbidities
    elif patient.age > 60:
        score -= 4
    elif patient.age < 5:
        score -= 8     # Paediatric: limited physiological reserve

    return max(0.0, min(100.0, score))


def get_triage_level(score: float) -> str:
    """
    Convert numeric triage score to categorical severity level.
    This level drives which hospital scoring weights are applied.
    """
    if score < 30:  return "CRITICAL"   # Immediate life threat
    if score < 55:  return "SERIOUS"    # Urgent care needed
    if score < 75:  return "MODERATE"   # Prompt care
    return "STABLE"                      # Standard care


# ---------------------------------------------------------------------------
# SECTION 4 — STAGE 2: DERIVE PATIENT NEEDS
# ---------------------------------------------------------------------------

# Maps medical conditions to the required specialist type
CONDITION_TO_SPECIALIST = {
    "cardiac":       "cardio",
    "heart_attack":  "cardio",
    "arrhythmia":    "cardio",
    "stroke":        "neuro",
    "head_injury":   "neuro",
    "seizure":       "neuro",
    "fracture":      "ortho",
    "trauma":        "ortho",
    "respiratory":   "pulmo",
    "copd":          "pulmo",
    "asthma":        "pulmo",
    "diabetes":      "endo",
    "kidney_disease":"nephro",
    "burn":          "plastics",
    "pregnancy":     "obgyn",
}


def derive_patient_needs(patient: PatientProfile, triage_score: float, vitals: Vitals) -> PatientNeeds:
    """
    Determine what this specific patient needs from a hospital.
    This drives the scoring weights — we don't score hospitals generically,
    we score them against what THIS patient requires right now.
    """

    # ICU needed if patient is critical or serious
    requires_icu = triage_score < 55

    # Ventilator needed if patient cannot maintain oxygenation independently
    requires_ventilator = vitals.spo2 < 90

    # Specialist: first check conditions from QR, then infer from vitals pattern
    required_specialist = None
    for condition in patient.conditions:
        specialist = CONDITION_TO_SPECIALIST.get(condition.lower())
        if specialist:
            required_specialist = specialist
            break

    if required_specialist is None:
        # Infer from vitals pattern when no condition data available
        if vitals.spo2 < 92 and vitals.hr > 100:
            required_specialist = "pulmo"   # Respiratory distress pattern
        elif vitals.hr > 140 or (vitals.bp_sys < 85 and vitals.hr > 110):
            required_specialist = "cardio"  # Shock pattern — likely cardiac
        elif vitals.bp_sys > 180 and vitals.hr < 70:
            required_specialist = "neuro"   # Hypertension + bradycardia = neuro event

    # Urgency multiplier scales how aggressively ETA is weighted
    urgency_map = {"CRITICAL": 2.0, "SERIOUS": 1.5, "MODERATE": 1.2, "STABLE": 1.0}
    urgency_multiplier = urgency_map[get_triage_level(triage_score)]

    return PatientNeeds(
        requires_icu=requires_icu,
        requires_ventilator=requires_ventilator,
        required_specialist=required_specialist,
        required_blood_type=patient.blood_type,
        urgency_multiplier=urgency_multiplier,
    )


# ---------------------------------------------------------------------------
# SECTION 5 — STAGE 3: OSRM ROUTE FETCHING
# ---------------------------------------------------------------------------

async def get_osrm_route(session, origin: Location, destination: Location, hospital_id: str):
    """
    Fetch real road-network route from ambulance to hospital via OSRM.
    Returns actual travel time accounting for road topology — not straight-line distance.
    Uses aiohttp for non-blocking HTTP so all hospitals are queried in parallel.
    """
    # OSRM expects coordinates as lng,lat (note: reversed from standard lat,lng)
    coords = f"{origin.lng},{origin.lat};{destination.lng},{destination.lat}"
    url = f"{OSRM_BASE_URL}/{coords}"
    params = {"overview": "full", "geometries": "geojson", "steps": "true"}

    try:
        timeout = aiohttp.ClientTimeout(total=OSRM_TIMEOUT_SECONDS)
        async with session.get(url, params=params, timeout=timeout) as resp:
            if resp.status != 200:
                return hospital_id, None
            data = await resp.json()
            if not data.get("routes"):
                return hospital_id, None

            route = data["routes"][0]
            return hospital_id, RouteResult(
                eta_minutes=round(route["duration"] / 60.0, 1),
                distance_km=round(route["distance"] / 1000.0, 2),
                polyline=route["geometry"]["coordinates"],
                steps=route["legs"][0]["steps"] if route.get("legs") else [],
            )
    except Exception as e:
        log.warning(f"OSRM failed for {hospital_id}: {e}")
        return hospital_id, None


def haversine_km(loc1: Location, loc2: Location) -> float:
    """
    Straight-line distance using the Haversine formula.
    Used as fallback ETA estimate when OSRM is unavailable.
    """
    R = 6371.0
    la1, lo1 = math.radians(loc1.lat), math.radians(loc1.lng)
    la2, lo2 = math.radians(loc2.lat), math.radians(loc2.lng)
    a = math.sin((la2-la1)/2)**2 + math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


def fallback_eta(ambulance_loc: Location, hospital: HospitalResource) -> RouteResult:
    """
    Generate estimated ETA using straight-line distance when OSRM is down.
    Assumes 40 km/h average urban ambulance speed with 15% buffer for turns.
    """
    d = haversine_km(ambulance_loc, Location(hospital.lat, hospital.lng))
    eta = (d / 40.0) * 60.0 * 1.15
    return RouteResult(eta_minutes=round(eta, 1), distance_km=round(d, 2), polyline=[], steps=[])


async def fetch_all_osrm_routes(ambulance_location: Location, hospitals: list) -> dict:
    """
    Fetch OSRM routes for ALL hospitals simultaneously using asyncio.gather.
    Total latency = slowest single OSRM call (not the sum of all calls).
    Falls back to Haversine for any hospital where OSRM fails.
    """
    targets = hospitals[:MAX_HOSPITALS_TO_SCORE]
    hospital_map = {h.hospital_id: h for h in targets}

    async with aiohttp.ClientSession() as session:
        tasks = [
            get_osrm_route(session, ambulance_location, Location(h.lat, h.lng), h.hospital_id)
            for h in targets
        ]
        results = await asyncio.gather(*tasks)

    route_map = {}
    for hospital_id, route in results:
        if route is not None:
            route_map[hospital_id] = route
        else:
            # OSRM unavailable — use straight-line estimate
            log.warning(f"Using Haversine fallback for {hospital_id}")
            route_map[hospital_id] = fallback_eta(ambulance_location, hospital_map[hospital_id])

    return route_map`1  `


# ---------------------------------------------------------------------------
# SECTION 6 — STAGE 4: DYNAMIC HOSPITAL SCORING
# ---------------------------------------------------------------------------

# Weights shift based on how critical the patient is.
# CRITICAL: Speed (ETA) and immediate resources (ICU) dominate — every second counts.
# STABLE:   Specialist fit and hospital quality dominate — time is less critical.
SCORING_WEIGHTS = {
    "CRITICAL": {"icu": 30, "specialist": 20, "eta": 30, "capacity": 10, "ventilator": 10},
    "SERIOUS":  {"icu": 25, "specialist": 25, "eta": 20, "capacity": 20, "ventilator": 10},
    "MODERATE": {"icu": 20, "specialist": 30, "eta": 15, "capacity": 25, "ventilator": 10},
    "STABLE":   {"icu": 15, "specialist": 35, "eta": 10, "capacity": 30, "ventilator": 10},
}


def score_hospital(hospital: HospitalResource, needs: PatientNeeds,
                   eta_minutes: float, triage_level: str) -> HospitalScore:
    """
    Score a hospital against this specific patient's needs.

    Each component (ICU, specialist, ETA, capacity, ventilator) is scored
    independently out of its weight allocation. Hard penalties (missing
    critical resources) push the total score below zero — these hospitals
    are filtered out.

    ETA uses exponential decay so extra minutes hurt more for critical patients.
    """
    w = SCORING_WEIGHTS[triage_level]
    total = 0.0
    reasons = []
    penalties = []

    # ── ICU Availability ────────────────────────────────────────────────────
    if needs.requires_icu:
        if hospital.icu_beds_free == 0:
            total -= 50          # Hard penalty — patient needs ICU, none available
            penalties.append("No ICU beds available")
        else:
            ratio = hospital.icu_beds_free / max(hospital.icu_beds_total, 1)
            icu_score = w["icu"] * ratio
            if hospital.icu_beds_free >= 3:
                icu_score = min(icu_score + 5, w["icu"])   # Bonus for buffer
            total += icu_score
            reasons.append(f"ICU available ({hospital.icu_beds_free} free)")
    else:
        total += w["icu"] * 0.6   # Patient doesn't need ICU — partial credit

    # ── Specialist Match ─────────────────────────────────────────────────────
    if needs.required_specialist:
        if needs.required_specialist in hospital.specialists_on_duty:
            total += w["specialist"]
            reasons.append(f"{needs.required_specialist.capitalize()} on duty")
        else:
            penalties.append(f"No {needs.required_specialist} specialist")
            # No score added — specialist not available
    else:
        total += w["specialist"] * 0.7   # No specific specialist needed

    # ── ETA (Exponential Decay) ──────────────────────────────────────────────
    # Exponential decay means each extra minute of travel costs more for
    # critical patients. Decay rate is 3x higher for CRITICAL vs STABLE.
    decay_rate = {"CRITICAL": 0.15, "SERIOUS": 0.10, "MODERATE": 0.07, "STABLE": 0.05}
    decay = decay_rate[triage_level]
    eta_score = w["eta"] * math.exp(-decay * eta_minutes)
    total += eta_score

    if eta_minutes <= 5:
        reasons.append(f"Very close — ETA {eta_minutes:.0f} min")
    elif eta_minutes <= 10:
        reasons.append(f"ETA {eta_minutes:.0f} min")
    elif eta_minutes > 20:
        penalties.append(f"Far away — ETA {eta_minutes:.0f} min")

    # ── Hospital Capacity / Stress ───────────────────────────────────────────
    capacity_score = w["capacity"] * (1.0 - hospital.stress_index / 100.0)
    if hospital.stress_index > 85:
        capacity_score -= 5
        penalties.append("Hospital at critical capacity")
    elif hospital.stress_index < 40:
        reasons.append("Hospital has good capacity")
    total += capacity_score

    # ── Ventilator ───────────────────────────────────────────────────────────
    if needs.requires_ventilator:
        if hospital.ventilators_free > 0:
            total += w["ventilator"]
            reasons.append(f"Ventilator available ({hospital.ventilators_free} free)")
        else:
            total -= 30   # Hard penalty — patient cannot breathe independently
            penalties.append("No ventilator available")
    else:
        total += w["ventilator"] * 0.5

    # ── Blood Bank Bonus ─────────────────────────────────────────────────────
    if needs.required_blood_type in hospital.blood_bank_stock:
        total += 5
        reasons.append(f"Blood type {needs.required_blood_type} in stock")

    # ── Incoming Ambulances Penalty ──────────────────────────────────────────
    # Resources may be claimed before this patient arrives
    if hospital.incoming_ambulances >= 2:
        total -= hospital.incoming_ambulances * 5
        penalties.append(f"{hospital.incoming_ambulances} ambulances already incoming")
    elif hospital.incoming_ambulances == 1:
        total -= 3

    return HospitalScore(
        hospital_id=hospital.hospital_id,
        total_score=round(max(-100.0, min(100.0, total)), 2),
        reasons=reasons,
        penalties=penalties,
        eta_minutes=eta_minutes,
    )


# ---------------------------------------------------------------------------
# SECTION 7 — STAGE 5: CONFLICT RESOLUTION
# ---------------------------------------------------------------------------

def resolve_conflict(ambulance_a: dict, ambulance_b: dict) -> dict:
    """
    Resolve the situation where two ambulances simultaneously need the
    same last ICU bed at the same hospital.

    Priority formula:
        Priority = (100 - triageScore) + (1 / etaMinutes) * 10

    - (100 - triageScore): Sicker patients (low score) get higher priority.
      Score 22 → base priority 78. Score 68 → base priority 32.
    - (1 / eta) * 10: ETA as tiebreaker. Closer ambulance gets a small boost.
      This prevents assigning a bed to a patient who can't reach in time.

    The WINNER gets the bed. The LOSER is re-scored and re-routed.
    """
    def priority(amb: dict) -> float:
        return (100 - amb["triage_score"]) + (1 / max(amb["eta_minutes"], 0.1)) * 10

    pa, pb = priority(ambulance_a), priority(ambulance_b)
    log.info(f"Conflict: Amb-A priority={pa:.2f} | Amb-B priority={pb:.2f}")

    if pa >= pb:
        winner, loser = ambulance_a, ambulance_b
        reason = f"Patient {ambulance_a['patient_id']} has higher severity"
    else:
        winner, loser = ambulance_b, ambulance_a
        reason = f"Patient {ambulance_b['patient_id']} has higher severity"

    log.info(f"Winner: {winner['patient_id']} | Loser re-routed: {loser['patient_id']}")
    return {"winner": winner, "loser": loser, "reason": reason}


# ---------------------------------------------------------------------------
# SECTION 8 — EMERGENCY FALLBACK
# ---------------------------------------------------------------------------

def emergency_fallback_dispatch(ambulance_location: Location, hospitals: list, route_map: dict) -> dict:
    """
    Last-resort dispatch when NO hospital meets minimum requirements.
    Triggered during mass casualty events or city-wide ICU shortages.
    Strategy: pick the closest hospital with any available capacity.
    """
    log.warning("EMERGENCY FALLBACK ACTIVATED — no hospital met requirements")

    candidates = [(h, route_map[h.hospital_id]) for h in hospitals
                  if h.icu_beds_free > 0 or h.er_doctors_on_duty > 0]

    if not candidates:
        log.critical("ALL hospitals at full capacity — dispatching to closest regardless")
        candidates = [(h, route_map[h.hospital_id]) for h in hospitals]

    candidates.sort(key=lambda x: x[1].eta_minutes)
    best, route = candidates[0]

    return {
        "selected_hospital": best,
        "route": route,
        "confidence_score": 10,
        "reasons": ["Fallback — closest available hospital"],
        "penalties": ["Emergency fallback — no hospital met full requirements"],
        "is_fallback": True,
    }


# ---------------------------------------------------------------------------
# SECTION 9 — MASTER DISPATCH FUNCTION
# ---------------------------------------------------------------------------

async def dispatch_optimal_ambulance(
    patient: PatientProfile,
    ambulance_location: Location,
    hospitals: list,
    active_dispatches: list = None
) -> dict:
    """
    Master dispatch function — the single entry point for the entire algorithm.
    Called by the HealthSaarthi Command Center when an SOS is triggered.

    Orchestrates all 6 stages and returns a complete DispatchResult including:
    - Best hospital with OSRM route + polyline for map rendering
    - Triage score and level
    - AI confidence score
    - Reasoning chips for the Command Center UI
    - Top 2 alternative hospitals
    """
    if active_dispatches is None:
        active_dispatches = []

    if not patient.vitals:
        raise ValueError("IoT patch vitals are required for dispatch")
    if not hospitals:
        raise ValueError("No hospitals available")

    log.info(f"Dispatch for patient {patient.patient_id} | {len(hospitals)} hospitals")

    # STAGE 1: Triage Score
    triage_score = compute_triage_score(patient.vitals, patient)
    triage_level = get_triage_level(triage_score)
    log.info(f"Triage: {triage_score:.1f} → {triage_level} | "
             f"HR:{patient.vitals.hr} SpO2:{patient.vitals.spo2}% BP:{patient.vitals.bp_sys}")

    # STAGE 2: Patient Needs
    needs = derive_patient_needs(patient, triage_score, patient.vitals)
    log.info(f"Needs: ICU={needs.requires_icu} Vent={needs.requires_ventilator} "
             f"Specialist={needs.required_specialist}")

    # STAGE 3: OSRM ETAs (all hospitals in parallel)
    route_map = await fetch_all_osrm_routes(ambulance_location, hospitals)

    # STAGE 4: Score every hospital
    scored = []
    for hospital in hospitals:
        if hospital.hospital_id not in route_map:
            continue
        route = route_map[hospital.hospital_id]
        hospital_score = score_hospital(hospital, needs, route.eta_minutes, triage_level)
        scored.append((hospital, hospital_score, route))

    # Filter out hospitals with hard penalties (unusable resources)
    viable = [(h, s, r) for h, s, r in scored if s.total_score > 0]
    viable.sort(key=lambda x: x[1].total_score, reverse=True)

    log.info(f"{len(viable)}/{len(scored)} hospitals viable after filtering")

    # STAGE 5: Emergency fallback if no viable hospital
    if not viable:
        fallback = emergency_fallback_dispatch(ambulance_location, hospitals, route_map)
        fallback.update({"triage_score": triage_score, "triage_level": triage_level, "alternatives": []})
        return fallback

    # STAGE 6: Build dispatch result
    best_hospital, best_score, best_route = viable[0]

    # Confidence = how much better is #1 vs #2 (wider gap = more confident)
    if len(viable) >= 2:
        gap = best_score.total_score - viable[1][1].total_score
        confidence = min(100, int(best_score.total_score * (1 + gap / 200)))
    else:
        confidence = min(100, int(best_score.total_score))

    alternatives = [
        {
            "hospital_id": h.hospital_id,
            "name": h.name,
            "score": s.total_score,
            "eta_minutes": r.eta_minutes,
            "gap_reason": s.penalties[0] if s.penalties else "Lower overall score",
        }
        for h, s, r in viable[1:3]
    ]

    log.info(f"SELECTED: {best_hospital.name} | Score:{best_score.total_score:.1f} "
             f"| Confidence:{confidence}% | ETA:{best_route.eta_minutes:.0f}min")

    return {
        "selected_hospital": best_hospital,
        "route": best_route,
        "triage_score": round(triage_score, 1),
        "triage_level": triage_level,
        "confidence_score": confidence,
        "reasons": best_score.reasons,
        "penalties": best_score.penalties,
        "alternatives": alternatives,
        "is_fallback": False,
        # Written to Firebase RT DB for bed reservation
        "dispatch_metadata": {
            "patient_id": patient.patient_id,
            "hospital_id": best_hospital.hospital_id,
            "requires_icu": needs.requires_icu,
            "requires_ventilator": needs.requires_ventilator,
            "required_specialist": needs.required_specialist,
            "eta_minutes": best_route.eta_minutes,
            "triage_score": round(triage_score, 1),
        }
    }


# ---------------------------------------------------------------------------
# SECTION 10 — DEMO / TEST RUNNER
# ---------------------------------------------------------------------------

async def run_demo():
    """
    Demo simulating a real cardiac emergency in Indore.
    Shows the complete algorithm flow with realistic hospital data.
    """
    print("\n" + "=" * 65)
    print("  HealthSaarthi — Dispatch Algorithm Demo")
    print("  Patient: Cardiac Emergency | MG Road, Indore")
    print("=" * 65)

    # Ashreyansh Sharma — cardiac emergency (matches health resume)
    patient = PatientProfile(
        patient_id="HS-2024-008847",
        age=20,
        blood_type="B+",
        conditions=["cardiac"],
        allergies=["penicillin"],
        medications=[],
        vitals=Vitals(hr=124, spo2=91, bp_sys=145, bp_dia=92, temp=37.2, motion="still"),
    )

    ambulance_location = Location(lat=22.7196, lng=75.8577)

    hospitals = [
        HospitalResource(
            hospital_id="H001", name="Indore Central Hospital",
            lat=22.7219, lng=75.8700,
            icu_beds_free=4, icu_beds_total=12, ventilators_free=3, o2_cylinders_free=8,
            blood_bank_stock=["A+", "B+", "O+", "AB+"],
            specialists_on_duty=["cardio", "neuro", "ortho"],
            er_doctors_on_duty=5, stress_index=35, incoming_ambulances=1,
        ),
        HospitalResource(
            hospital_id="H002", name="City General Hospital",
            lat=22.7089, lng=75.8825,
            icu_beds_free=2, icu_beds_total=10, ventilators_free=1, o2_cylinders_free=4,
            blood_bank_stock=["A+", "O+"],
            specialists_on_duty=["ortho", "pulmo"],   # No cardiologist
            er_doctors_on_duty=3, stress_index=60, incoming_ambulances=2,
        ),
        HospitalResource(
            hospital_id="H003", name="MG Hospital",
            lat=22.7145, lng=75.8600,
            icu_beds_free=0, icu_beds_total=8, ventilators_free=0, o2_cylinders_free=2,
            blood_bank_stock=["B+", "O+"],
            specialists_on_duty=["cardio"],
            er_doctors_on_duty=2, stress_index=92, incoming_ambulances=3,
        ),
        HospitalResource(
            hospital_id="H004", name="Apollo Indore",
            lat=22.7340, lng=75.8820,
            icu_beds_free=7, icu_beds_total=20, ventilators_free=5, o2_cylinders_free=12,
            blood_bank_stock=["A+","A-","B+","B-","O+","O-","AB+"],
            specialists_on_duty=["cardio", "neuro", "ortho", "pulmo", "endo"],
            er_doctors_on_duty=8, stress_index=28, incoming_ambulances=0,
        ),
        HospitalResource(
            hospital_id="H005", name="Bombay Hospital Indore",
            lat=22.7280, lng=75.8480,
            icu_beds_free=3, icu_beds_total=15, ventilators_free=2, o2_cylinders_free=6,
            blood_bank_stock=["A+", "B+", "O+"],
            specialists_on_duty=["cardio", "neuro"],
            er_doctors_on_duty=4, stress_index=45, incoming_ambulances=1,
        ),
    ]

    result = await dispatch_optimal_ambulance(patient, ambulance_location, hospitals)

    h = result["selected_hospital"]
    r = result["route"]
    print(f"\n  Selected Hospital : {h.name}")
    print(f"  Confidence Score  : {result['confidence_score']}/100")
    print(f"  Triage Level      : {result['triage_level']} ({result['triage_score']}/100)")
    print(f"  ETA               : {r.eta_minutes} min  |  Distance: {r.distance_km} km")
    print(f"  Route points      : {len(r.polyline)} coordinates (for Leaflet map)")
    print(f"\n  Reasons selected:")
    for reason in result["reasons"]:
        print(f"    +  {reason}")
    if result["penalties"]:
        print(f"\n  Noted penalties:")
        for p in result["penalties"]:
            print(f"    !  {p}")
    if result["alternatives"]:
        print(f"\n  Alternatives considered:")
        for alt in result["alternatives"]:
            print(f"    -  {alt['name']} | Score:{alt['score']:.1f} | ETA:{alt['eta_minutes']}min | Gap:{alt['gap_reason']}")
    print(f"\n{'=' * 65}\n")


if __name__ == "__main__":
    asyncio.run(run_demo())
