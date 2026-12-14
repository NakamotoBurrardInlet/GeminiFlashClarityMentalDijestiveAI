from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from scipy.signal import welch
from skyfield.api import Loader, load_constellation_map, position_of_radec, wgs84

DEFAULT_LOG_FILE = Path("telemetry.log")
DEFAULT_MCCOS_FILE = Path("telemetry.mccos")
DEFAULT_DB_FILE = Path("telemetry.db")
DEFAULT_ENV_FILE = Path(".env")

GEMINI_MODEL_DEFAULT = "gemini-2.5-flash"

CONSTELLATION_NAMES: Dict[str, str] = {
    "And": "Andromeda", "Ant": "Antlia", "Aps": "Apus", "Aqr": "Aquarius",
    "Aql": "Aquila", "Ara": "Ara", "Ari": "Aries", "Aur": "Auriga",
    "Boo": "Bootes", "Cae": "Caelum", "Cam": "Camelopardalis", "Cnc": "Cancer",
    "CVn": "Canes Venatici", "CMa": "Canis Major", "CMi": "Canis Minor",
    "Cap": "Capricornus", "Car": "Carina", "Cas": "Cassiopeia", "Cen": "Centaurus",
    "Cep": "Cepheus", "Cet": "Cetus", "Cha": "Chamaeleon", "Cir": "Circinus",
    "Col": "Columba", "Com": "Coma Berenices", "CrA": "Corona Australis",
    "CrB": "Corona Borealis", "Crv": "Corvus", "Crt": "Crater", "Cru": "Crux",
    "Cyg": "Cygnus", "Del": "Delphinus", "Dor": "Dorado", "Dra": "Draco",
    "Equ": "Equuleus", "Eri": "Eridanus", "For": "Fornax", "Gem": "Gemini",
    "Gru": "Grus", "Her": "Hercules", "Hor": "Horologium", "Hya": "Hydra",
    "Hyi": "Hydrus", "Ind": "Indus", "Lac": "Lacerta", "Leo": "Leo",
    "LMi": "Leo Minor", "Lep": "Lepus", "Lib": "Libra", "Lup": "Lupus",
    "Lyn": "Lynx", "Lyr": "Lyra", "Men": "Mensa", "Mic": "Microscopium",
    "Mon": "Monoceros", "Mus": "Musca", "Nor": "Norma", "Oct": "Octans",
    "Oph": "Ophiuchus", "Ori": "Orion", "Pav": "Pavo", "Peg": "Pegasus",
    "Per": "Perseus", "Phe": "Phoenix", "Pic": "Pictor", "Psc": "Pisces",
    "PsA": "Piscis Austrinus", "Pup": "Puppis", "Pyx": "Pyxis", "Ret": "Reticulum",
    "Sge": "Sagitta", "Sgr": "Sagittarius", "Sco": "Scorpius", "Scl": "Sculptor",
    "Sct": "Scutum", "Ser": "Serpens", "Sex": "Sextans", "Tau": "Taurus",
    "Tel": "Telescopium", "Tri": "Triangulum", "Tuc": "Tucana", "UMa": "Ursa Major",
    "UMi": "Ursa Minor", "Vel": "Vela", "Vir": "Virgo", "Vol": "Volans",
    "Vul": "Vulpecula",
}

logger = logging.getLogger("clarity_digestion_pipeline")


def mask_secret(secret: Optional[str]) -> str:
    if not secret:
        return "<none>"
    if len(secret) <= 10:
        return "***"
    return f"{secret[:6]}...{secret[-4:]}"


def load_dotenv_file(env_path: Path = DEFAULT_ENV_FILE, override_existing: bool = True) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if not key:
                continue
            loaded[key] = val
            if override_existing or key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.debug("Could not read %s: %s", env_path, exc)
    return loaded


def resolve_api_key(env_path: Path = DEFAULT_ENV_FILE) -> Tuple[Optional[str], str]:
    dotenv_vars = load_dotenv_file(env_path=env_path, override_existing=True)
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var_name, "").strip()
        if val:
            src = f".env:{var_name}" if var_name in dotenv_vars else f"env:{var_name}"
            return val, src
    return None, "none"


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)


class BandPowerReading(BaseModel):
    timestamp_utc: datetime
    channel: str
    theta_hz_4_7: float = Field(ge=0.0)
    alpha_hz_8_12: float = Field(ge=0.0)
    beta_hz_13_30: float = Field(ge=0.0)
    gamma_hz_31_45: float = Field(ge=0.0)
    alpha_beta_ratio: float = Field(ge=0.0)
    dominant_band: str


class SatellitePassState(BaseModel):
    timestamp_utc: datetime
    satellite_name: str
    altitude_deg: float
    azimuth_deg: float
    distance_km: float = Field(gt=0.0)
    range_rate_km_s: float = Field(default=0.0)
    constellation_code: str
    constellation_name: str
    above_horizon: bool

    @field_validator("azimuth_deg")
    @classmethod
    def normalize_azimuth(cls, value: float) -> float:
        return value % 360.0


class TransistorBehaviorStep(BaseModel):
    stage_index: int = Field(ge=0)
    gate_state: int = Field(ge=0, le=1)
    drive_current_ma: float = Field(ge=0.0)
    bias_voltage_v: float = Field(ge=0.0)
    behavior_focus: str
    broadcast_target: str


class BehaviorSequencingPlan(BaseModel):
    timestamp_utc: datetime
    model_used: str
    thinking_level: str
    mental_clarity_score: float = Field(ge=0.0, le=1.0)
    digestion_support_score: float = Field(ge=0.0, le=1.0)
    sky_broadcast_active: bool = True
    wifi_antenna_broadcast_active: bool = True
    transistor_sequence: List[TransistorBehaviorStep]
    guidance_summary: str
    processed_conclusion: str


class PipelineFrame(BaseModel):
    sequence_id: int = Field(ge=0)
    eeg_features: List[BandPowerReading]
    orbital_states: List[SatellitePassState]
    behavior_plan: Optional[BehaviorSequencingPlan] = None


class TransistorBehaviorSequencer:
    """Models a multi-stage transistor sequence adapting daily habits for mental clarity & digestion."""

    def __init__(self, num_stages: int = 4) -> None:
        self.num_stages = max(2, num_stages)
        self.state_vector = np.zeros(self.num_stages, dtype=np.int32)

    def step_sequence(
        self,
        seq_id: int,
        mean_alpha_beta: float,
        visible_sat_count: int,
        ai_clarity_hint: Optional[float] = None,
        ai_digestion_hint: Optional[float] = None,
    ) -> Tuple[List[TransistorBehaviorStep], float, float]:
        clarity_drive = (
            ai_clarity_hint
            if ai_clarity_hint is not None
            else min(1.0, max(0.0, mean_alpha_beta / 25.0))
        )
        digestion_drive = (
            ai_digestion_hint
            if ai_digestion_hint is not None
            else min(1.0, max(0.2, 1.0 - abs(mean_alpha_beta - 12.0) / 30.0))
        )

        stage_specs = [
            ("Calm Posture & Unhurried Meals", "wifi-ground-antenna"),
            ("Focused Clarity & Steady Hydration", "sky-mne-telemetry"),
            ("Parasympathetic Digestion & Slow Breathing", "wifi-ground-antenna"),
            ("Evening Reset & Restorative Routine", "sky-mne-telemetry"),
        ]

        steps: List[TransistorBehaviorStep] = []
        for idx in range(self.num_stages):
            phase_val = (seq_id + idx + visible_sat_count) % 2
            threshold = 0.45 if idx % 2 == 0 else 0.50
            signal_metric = clarity_drive if idx in (1, 3) else digestion_drive
            gate = 1 if (signal_metric >= threshold and phase_val == 1) else (1 if signal_metric > 0.72 else 0)
            self.state_vector[idx] = gate

            bias_v = round(1.1 + 0.35 * gate + 0.25 * signal_metric, 3)
            current_ma = round(2.5 + 4.5 * gate * signal_metric, 3)
            label, target = stage_specs[idx % len(stage_specs)]

            steps.append(
                TransistorBehaviorStep(
                    stage_index=idx,
                    gate_state=int(gate),
                    drive_current_ma=current_ma,
                    bias_voltage_v=bias_v,
                    behavior_focus=label,
                    broadcast_target=target,
                )
            )

        active_gates = float(np.mean(self.state_vector))
        clarity_score = round(min(1.0, max(0.0, 0.55 * clarity_drive + 0.45 * active_gates)), 3)
        digestion_score = round(
            min(1.0, max(0.0, 0.60 * digestion_drive + 0.40 * (1.0 - 0.5 * active_gates))), 3
        )
        return steps, clarity_score, digestion_score


class EEGFeatureExtractor:
    def __init__(self, sfreq: float = 250.0, ch_names: Optional[List[str]] = None) -> None:
        self.sfreq = sfreq
        self.ch_names = ch_names or ["Fp1", "Fp2", "C3", "C4", "Oz"]
        self.info = mne.create_info(ch_names=self.ch_names, sfreq=self.sfreq, ch_types="eeg")

    def build_synthetic_raw(self, duration_sec: float = 4.0, seed: int = 100) -> mne.io.RawArray:
        rng = np.random.default_rng(seed)
        n_samples = int(self.sfreq * duration_sec)
        t = np.arange(n_samples) / self.sfreq

        theta = (3.5e-6 + 1.0e-6 * np.sin(seed * 0.15)) * np.sin(2.0 * np.pi * 6.0 * t)
        alpha = (11.0e-6 + 4.0e-6 * np.sin(seed * 0.25)) * np.sin(2.0 * np.pi * 10.0 * t)
        beta = (4.5e-6 + 1.5e-6 * np.cos(seed * 0.20)) * np.sin(2.0 * np.pi * 20.0 * t)
        gamma = (1.8e-6 + 0.6e-6 * np.cos(seed * 0.35)) * np.sin(2.0 * np.pi * 38.0 * t)
        noise = rng.normal(0.0, 3.5e-6, size=(len(self.ch_names), n_samples))

        raw = mne.io.RawArray(noise + (theta + alpha + beta + gamma)[None, :], self.info, verbose="ERROR")
        raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")
        return raw

    @staticmethod
    def _band_mean(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
        mask = (freqs >= low) & (freqs <= high)
        return float(np.mean(psd[mask])) if np.any(mask) else 0.0

    def extract_band_powers(self, raw: mne.io.RawArray) -> List[BandPowerReading]:
        data = raw.get_data()
        now = datetime.now(timezone.utc)
        readings: List[BandPowerReading] = []
        nperseg = min(int(self.sfreq * 2), data.shape[1])

        for idx, ch in enumerate(raw.ch_names):
            freqs, psd = welch(data[idx], fs=self.sfreq, nperseg=nperseg)
            th = self._band_mean(freqs, psd, 4.0, 7.0)
            al = self._band_mean(freqs, psd, 8.0, 12.0)
            be = self._band_mean(freqs, psd, 13.0, 30.0)
            ga = self._band_mean(freqs, psd, 31.0, 45.0)
            ratio = al / be if be > 0.0 else 0.0
            dom = max(
                {
                    "theta (4-7 Hz)": th,
                    "alpha (8-12 Hz)": al,
                    "beta (13-30 Hz)": be,
                    "gamma (31-45 Hz)": ga,
                }.items(),
                key=lambda kv: kv[1],
            )[0]
            readings.append(
                BandPowerReading(
                    timestamp_utc=now,
                    channel=ch,
                    theta_hz_4_7=th,
                    alpha_hz_8_12=al,
                    beta_hz_13_30=be,
                    gamma_hz_31_45=ga,
                    alpha_beta_ratio=ratio,
                    dominant_band=dom,
                )
            )
        return readings


class OrbitalTracker:
    def __init__(
        self,
        lat_deg: float = 49.2827,
        lon_deg: float = -123.1207,
        elevation_m: float = 50.0,
        sat_limit: int = 5,
        data_dir: str = "./skyfield_data",
    ) -> None:
        self.sat_limit = max(1, sat_limit)
        self.loader = Loader(data_dir)
        self.ts = self.loader.timescale()
        self.observer = wgs84.latlon(lat_deg, lon_deg, elevation_m=elevation_m)
        self.constellation_map = load_constellation_map()
        self.satellites = self._load_stations()

    def _load_stations(self) -> List:
        url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
        try:
            sats = self.loader.tle_file(url, filename="stations.tle", reload=False)
            return sats[: self.sat_limit]
        except Exception as exc:
            logger.warning("TLE fetch fallback (%s); continuing without live TLEs.", exc)
            return []

    def poll_orbital_states(self) -> List[SatellitePassState]:
        t_now = self.ts.now()
        t_next = self.ts.tt_jd(t_now.tt + 1.0 / 86400.0)
        dt_utc = datetime.now(timezone.utc)
        states: List[SatellitePassState] = []

        for sat in self.satellites:
            topo = (sat - self.observer).at(t_now)
            alt, az, dist = topo.altaz()
            ra, dec, _ = topo.radec()
            dist_next = float((sat - self.observer).at(t_next).altaz()[2].km)
            dist_now = float(dist.km)
            code = str(
                self.constellation_map(position_of_radec(ra_hours=ra.hours, dec_degrees=dec.degrees))
            )
            alt_deg = float(alt.degrees)

            states.append(
                SatellitePassState(
                    timestamp_utc=dt_utc,
                    satellite_name=sat.name,
                    altitude_deg=alt_deg,
                    azimuth_deg=float(az.degrees),
                    distance_km=dist_now,
                    range_rate_km_s=dist_next - dist_now,
                    constellation_code=code,
                    constellation_name=CONSTELLATION_NAMES.get(code, code),
                    above_horizon=alt_deg > 0.0,
                )
            )
        return states


class GeminiClarityDigestionEngine:
    """Uses gemini-2.5-flash to guide mental clarity, good digestion, and transistor behavior steps."""

    def __init__(
        self,
        model: str = GEMINI_MODEL_DEFAULT,
        thinking_level: str = "MEDIUM",
        env_path: Path = DEFAULT_ENV_FILE,
    ) -> None:
        self.api_key, self.key_source = resolve_api_key(env_path=env_path)
        self.model = model or GEMINI_MODEL_DEFAULT
        self.thinking_level = thinking_level.upper()
        self.sequencer = TransistorBehaviorSequencer(num_stages=4)
        self.client: Optional[genai.Client] = (
            genai.Client(api_key=self.api_key, http_options=types.HttpOptions(api_version="v1beta"))
            if self.api_key
            else None
        )
        self._blocked_until: float = 0.0
        self._backoff_sec: float = 20.0

    def _thinking_config(self) -> types.ThinkingConfig:
        budgets = {"LOW": 512, "MEDIUM": 2048, "HIGH": 8192, "XHIGH": 16384}
        if "2.5" in self.model:
            return types.ThinkingConfig(
                include_thoughts=True, thinking_budget=budgets.get(self.thinking_level, 2048)
            )
        return types.ThinkingConfig(include_thoughts=True, thinking_level=self.thinking_level)

    @staticmethod
    def _split_response(response: types.GenerateContentResponse) -> Tuple[str, str]:
        thoughts: List[str] = []
        answers: List[str] = []
        for cand in response.candidates or []:
            if not cand.content or not cand.content.parts:
                continue
            for part in cand.content.parts:
                txt = getattr(part, "text", None)
                if not txt:
                    continue
                if getattr(part, "thought", False):
                    thoughts.append(txt.strip())
                else:
                    answers.append(txt.strip())
        return "\n".join(thoughts).strip(), "\n".join(answers).strip()

    def _call_gemini_sync(self, payload: dict) -> BehaviorSequencingPlan:
        now = datetime.now(timezone.utc)
        mean_ratio = float(np.mean([e["ratio"] for e in payload["eeg"]])) if payload["eeg"] else 1.0
        visible_sats = sum(1 for s in payload["satellites"] if s["up"])

        prompt = (
            "You are a practical daily-routine coach using gemini-2.5-flash to support mental clarity and "
            "comfortable digestion alongside sky/MNE and Wi-Fi antenna telemetry. Return ONLY valid JSON:\n"
            '{"mental_clarity_score": 0.8, "digestion_support_score": 0.8, '
            '"recommended_habit": "string", "conclusion": "concise practical guidance for mental clarity and digestion"}\n'
            f"Telemetry:\n{json.dumps(payload)}"
        )

        ai_clarity_hint: Optional[float] = None
        ai_digestion_hint: Optional[float] = None
        thought_summary = ""
        conclusion_text = ""

        if self.client and time.monotonic() >= self._blocked_until:
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                        thinking_config=self._thinking_config(),
                    ),
                )
                self._backoff_sec = 20.0
                thought_summary, raw_ans = self._split_response(resp)
                parsed = json.loads(raw_ans) if raw_ans else {}
                ai_clarity_hint = max(0.0, min(1.0, float(parsed.get("mental_clarity_score", 0.75))))
                ai_digestion_hint = max(0.0, min(1.0, float(parsed.get("digestion_support_score", 0.75))))
                conclusion_text = str(
                    parsed.get("conclusion", raw_ans or "Mental clarity and digestion sequence updated.")
                )
            except genai_errors.ClientError as exc:
                code = getattr(exc, "code", None)
                if code in (403, 404):
                    self._blocked_until = time.monotonic() + self._backoff_sec
                    self._backoff_sec = min(240.0, self._backoff_sec * 2.0)
                conclusion_text = (
                    f"Gemini fallback active ({code or 'ClientError'}): "
                    "pacing calm focus and comfortable digestion locally."
                )
            except Exception as exc:
                conclusion_text = (
                    f"Gemini fallback active ({exc}): "
                    "pacing calm focus and comfortable digestion locally."
                )
        else:
            conclusion_text = (
                "Local clarity & digestion transistor sequence active (key missing or in cooldown)."
            )

        steps, clarity_score, digestion_score = self.sequencer.step_sequence(
            seq_id=int(payload["sequence_id"]),
            mean_alpha_beta=mean_ratio,
            visible_sat_count=visible_sats,
            ai_clarity_hint=ai_clarity_hint,
            ai_digestion_hint=ai_digestion_hint,
        )

        return BehaviorSequencingPlan(
            timestamp_utc=now,
            model_used=self.model,
            thinking_level=self.thinking_level,
            mental_clarity_score=clarity_score,
            digestion_support_score=digestion_score,
            sky_broadcast_active=True,
            wifi_antenna_broadcast_active=True,
            transistor_sequence=steps,
            guidance_summary=thought_summary or f"Alpha/Beta={mean_ratio:.2f}; visible_sats={visible_sats}.",
            processed_conclusion=conclusion_text,
        )

    async def evaluate_frame(self, frame: PipelineFrame) -> BehaviorSequencingPlan:
        payload = {
            "sequence_id": frame.sequence_id,
            "eeg": [
                {"ch": r.channel, "ratio": round(r.alpha_beta_ratio, 3), "dom": r.dominant_band}
                for r in frame.eeg_features
            ],
            "satellites": [
                {"name": s.satellite_name, "up": s.above_horizon, "alt": round(s.altitude_deg, 2)}
                for s in frame.orbital_states
            ],
        }
        return await asyncio.to_thread(self._call_gemini_sync, payload)


class TelemetryStore:
    def __init__(self, mccos_path: Path, db_path: Path) -> None:
        self.mccos_path = mccos_path
        self.db_path = db_path
        self.mccos_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clarity_digestion_frames (
                    sequence_id INTEGER PRIMARY KEY,
                    recorded_at_utc TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    mental_clarity_score REAL NOT NULL,
                    digestion_support_score REAL NOT NULL,
                    conclusion TEXT NOT NULL
                )
                """
            )

    def next_seq_id(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(sequence_id), -1) + 1 FROM clarity_digestion_frames"
        ).fetchone()
        return int(row[0]) if row else 0

    def write_frame(self, frame: PipelineFrame) -> None:
        plan = frame.behavior_plan
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO clarity_digestion_frames (
                    sequence_id, recorded_at_utc, model_used,
                    mental_clarity_score, digestion_support_score, conclusion
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.sequence_id,
                    datetime.now(timezone.utc).isoformat(),
                    plan.model_used if plan else GEMINI_MODEL_DEFAULT,
                    plan.mental_clarity_score if plan else 0.0,
                    plan.digestion_support_score if plan else 0.0,
                    plan.processed_conclusion if plan else "",
                ),
            )
        with self.mccos_path.open("a", encoding="utf-8") as fh:
            fh.write(frame.model_dump_json() + "\n")

    def close(self) -> None:
        self.conn.close()


def log_frame_terminal(frame: PipelineFrame) -> None:
    plan = frame.behavior_plan
    logger.info(
        "=== Frame #%d | MNE channels=%d | Satellites=%d ===",
        frame.sequence_id,
        len(frame.eeg_features),
        len(frame.orbital_states),
    )
    for r in frame.eeg_features:
        logger.info("  [MNE] %-4s | a/b=%.2f | dominant=%s", r.channel, r.alpha_beta_ratio, r.dominant_band)
    for s in frame.orbital_states:
        logger.info(
            "  [SKY] %-18s | %s | alt=%.2f deg | const=%s",
            s.satellite_name,
            "UP" if s.above_horizon else "DOWN",
            s.altitude_deg,
            s.constellation_code,
        )
    if plan:
        gates = "".join(str(st.gate_state) for st in plan.transistor_sequence)
        logger.info(
            "  [AI:%s] clarity=%.2f | digestion=%.2f | gates=[%s] | sky=%s | wifi=%s",
            plan.model_used,
            plan.mental_clarity_score,
            plan.digestion_support_score,
            gates,
            plan.sky_broadcast_active,
            plan.wifi_antenna_broadcast_active,
        )
        for st in plan.transistor_sequence:
            logger.info(
                "    -> T%d gate=%d V=%.2fV I=%.2fmA | %s (%s)",
                st.stage_index,
                st.gate_state,
                st.bias_voltage_v,
                st.drive_current_ma,
                st.behavior_focus,
                st.broadcast_target,
            )
        logger.info("  [GUIDANCE] %s", plan.processed_conclusion)


async def run_loop(
    interval_sec: float = 1.0,
    lat_deg: float = 49.2827,
    lon_deg: float = -123.1207,
    elevation_m: float = 50.0,
    sat_limit: int = 5,
    model: str = GEMINI_MODEL_DEFAULT,
    thinking_level: str = "MEDIUM",
    env_file: Path = DEFAULT_ENV_FILE,
    log_file: Path = DEFAULT_LOG_FILE,
    mccos_file: Path = DEFAULT_MCCOS_FILE,
    db_file: Path = DEFAULT_DB_FILE,
) -> None:
    configure_logging(log_file)
    engine = GeminiClarityDigestionEngine(model=model, thinking_level=thinking_level, env_path=env_file)
    eeg = EEGFeatureExtractor()
    orbital = OrbitalTracker(lat_deg=lat_deg, lon_deg=lon_deg, elevation_m=elevation_m, sat_limit=sat_limit)
    store = TelemetryStore(mccos_path=mccos_file, db_path=db_file)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, ValueError):
            pass

    seq_id = store.next_seq_id()
    logger.info(
        "Starting clarity & digestion loop (model=%s, key=%s, src=%s, seq_id=%d)",
        model,
        mask_secret(engine.api_key),
        engine.key_source,
        seq_id,
    )

    try:
        while not stop_event.is_set():
            raw = eeg.build_synthetic_raw(seed=100 + seq_id)
            readings = eeg.extract_band_powers(raw)
            states = orbital.poll_orbital_states()
            frame = PipelineFrame(sequence_id=seq_id, eeg_features=readings, orbital_states=states)
            frame.behavior_plan = await engine.evaluate_frame(frame)
            log_frame_terminal(frame)
            await asyncio.to_thread(store.write_frame, frame)
            seq_id += 1
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            except asyncio.TimeoutError:
                pass
    finally:
        store.close()


if __name__ == "__main__":
    load_dotenv_file(DEFAULT_ENV_FILE, override_existing=True)
    env_interval = float(os.getenv("TELEMETRY_INTERVAL_SEC", "1.0"))
    env_lat = float(os.getenv("OBSERVER_LAT_DEG", "49.2827"))
    env_lon = float(os.getenv("OBSERVER_LON_DEG", "-123.1207"))
    env_elev = float(os.getenv("OBSERVER_ELEVATION_M", "50.0"))
    env_sat = int(os.getenv("SAT_LIMIT", "5"))
    env_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL_DEFAULT)
    env_thinking = os.getenv("THINKING_LEVEL", "MEDIUM")
    try:
        asyncio.run(
            run_loop(
                interval_sec=env_interval,
                lat_deg=env_lat,
                lon_deg=env_lon,
                elevation_m=env_elev,
                sat_limit=env_sat,
                model=env_model,
                thinking_level=env_thinking,
            )
        )
    except KeyboardInterrupt:
        pass
