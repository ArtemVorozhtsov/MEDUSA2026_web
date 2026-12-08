"""Pipeline steps 2-7 as (nearly) pure functions over session state.

Mirrors ``research/formula_analysis_examples/entry.ipynb`` (cells 2-23):

2. deisotoping           -> per-point ion labels + per-ion charges
3. element classification-> per-ion probabilities over all 119 elements
                           (classes masked during training are NaN-masked at
                           inference — see trained_mask)
4. knee detection        -> threshold for any element
5. highlight             -> per-point probability array for the threshold layer
6. formula determination -> ranked candidate formulas for a selected ion
7. compare               -> Plotly figure: experimental window vs theoretical pattern

Every per-ion call is wrapped in try/except (the core has a known latent bug:
``RealIsotopicDistribution.get_representation`` raises ``ValueError: max() arg is
an empty sequence`` for ions with empty ``peak_indices``); a failing ion is
skipped with a logged warning and the session continues.

Results are cached in the session state keyed by a hash of the parameters:
re-running a step with unchanged parameters returns the cached result instantly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from joblib import Parallel, delayed
from plotly import graph_objects as go
from plotly.subplots import make_subplots

from mass_automation.deisotoping.process import MlDeisotoper
from mass_automation.formula import ELECTRON_MASS, Formula, RealIsotopicDistribution
from mass_automation.formula.check_formula import check_presence, del_isotopologues
from mass_automation.formula.determination import formula_generator_parallel, formula_generator_with_groups_parallel
from mass_automation.utils import ELEMENT_DICT

from ..errors import PipelineError
from ..state import Session
from .downsample import COMPARE_HARD_MAX_PTS, clamp_max_pts, uniform_window, window_slice

logger = logging.getLogger("medusa_web.pipeline")

# The transformer checkpoint was trained with output_dim = 119 (= Element.n_elements).
# Note: ELEMENT_DICT contains 118 element names; the model has one extra class.
# Column c of ion_probs corresponds to atomic number c + 1.
# Classes masked during training (absent from the training set) are masked again
# at inference: their untrained outputs are noise, not chemistry (trained_mask).
N_ELEMENTS = 119


def trained_mask(transformer) -> Optional[np.ndarray]:
    """Boolean array (N_ELEMENTS,) — True for classes present in the training set.

    Source of truth: the model's ``mask`` buffer (registered by ``TransformerModel``
    and persisted in the checkpoint; the training loss zeroes masked classes, so
    after ``load_from_checkpoint`` the buffer carries the exact training-time mask).
    Returns None when the model exposes no usable mask — callers then keep the
    unmasked behaviour. Same convention as MEDUSA-MCP (engine/elements.py).
    """
    m = getattr(transformer, "mask", None)
    if m is None:
        return None
    try:
        if hasattr(m, "detach"):          # torch.Tensor
            arr = m.detach().cpu().numpy().astype(bool)
        else:
            arr = np.asarray(m).astype(bool)
    except Exception:  # noqa: BLE001
        logger.warning("unreadable transformer mask buffer — inference masking disabled")
        return None
    if arr.shape != (N_ELEMENTS,):
        logger.warning("transformer mask has shape %s (expected %s) — inference "
                       "masking disabled", arr.shape, (N_ELEMENTS,))
        return None
    return arr


def require_loaded(session: Session) -> None:
    """Guard: heavy steps need a fully loaded session (for .d uploads: converted)."""
    if session.status != "ready" or session.masses is None:
        if session.status == "converting":
            raise PipelineError("spectrum is still being converted from .d; wait and retry", 400)
        raise PipelineError("spectrum is not loaded yet", 400)


def _charge_sign(session: Session) -> int:
    """Sign of the ion charge for mass-based steps (6: target mass, 7: compare)."""
    return -1 if session.polarity == "negative" else 1


# ---------------------------------------------------------------------- #
# Parameters (defaults = entry.ipynb values)
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeisotopeParams:
    algorithm: str = "adaptive"
    z_max: int = 3
    min_distance: float = 0.01
    threshold: float = 0.2
    delta: float = 0.01
    n1: float = 2.0
    n2: float = 7.0


@dataclass(frozen=True)
class ElementsParams:
    element: str = "Ir"


@dataclass(frozen=True)
class ThresholdParams:
    element: str = "Ir"
    source: str = "auto"  # auto (knee) | manual
    manual_value: Optional[float] = None


MAX_FORMULA_WORKERS = 16  # hard cap on parallel processes for the formula step


@dataclass(frozen=True)
class FormulaParams:
    ion_id: int
    elements: Dict[str, Tuple[int, int]]  # e.g. {"C": (0, 90), "Ir": (1, 1)}
    mass_threshold_ppm: float = 4.0
    num_workers: int = 1
    max_chunk_size: int = 10_000
    groups: Optional[Dict[str, Tuple[int, int]]] = None  # e.g. {"PF6": (0, 2)}


FORMULA_PRESETS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "ir_system": {  # entry.ipynb preset
        "C": (0, 90), "H": (0, 90), "N": (0, 10), "O": (0, 10), "I": (0, 2), "Ir": (1, 1),
    },
    "pubchem10": {  # data/pubchem_formulas filtered_by_limits_10000
        "C": (0, 67), "H": (0, 97), "N": (0, 10), "O": (0, 17), "Cl": (0, 3),
        "I": (0, 1), "Br": (0, 2), "F": (0, 6), "S": (0, 3), "P": (0, 1),
    },
    "empty": {  # light CHNO default
        "C": (0, 60), "H": (0, 120), "N": (0, 10), "O": (0, 10),
    },
}


_PARAM_CACHE_CAP = 16  # max cached parameter sets per session (FIFO eviction, review W3)


def _cache_put(cache: Dict[str, Any], key: str, value: Any, cap: int = _PARAM_CACHE_CAP) -> None:
    cache[key] = value
    while len(cache) > cap:
        cache.pop(next(iter(cache)))


def params_hash(params: Any) -> str:
    payload = json.dumps(asdict(params), sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()


def element_atomic_number(symbol: str) -> int:
    """1-based atomic number for a symbol like 'Ir'; raises PipelineError(400)."""
    for number, name in ELEMENT_DICT.items():
        if name == symbol:
            return number
    raise PipelineError(f"unknown element symbol {symbol!r}", 400)


def element_symbols() -> List[str]:
    return [name for _, name in sorted(ELEMENT_DICT.items())]


# ---------------------------------------------------------------------- #
# Local copies of notebook helpers (no import-path coupling to research/)
# ---------------------------------------------------------------------- #
def find_knee_threshold_numpy(probs: np.ndarray) -> Tuple[float, int]:
    """Knee point = point farthest from the chord (0, max) -> (N, min)."""
    probs = np.asarray(probs).flatten()
    n = len(probs)
    if n < 3:
        return float(probs.min()), n - 1

    y = np.sort(probs)[::-1]
    x = np.arange(n)

    x_norm = x / (n - 1)
    y_min, y_max = y.min(), y.max()
    y_norm = (y - y_min) / (y_max - y_min + 1e-8)

    dx = x_norm[-1] - x_norm[0]
    dy = y_norm[-1] - y_norm[0]
    m = dy / (dx + 1e-8)
    c = y_norm[0] - m * x_norm[0]

    distances = np.abs(y_norm - (m * x_norm + c)) / np.sqrt(m**2 + 1)
    knee_idx = int(np.argmax(distances))
    return float(y[knee_idx]), knee_idx


def center_representation(representation: np.ndarray, representation_mass: float, charge_mean: float) -> np.ndarray:
    """Center an isotopic distribution representation around its maximum."""
    center = int(np.argmax(representation[40:60])) - 50 + 40
    centered = representation.copy()
    med = float(np.median(centered))

    centered[:20] = med
    centered[-20:] = med

    if center < 0:
        centered = np.concatenate([np.full(-center, med), centered[:center] if center != 0 else centered])
    else:
        centered = np.concatenate([centered[center:], np.full(center, med)])

    centered = centered - med
    centered[-1] = representation_mass / 1000 * charge_mean
    return centered


# ---------------------------------------------------------------------- #
# Step 2: deisotoping
# ---------------------------------------------------------------------- #
_ADAPTIVE_BLOCK_WIDTH = 15.0  # core default (find_spec_peaks, b70448d)
_ADAPTIVE_MIN_BLOCKS = 12     # core fits a degree-10 polynomial: needs >= 11 blocks


def _adaptive_block_width(mz_min: float, mz_max: float) -> Optional[float]:
    """Span-adjusted block_width for the core's per-spectrum adaptive envelope.

    ``adaptive_baseline`` splits the m/z range into ``block_width``-Da blocks and
    fits a degree-10 polynomial to the per-block quantiles. For a range narrower
    than one core block the fit degenerates (polyfit scale collapses to 0 and
    SVD fails to converge); fewer than degree+1 blocks make it rank-deficient.
    Shrink block_width for narrow spectra so at least ``_ADAPTIVE_MIN_BLOCKS``
    full-rank blocks remain; wide spectra keep the core default.
    """
    span = mz_max - mz_min
    if span <= 0:
        return None
    return min(_ADAPTIVE_BLOCK_WIDTH, span / _ADAPTIVE_MIN_BLOCKS)


def deisotope(store, session_id: str, params: DeisotopeParams, deisotoper: MlDeisotoper) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if not session.is_loaded():
        raise PipelineError("spectrum not loaded", 409)
    key = params_hash(params)

    with session.lock:
        t0 = time.time()
        try:
            block_width = _adaptive_block_width(session.mz_min, session.mz_max)
            call_kwargs: Dict[str, Any] = dict(
                spectrum=session.spectrum,
                algorithm=params.algorithm,
                z_max=params.z_max,
                min_distance=params.min_distance,
                threshold=params.threshold,
                delta=params.delta,
                n1=params.n1,
                n2=params.n2,
            )
            if block_width is not None:
                call_kwargs["block_width"] = block_width
            labels, charge_states = deisotoper(**call_kwargs)
        except Exception as exc:  # noqa: BLE001 - core peak-finding chokes on some spectra
            session.log("warning", f"deisotoping failed: {exc}")
            raise PipelineError(f"deisotoping failed: {exc}", 400)
        elapsed = time.time() - t0

        n_ions = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
        masses = session.masses
        ints = session.ints
        ions: List[Dict[str, Any]] = []
        ion_charge = np.zeros(n_ions, dtype=np.float64)
        for i in range(n_ions):
            idx = np.where(labels == i)[0]
            base = idx[int(np.argmax(ints[idx]))]
            # charge rule as in the core (FeatureLogger.get_distribution_statistics):
            # the first unique charge over the distribution's points
            uniq_charges = np.unique(charge_states[idx])
            ion_charge[i] = float(uniq_charges[0]) if uniq_charges.size else 0.0
            ions.append({
                "ion_id": i,
                "mz": float(masses[base]),
                "charge": float(ion_charge[i]),
                "n_peaks": int(idx.size),
                "mz_min": float(masses[idx[0]]),
                "mz_max": float(masses[idx[-1]]),
            })

        result = {
            "params_hash": key,
            "n_ions": n_ions,
            "elapsed_s": round(elapsed, 3),
            "ions": ions,
        }
        session.ion_id = labels.astype(np.int32)
        session.ion_info = ions
        session.ion_charge = ion_charge
        session.last_deisotope_hash = key
        session.log("info", f"deisotoping: {n_ions} ions in {elapsed:.2f}s "
                            f"(algorithm={params.algorithm}, z_max={params.z_max})")
        return dict(result)


# ---------------------------------------------------------------------- #
# Step 3: element classification
# ---------------------------------------------------------------------- #
def classify_elements(store, session_id: str, params: ElementsParams, transformer) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if session.ion_id is None:
        raise PipelineError("run deisotoping (step 2) first", 400)
    atomic = element_atomic_number(params.element)
    mask = trained_mask(transformer)
    if mask is not None and not mask[atomic - 1]:
        raise PipelineError(
            f"element {params.element} (Z={atomic}) is masked at inference — it was "
            "absent from the training set, so the model cannot classify it; choose "
            "another element", 400)
    key = params_hash(params)

    with session.lock:
        cached = session.elements_cache.get(key)
        if cached is not None and cached.get("for_deiso") == session.last_deisotope_hash:
            out = dict(cached)
            out["reused"] = True
            return out

        # Full classification is element-independent: reuse it if the current
        # ion_probs was computed for the current deisotoping result.
        if session.ion_probs is None or session.ion_probs_for_deiso != session.last_deisotope_hash:
            t0 = time.time()
            session.ion_probs, skipped = _classify_all_ions(session, transformer)
            session.ion_probs_for_deiso = session.last_deisotope_hash
            session.log("info", f"element classification: {int(np.isfinite(session.ion_probs).any(axis=1).sum())} ions "
                                f"in {time.time() - t0:.2f}s"
                                + (f", {len(skipped)} skipped" if skipped else ""))
        else:
            skipped = []

        prob_col = session.ion_probs[:, atomic - 1]
        rows = []
        for ion in session.ion_info:
            i = ion["ion_id"]
            p = float(prob_col[i]) if np.isfinite(prob_col[i]) else None
            rows.append({
                "ion_id": i,
                "mz": ion["mz"],
                "charge": ion["charge"],
                "n_peaks": ion["n_peaks"],
                "prob": p,
            })
        rows.sort(key=lambda r: (r["prob"] is None, -(r["prob"] or 0.0)))

        result = {
            "params_hash": key,
            "element": params.element,
            "rows": rows,
            "skipped": skipped,
            "for_deiso": session.last_deisotope_hash,
        }
        _cache_put(session.elements_cache, key, result)
        session.elements_element = params.element
        out = dict(result)
        out["reused"] = False
        return out


def _classify_all_ions(session: Session, transformer) -> Tuple[np.ndarray, List[int]]:
    """Per-ion transformer forward pass; every ion is guarded by try/except."""
    n_ions = len(session.ion_info)
    ion_probs = np.full((n_ions, N_ELEMENTS), np.nan, dtype=np.float64)
    skipped: List[int] = []
    if n_ions == 0:
        return ion_probs, skipped

    def _finalize():
        # Mask training-absent classes (untrained output columns -> noise tail:
        # actinides/superactinides at p~0.6-0.8 polluting top-k views and the knee
        # geometry). NaN keeps every downstream consumer (element view, knee,
        # threshold) automatically clean.
        trained = trained_mask(transformer)
        if trained is not None:
            ion_probs[:, ~trained] = np.nan
        session.trained_mask = trained
        return ion_probs, skipped

    spectrum = session.spectrum
    seqs: List[Tuple[int, np.ndarray]] = []
    for i, ion in enumerate(session.ion_info):
        idx = np.where(session.ion_id == i)[0]
        if idx.size == 0:
            skipped.append(i)
            session.log("warning", f"ion {i}: no peaks, skipped")
            continue
        try:
            ri = RealIsotopicDistribution(spectrum, idx.tolist())
            representations, representation_masses = zip(*ri.get_representation(
                f=np.mean, mode="middle", length=101
            ))
            charge_mean = float(session.ion_charge[i])
            centered = [
                center_representation(repr_, mass, charge_mean)
                for repr_, mass in zip(representations, representation_masses)
            ]
            if not centered:
                skipped.append(i)
                session.log("warning", f"ion {i}: empty representation, skipped")
                continue
            max_val = max(item.max() for item in centered)
            if not np.isfinite(max_val) or max_val <= 0:
                skipped.append(i)
                session.log("warning", f"ion {i}: degenerate representation, skipped")
                continue
            seq = np.stack([item / max_val for item in centered]).astype(np.float32)
            seqs.append((i, seq))
        except Exception as exc:  # noqa: BLE001 - mandatory per-ion guard (empty peak_indices bug)
            logger.warning("ion %s skipped during element classification: %s", i, exc)
            session.log("warning", f"ion {i} skipped (element classification): {exc}")
            skipped.append(i)

    if not seqs:
        return _finalize()

    max_len = max(seq.shape[0] for _, seq in seqs)
    batch = np.zeros((len(seqs), max_len, 100), dtype=np.float32)
    padding_mask = np.zeros((len(seqs), max_len), dtype=bool)
    for row, (_, seq) in enumerate(seqs):
        length = seq.shape[0]
        batch[row, :length] = seq
        padding_mask[row, length:] = True

    src = torch.from_numpy(batch)
    mask = torch.from_numpy(padding_mask)
    try:
        with torch.no_grad():
            logits = transformer(src, src_key_padding_mask=mask)
        probs = torch.sigmoid(logits).cpu().numpy()
        for row, (i, _) in enumerate(seqs):
            ion_probs[i] = probs[row]
    except Exception:
        # fallback: per-ion loop (also guards against batch shape surprises)
        logger.exception("batched transformer forward failed; falling back to per-ion loop")
        for i, seq in seqs:
            try:
                src_i = torch.from_numpy(seq[None, ...])
                mask_i = torch.zeros(1, seq.shape[0], dtype=torch.bool)
                with torch.no_grad():
                    p = torch.sigmoid(transformer(src_i, src_key_padding_mask=mask_i)).cpu().numpy()[0]
                ion_probs[i] = p
            except Exception as exc:  # noqa: BLE001
                logger.warning("ion %s failed in per-ion transformer pass: %s", i, exc)
                session.log("warning", f"ion {i} skipped (transformer forward): {exc}")
                skipped.append(i)
    return _finalize()


# ---------------------------------------------------------------------- #
# Step 4: knee detection
# ---------------------------------------------------------------------- #
def knee(store, session_id: str, element_symbol: str) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if session.ion_probs is None:
        raise PipelineError("run element classification (step 3) first", 400)
    if session.ion_probs_for_deiso != session.last_deisotope_hash:
        raise PipelineError(
            "element probabilities are stale for the current deisotoping; re-run step 3", 400)
    atomic = element_atomic_number(element_symbol)
    mask = session.trained_mask
    if mask is not None and not mask[atomic - 1]:
        raise PipelineError(
            f"element {element_symbol} (Z={atomic}) is masked at inference — it was "
            "absent from the training set, so no probability distribution exists for "
            "it; choose another element", 400)

    with session.lock:
        cached = session.knee_cache.get(element_symbol)
        if cached is not None and cached.get("for_deiso") == session.last_deisotope_hash:
            return dict(cached)

        col = session.ion_probs[:, atomic - 1]
        values = col[np.isfinite(col)]
        if values.size == 0:
            raise PipelineError("no classified ions available for knee detection", 400)
        threshold, knee_idx = find_knee_threshold_numpy(values)
        # Plot (like notebook plot_knee) shows probabilities sorted descending;
        # knee_idx is the position in this sorted array.
        sorted_values = np.sort(values)[::-1]
        result = {
            "element": element_symbol,
            "probs": [float(v) for v in sorted_values],
            "threshold": float(threshold),
            "knee_idx": int(knee_idx),
            "n_ions": int(values.size),
            "for_deiso": session.last_deisotope_hash,
        }
        session.knee_cache[element_symbol] = result
        return dict(result)


# ---------------------------------------------------------------------- #
# Step 5: threshold + per-point probabilities (highlight layer)
# ---------------------------------------------------------------------- #
def apply_threshold(store, session_id: str, params: ThresholdParams) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if session.ion_probs is None or session.ion_id is None:
        raise PipelineError("run deisotoping (step 2) and elements (step 3) first", 400)
    if session.ion_probs_for_deiso != session.last_deisotope_hash:
        raise PipelineError(
            "element probabilities are stale for the current deisotoping; re-run step 3", 400)
    atomic = element_atomic_number(params.element)
    mask = session.trained_mask
    if mask is not None and not mask[atomic - 1]:
        raise PipelineError(
            f"element {params.element} (Z={atomic}) is masked at inference — it was "
            "absent from the training set, so no probability highlight is available "
            "for it; choose another element", 400)

    if params.source == "manual":
        if params.manual_value is None:
            raise PipelineError("manual_value is required when source='manual'", 400)
        if not (0.0 < params.manual_value < 1.0):
            raise PipelineError("manual_value must be in (0, 1)", 400)
        threshold = float(params.manual_value)
    elif params.source == "auto":
        threshold = knee(store, session_id, params.element)["threshold"]
    else:
        raise PipelineError("source must be 'auto' or 'manual'", 400)

    point_probs = np.zeros(session.masses.size, dtype=np.float32)
    is_ion = session.ion_id >= 0
    if is_ion.any():
        col = session.ion_probs[:, atomic - 1]
        point_probs[is_ion] = col[session.ion_id[is_ion]].astype(np.float32)

    with session.lock:
        session.point_probs = point_probs
        session.point_probs_element = params.element
        session.threshold_state[params.element] = {
            "element": params.element,
            "source": params.source,
            "threshold": threshold,
            "set_at": time.time(),
        }

    above = np.where(is_ion & (point_probs > threshold))[0]
    mz_range = None
    if above.size:
        mz_range = [float(session.masses[above.min()]), float(session.masses[above.max()])]
    session.log("info", f"highlight: threshold={threshold:.3g} ({params.source}, {params.element}), "
                        f"{above.size} points above")
    return {
        "element": params.element,
        "source": params.source,
        "threshold": threshold,
        "n_points_above": int(above.size),
        "n_ions_above": int(np.unique(session.ion_id[above]).size) if above.size else 0,
        "mz_range": mz_range,
    }


# ---------------------------------------------------------------------- #
# Step 6: molecular formula determination
# ---------------------------------------------------------------------- #
def formulas(store, session_id: str, params: FormulaParams) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if session.ion_id is None or not session.ion_info:
        raise PipelineError("run deisotoping (step 2) first", 400)
    if not (0 <= params.ion_id < len(session.ion_info)):
        raise PipelineError(f"ion_id {params.ion_id} out of range (0..{len(session.ion_info) - 1})", 400)

    elements = list(params.elements.keys())
    if not elements:
        raise PipelineError("elements table is empty", 400)
    low_limits: List[int] = []
    high_limits: List[int] = []
    for el in elements:
        if not isinstance(el, str) or len(el) > 3:
            raise PipelineError(f"invalid element symbol {el!r}", 400)
        element_atomic_number(el)  # raises on unknown symbol
        lo, hi = params.elements[el]
        lo, hi = int(lo), int(hi)
        if lo < 0 or hi < lo:
            raise PipelineError(f"invalid limits for {el}: min={lo}, max={hi}", 400)
        low_limits.append(lo)
        high_limits.append(hi)

    groups: Dict[str, Tuple[int, int]] = dict(params.groups or {})
    group_names: List[str] = []
    group_low: List[int] = []
    group_high: List[int] = []
    for name, (glo, ghi) in groups.items():
        if not isinstance(name, str) or not name.strip():
            raise PipelineError("group formula must be a non-empty string", 400)
        try:
            Formula(name)
        except Exception:  # noqa: BLE001 - chemparse / mass calc reject unknown elements
            raise PipelineError(f"invalid group formula {name!r}", 400)
        glo, ghi = int(glo), int(ghi)
        if glo < 0 or ghi < glo:
            raise PipelineError(f"invalid limits for group {name}: min={glo}, max={ghi}", 400)
        group_names.append(name)
        group_low.append(glo)
        group_high.append(ghi)

    key = params_hash(params)
    with session.lock:
        cached = session.formulas_cache.get(key)
        if cached is not None and cached.get("for_deiso") == session.last_deisotope_hash:
            out = dict(cached)
            out["reused"] = True
            return out

    ion = session.ion_info[params.ion_id]
    target_mz = ion["mz"]
    # signed charge: the neutral mass behind m/z is |z|*m/z + z*m_e (core
    # convention: Formula.monoisotopic_mass = (M - z*m_e)/|z|); sign = polarity
    target_charge = _charge_sign(session) * float(ion["charge"])
    target_mass = abs(target_charge) * target_mz + target_charge * ELECTRON_MASS

    workers = max(1, min(params.num_workers, MAX_FORMULA_WORKERS))
    t0 = time.time()
    try:
        if group_names:
            # group units keep their internal element ratio; the core searches
            # the expanded element-total space (exact per-element mass anchor)
            candidates, skipped_pct = formula_generator_with_groups_parallel(
                elements, low_limits, high_limits,
                group_names, group_low, group_high,
                target_mass, params.mass_threshold_ppm,
                max_chunk_size=params.max_chunk_size, mode="max",
            )
        else:
            candidates, skipped_pct = formula_generator_parallel(
                ELEMENTS=elements,
                low_limits=low_limits,
                high_limits=high_limits,
                target_mass=target_mass,
                threshold=params.mass_threshold_ppm,
                num_workers=workers,
                max_chunk_size=params.max_chunk_size,
                mode="max",
            )
    except Exception as exc:  # noqa: BLE001
        logger.exception("formula generation failed")
        raise PipelineError(f"formula generation failed: {exc}", 500)
    if not candidates:
        raise PipelineError(
            f"no candidate formulas within +/-{params.mass_threshold_ppm} ppm of "
            f"m {target_mass:.4f}; increase the mass threshold or check the element limits",
            400,
        )

    spectrum = session.spectrum
    # np.quantile over an 8M-point spectrum costs ~70 ms — compute it ONCE per
    # formulas() call instead of once per candidate inside check_presence
    thr95 = float(np.quantile(session.ints, 0.95))

    def _candidate_formula_dict(candidate) -> Tuple[float, Dict[str, int]]:
        # old generator: [mass, counts aligned to ELEMENTS]; group generator:
        # [mass, atomic element dict] (groups already expanded, may contain
        # elements absent from the free ELEMENTS list)
        mass, second = candidate
        if isinstance(second, dict):
            return float(mass), {el: int(c) for el, c in second.items() if int(c) > 0}
        return float(mass), {el: int(c) for el, c in zip(elements, second) if int(c) > 0}

    def _validate(candidate):
        mass, formula_dict = _candidate_formula_dict(candidate)
        try:
            formula_obj = Formula(formula_dict, charge=target_charge)
            cosine_dist, _, _, delta = check_presence(spectrum, formula_obj,
                                                      peak_threshold=thr95)
            return {
                "formula": formula_obj.str_formula,
                "mass": mass,
                "delta_ppm": float(delta),
                "cosine": float(1.0 - cosine_dist),
            }
        except Exception:  # noqa: BLE001 - check_presence can fail on odd formulas
            return None

    validated = Parallel(n_jobs=workers, backend="loky", verbose=0, batch_size="auto")(
        delayed(_validate)(candidate) for candidate in candidates
    )
    ranked = [row for row in validated if row is not None]
    n_failed = len(validated) - len(ranked)
    ranked.sort(key=lambda row: (-row["cosine"], row["delta_ppm"]))
    ranked = [{"rank": i + 1, **row} for i, row in enumerate(ranked)]

    result = {
        "params_hash": key,
        "ion_id": params.ion_id,
        "target_mz": target_mz,
        "target_charge": target_charge,
        "target_mass": target_mass,
        "n_candidates": len(candidates),
        "n_valid": len(ranked),
        "n_failed": n_failed,
        "skipped_pct": float(skipped_pct),
        "elapsed_s": round(time.time() - t0, 3),
        "ranked": ranked,
        "for_deiso": session.last_deisotope_hash,
    }
    with session.lock:
        _cache_put(session.formulas_cache, key, result)
    session.log(
        "info",
        f"formulas ion {params.ion_id}: {len(ranked)}/{len(candidates)} validated "
        f"in {result['elapsed_s']:.2f}s (skipped {skipped_pct:.1f}% of search space)"
        + (f", groups={group_names}" if group_names else "")
        + (f", {n_failed} check failures" if n_failed else ""),
    )
    out = dict(result)
    out["reused"] = False
    return out


# ---------------------------------------------------------------------- #
# Step 7: compare chosen formula with the spectrum (Plotly figure)
# ---------------------------------------------------------------------- #
# Raw half-window (in Da) around each matched peak that is merged into a
# decimated compare window so the line passes through the peak apex.
MATCHED_NEIGHBOR_HALF_WIDTH = 0.01


def _merge_matched_points(
    masses: np.ndarray,
    ints: np.ndarray,
    real_masses: np.ndarray,
    real_ints: np.ndarray,
    x_left: float,
    x_right: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert the matched-peak points (the compare circles) into the trace.

    ``check_presence`` falls back to a *theoretical* mass when ``find_peaks``
    finds no peak in the vicinity (weak isotopologues), so circle coordinates
    are not always exact raw points; inserting them keeps every circle on the
    drawn line. m/z order is preserved, exact duplicates are dropped (the
    raw point wins, stable sort).
    """
    if real_masses.size == 0:
        return masses, ints
    real_masses = np.asarray(real_masses, dtype=np.float64)
    real_ints = np.asarray(real_ints, dtype=np.float64)
    sel = (real_masses >= x_left) & (real_masses <= x_right)
    if not sel.any():
        return masses, ints
    all_m = np.concatenate([np.asarray(masses, dtype=np.float64), real_masses[sel]])
    all_i = np.concatenate([np.asarray(ints, dtype=np.float64), real_ints[sel]])
    order = np.argsort(all_m, kind="stable")
    all_m, all_i = all_m[order], all_i[order]
    keep = np.concatenate([[True], np.diff(all_m) > 0])
    return all_m[keep], all_i[keep]


def compare(store, session_id: str, ion_id: int, formula_str: str, max_pts: Optional[int] = None,
            charge: Optional[float] = None) -> Dict[str, Any]:
    session = store.get(session_id)
    require_loaded(session)
    if session.ion_id is None or not session.ion_info:
        raise PipelineError("run deisotoping (step 2) first", 400)
    if not (0 <= ion_id < len(session.ion_info)):
        raise PipelineError(f"ion_id {ion_id} out of range", 400)
    if not formula_str or not formula_str.strip():
        raise PipelineError("formula is empty", 400)

    ion = session.ion_info[ion_id]
    if charge is None:
        target_charge = _charge_sign(session) * float(ion["charge"])
    else:
        target_charge = float(charge)
    if not 0 < abs(target_charge) <= 10:
        raise PipelineError("charge must be nonzero with |z| <= 10", 400)
    try:
        formula = Formula(formula_str.strip(), charge=target_charge)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"invalid formula {formula_str!r}: {exc}", 400)

    try:
        theo_masses, theo_ints = formula.isodistribution()
        theo_masses, theo_ints = del_isotopologues(theo_masses, theo_ints)
        cosine_dist, real_coords, matched_pct, mass_delta = check_presence(session.spectrum, formula)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"formula comparison failed: {exc}", 500)
    real_masses, real_ints = real_coords

    x_left = int(round(float(theo_masses[0]) - 1))
    x_right = int(round(float(theo_masses[-1]) + 1))
    # Shape-preserving (uniform-stride) window: relative intensities of the
    # isotopic cluster must match the real spectrum (peak-preserving decimation
    # would distort them). The window is small and server-fixed, so it is sent
    # exact (undecimated) whenever it fits COMPARE_HARD_MAX_PTS. When it does
    # not (dense low-m/z regions can hold >100k points in a few Da), the raw
    # neighborhoods around each matched peak are merged into the selection so
    # the drawn line still passes through every matched peak apex.
    lo, hi = window_slice(session.masses, x_left, x_right)
    n_in_window = hi - lo
    if max_pts is None:
        effective_max_pts = min(n_in_window, COMPARE_HARD_MAX_PTS)
    else:
        effective_max_pts = clamp_max_pts(max_pts, COMPARE_HARD_MAX_PTS)
    extra = None
    if n_in_window > effective_max_pts and real_masses.size:
        win_masses = session.masses[lo:hi]
        extra = np.concatenate([
            np.arange(
                int(np.searchsorted(win_masses, m - MATCHED_NEIGHBOR_HALF_WIDTH, side="left")),
                int(np.searchsorted(win_masses, m + MATCHED_NEIGHBOR_HALF_WIDTH, side="right")),
            )
            for m in real_masses
        ])
    window = uniform_window(
        session.masses, session.ints, x_left, x_right,
        effective_max_pts, hard_cap=COMPARE_HARD_MAX_PTS, extra=extra,
    )
    # every circle ("Matched peaks", full resolution) must sit exactly on the
    # experimental line — including theoretical fallbacks for weak peaks
    window["masses"], window["ints"] = _merge_matched_points(
        window["masses"], window["ints"],
        real_masses, real_ints, x_left, x_right,
    )

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(f"Experimental  (z={target_charge:g})",
                        f"Calculated  {formula.str_formula}"),
        vertical_spacing=0.12,
    )
    # --- row 1: experimental cluster ------------------------------------ #
    fig.add_trace(
        go.Scatter(x=window["masses"].tolist(), y=window["ints"].tolist(),
                   mode="lines", name="Experimental", line=dict(color="#222222", width=1),
                   hovertemplate="m/z %{x:.4f}<br>I %{y:.3g}<extra></extra>"),
        row=1, col=1,
    )
    # Theoretical isotope template on the experimental row: circles at the
    # theoretical positions, scaled so the theoretical base sits at the
    # experimental cluster base (max of the matched peak intensities; window
    # max if nothing matched) — deviations in m/z and intensity are visible
    # directly against the raw spectrum.
    scale = float(real_ints.max()) if real_ints.size else 0.0
    if not scale > 0:
        scale = float(window["ints"].max())
    fig.add_trace(
        go.Scatter(x=theo_masses.tolist(), y=[ti * scale for ti in theo_ints.tolist()],
                   mode="markers", name="Theoretical template",
                   marker=dict(color="orange", size=7, line=dict(color="black", width=0.5)),
                   hovertemplate="theo peak m/z %{x:.4f}<br>I %{y:.3g}<extra></extra>"),
        row=1, col=1,
    )
    # --- row 2: calculated isotope pattern (same line style as row 1) --- #
    for i, (tm, ti) in enumerate(zip(theo_masses.tolist(), theo_ints.tolist())):
        fig.add_trace(
            go.Scatter(x=[tm, tm], y=[0.0, ti], mode="lines",
                       name="Isotopic pattern", showlegend=False,
                       line=dict(color="#222222", width=1),
                       hovertemplate=f"m/z %{{x:.4f}}<br>rel. intensity {ti:.3f}<extra></extra>"),
            row=2, col=1,
        )
    # m/z labels above each isotope peak (as in notebook plot_compare)
    fig.add_trace(
        go.Scatter(x=theo_masses.tolist(), y=theo_ints.tolist(), mode="text",
                   text=[f"{m:.3f}" for m in theo_masses.tolist()],
                   textposition="top center",
                   showlegend=False, hoverinfo="skip",
                   textfont=dict(size=10)),
        row=2, col=1,
    )
    # --- metrics block: boxed, top-right, does not cover the data ------ #
    metrics = (
        f"\u0394 = {mass_delta:.2f} ppm<br>"
        f"Cos. dist. = {cosine_dist:.1e}<br>"
        f"Matched peaks = {matched_pct * 100:.1f} %"
    )
    # append (keep the subplot titles); direct assignment replaces the list —
    # update_layout(annotations=[...]) would merge element-wise and corrupt it
    fig.layout.annotations = list(fig.layout.annotations) + [
        dict(text=metrics, x=0.995, y=0.99, xref="paper", yref="paper",
             xanchor="right", yanchor="top", showarrow=False, align="left",
             bordercolor="#999999", borderwidth=1, borderpad=6,
             bgcolor="rgba(255,255,255,0.92)", font=dict(size=12)),
    ]
    fig.update_xaxes(range=[x_left, x_right], row=1, col=1)
    fig.update_xaxes(range=[x_left, x_right], row=2, col=1)
    fig.update_yaxes(title_text="Intensity", row=1, col=1)
    fig.update_yaxes(title_text="Relative intensity", range=[0, 1.15], row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=680,
        title=dict(text=f"{formula.str_formula}  (z = {target_charge:g})", x=0.05),
        showlegend=True,
        legend=dict(orientation="h", y=1.12, x=0.4),
        margin=dict(l=60, r=30, t=80, b=40),
    )
    return fig.to_plotly_json()
