"""Transparent Python port of the read-only vendor/energy_neuron.js (Virtual Brain v0.3).

UN-CALIBRATED ABSTRACTION (CALIBRATED = False), exactly as the vendor module documents.
Units: time ms, voltage mV, capacitance pF, current pA, charge fC, conductance nS, energy aJ.
All physiological parameter magnitudes are round abstract numbers, NOT fitted measurements.
The Na/K pump is a thermodynamic bookkeeping abstraction (net +1 charge moved outward per
cycle, metabolic energy cost per cycle), not a kinetic pump model.

This file was written independently for Phase 2 without modifying the vendor file or any
old VirtualBrain project. tools/compare_vendor_neuron.py runs the actual vendor JS via Node
and this Python port on identical option sets and input sequences and records max diffs.
"""
from __future__ import annotations

import copy
import math

UNITS = {
    "time": "ms", "voltage": "mV", "capacitance": "pF", "current": "pA",
    "charge": "fC", "conductance": "nS", "energy": "aJ",
    "identities": {
        "pA*ms": "fC", "pF*mV": "fC", "fC*mV": "aJ", "pF*mV^2": "aJ",
        "pA*mV*ms": "aJ", "nS*mV": "pA", "aJ/fC": "mV",
    },
    "calibrated": False,
    "note": ("Internally consistent SI-derived units (1 aJ = 1e-18 J). All physiological "
             "parameter magnitudes are uncalibrated abstract numbers, not measurements."),
}

PUMP_ABSTRACTION = {
    "naOut": 3, "kIn": 2, "netChargeOutPerCycle": 1, "calibrated": False,
    "note": ("3 Na+ out / 2 K+ in is represented as ONE net unit of positive charge moved OUT "
             "per cycle. No separate Na/K species, concentrations or kinetics are modeled."),
}

DEFAULT_PARAMS = {
    "CALIBRATED": False,
    "capacitancePF": 100.0,
    "leakConductanceNS": 5.0,
    "leakReversalMV": -70.0,
    "restingPotentialMV": -70.0,
    "thresholdMV": -55.0,
    "resetPotentialMV": -70.0,
    "refractoryMs": 2.0,
    "vMinMV": -150.0,
    "vMaxMV": 80.0,
    "pumpRateCyclesPerMs": 10.0,
    "pumpChargeFCPerCycle": 1.0,
    "pumpEnergyCostAJPerCycle": 100.0,
    "metabolicCapacityAJ": 1e7,
    "initialMetabolicAJ": 1e6,
    "maxAbsCurrentPA": 1e6,
    "maxMetabolicSupplyAJ": 1e12,
    "dtMs": 0.1,
}

REFRACTORY_EPS_MS = 1e-9


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _validate_params(p, dt_ms):
    for name in DEFAULT_PARAMS:
        if name == "CALIBRATED":
            continue
        if not _is_finite_number(p.get(name)):
            raise TypeError("Parameter %s must be a finite number, got %r" % (name, p.get(name)))
    if not (p["capacitancePF"] > 0):
        raise ValueError("capacitancePF must be > 0")
    if not (p["leakConductanceNS"] >= 0):
        raise ValueError("leakConductanceNS must be >= 0")
    if not (p["refractoryMs"] >= 0):
        raise ValueError("refractoryMs must be >= 0")
    if not (p["vMinMV"] < p["vMaxMV"]):
        raise ValueError("vMinMV must be < vMaxMV")
    if not (p["maxAbsCurrentPA"] > 0):
        raise ValueError("maxAbsCurrentPA must be > 0")
    if not (p["maxMetabolicSupplyAJ"] > 0):
        raise ValueError("maxMetabolicSupplyAJ must be > 0")
    if not (p["metabolicCapacityAJ"] > 0):
        raise ValueError("metabolicCapacityAJ must be > 0")
    if not (p["initialMetabolicAJ"] >= 0 and p["initialMetabolicAJ"] <= p["metabolicCapacityAJ"]):
        raise ValueError("initialMetabolicAJ must lie in [0, metabolicCapacityAJ]")
    if not (p["restingPotentialMV"] >= p["vMinMV"] and p["restingPotentialMV"] <= p["vMaxMV"]):
        raise ValueError("restingPotentialMV must lie within [vMinMV, vMaxMV]")
    if not (p["resetPotentialMV"] >= p["vMinMV"] and p["resetPotentialMV"] <= p["vMaxMV"]):
        raise ValueError("resetPotentialMV must lie within [vMinMV, vMaxMV]")
    if not (p["thresholdMV"] > p["vMinMV"]):
        raise ValueError("thresholdMV must be > vMinMV")
    if not (p["thresholdMV"] > p["resetPotentialMV"]):
        raise ValueError("thresholdMV must be > resetPotentialMV")
    u_thr = p["thresholdMV"] - p["leakReversalMV"]
    u_reset = p["resetPotentialMV"] - p["leakReversalMV"]
    if not (u_reset * u_reset <= u_thr * u_thr):
        raise ValueError("resetPotentialMV is farther from leakReversalMV than thresholdMV: "
                         "the reset would have to add capacitive energy (unsupported)")
    if not (p["pumpRateCyclesPerMs"] >= 0):
        raise ValueError("pumpRateCyclesPerMs must be >= 0")
    if not (p["pumpChargeFCPerCycle"] >= 0):
        raise ValueError("pumpChargeFCPerCycle must be >= 0")
    if not (p["pumpEnergyCostAJPerCycle"] > 0):
        raise ValueError("pumpEnergyCostAJPerCycle must be > 0 (a free pump could create work)")
    if not _is_finite_number(dt_ms) or not (float(dt_ms) > 0):
        raise ValueError("dtMs must be a finite number > 0")


class EnergyNeuron:
    def __init__(self, options=None):
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise TypeError("options must be an object/dict")
        params = dict(DEFAULT_PARAMS)
        cfg = {"dtMs": DEFAULT_PARAMS["dtMs"], "v0": None, "initialMetabolicAJ": None}

        def apply_param_overrides(obj):
            if not isinstance(obj, dict):
                raise TypeError("params overrides must be an object/dict")
            for key, val in obj.items():
                if key == "CALIBRATED":
                    continue
                if key == "dtMs":
                    cfg["dtMs"] = val
                elif key in DEFAULT_PARAMS:
                    params[key] = val

        for key, val in options.items():
            if key in ("params", "overrides"):
                apply_param_overrides(val)
            elif key == "dtMs":
                cfg["dtMs"] = val
            elif key in ("v0", "initialVMV"):
                cfg["v0"] = val
            elif key == "initialMetabolicAJ":
                cfg["initialMetabolicAJ"] = val
            elif key == "CALIBRATED":
                pass
            elif key in DEFAULT_PARAMS:
                params[key] = val

        params["CALIBRATED"] = False
        _validate_params(params, cfg["dtMs"])
        v0 = params["restingPotentialMV"] if cfg["v0"] is None else cfg["v0"]
        if not _is_finite_number(v0) or v0 < params["vMinMV"] or v0 > params["vMaxMV"]:
            raise ValueError("v0 must be finite and within [vMinMV, vMaxMV]")
        initial_metabolic = params["initialMetabolicAJ"] if cfg["initialMetabolicAJ"] is None else cfg["initialMetabolicAJ"]
        if (not _is_finite_number(initial_metabolic) or initial_metabolic < 0
                or initial_metabolic > params["metabolicCapacityAJ"]):
            raise ValueError("initialMetabolicAJ must be finite and within [0, metabolicCapacityAJ]")

        self.params = dict(params)
        self.dtMs = float(cfg["dtMs"])
        self._C = float(params["capacitancePF"])
        self._gL = float(params["leakConductanceNS"])
        self._EL = float(params["leakReversalMV"])
        self._dt_default = float(cfg["dtMs"])
        self.v = float(v0)
        self.spiked = False
        self.spikeCount = 0
        self._refractoryRemainingMs = 0.0
        self._timeMs = 0.0
        self._stepCount = 0
        self._lastDtMs = self._dt_default
        self._metabolicRemainingAJ = float(initial_metabolic)
        u_init = self.v - self._EL
        self._ledger = {
            "dtMs": self._dt_default,
            "calibrated": False,
            "energyReferenceMV": self._EL,
            "initialVMV": float(v0),
            "initialCapacitiveEnergyAJ": 0.5 * self._C * u_init * u_init,
            "charge": {
                "injectedFC": 0.0, "leakFC": 0.0, "pumpFC": 0.0, "spikeResetFC": 0.0,
                "boundaryFC": 0.0, "capacitiveChangeFC": 0.0, "residualFC": 0.0,
                "maxAbsResidualFC": 0.0,
            },
            "energy": {
                "externalWorkAJ": 0.0, "metabolicInputAJ": 0.0, "pumpWorkAJ": 0.0,
                "leakLossAJ": 0.0, "spikeResetLossAJ": 0.0, "boundaryLossAJ": 0.0,
                "capacitiveChangeAJ": 0.0, "residualAJ": 0.0, "maxAbsResidualAJ": 0.0,
                "pumpWasteAJ": 0.0, "systemResidualAJ": 0.0, "maxAbsSystemResidualAJ": 0.0,
                "capacitiveEnergyAJ": 0.5 * self._C * u_init * u_init,
            },
            "metabolic": {
                "initialRemainingAJ": float(initial_metabolic),
                "suppliedTotalAJ": 0.0, "spentTotalAJ": 0.0,
                "remainingAJ": float(initial_metabolic),
                "spilledTotalAJ": 0.0, "pumpCyclesTotal": 0.0,
            },
            "lastStep": None,
        }

    # ------------------------------------------------------------------ step
    def step(self, input_dict=None, dt_ms=None):
        if input_dict is None:
            input_dict = {}
        if dt_ms is None:
            dt_ms = self.dtMs
        if not _is_finite_number(dt_ms) or not (float(dt_ms) > 0):
            raise ValueError("step: dtMs must be a finite number > 0")
        if not isinstance(input_dict, dict):
            raise TypeError("step: input must be an object/dict")
        raw_current = input_dict.get("currentPA", 0)
        raw_supply = input_dict.get("metabolicSupplyAJ", 0)
        if not _is_finite_number(raw_current):
            raise TypeError("step: input.currentPA must be a finite number")
        if not _is_finite_number(raw_supply):
            raise TypeError("step: input.metabolicSupplyAJ must be a finite number")
        raw_current = float(raw_current)
        raw_supply = float(raw_supply)
        dt = float(dt_ms)
        p = self.params
        C, gL, EL = self._C, self._gL, self._EL

        applied_current = max(-p["maxAbsCurrentPA"], min(p["maxAbsCurrentPA"], raw_current))
        requested_supply = min(raw_supply, p["maxMetabolicSupplyAJ"]) if raw_supply > 0 else 0.0
        room = max(0.0, p["metabolicCapacityAJ"] - self._metabolicRemainingAJ)
        accepted_supply = min(requested_supply, room)
        spilled_supply = requested_supply - accepted_supply
        self._metabolicRemainingAJ += accepted_supply

        u0 = self.v - EL
        refractory_at_start = self._refractoryRemainingMs > REFRACTORY_EPS_MS
        if not refractory_at_start:
            self._refractoryRemainingMs = 0.0

        Qext = Qpump = Qleak = Qreset = Qboundary = 0.0
        Wext = Wpump = Lleak = Lreset = Lboundary = 0.0
        spent = 0.0
        cycles = 0.0
        step_spiked = False

        if refractory_at_start:
            uR = p["resetPotentialMV"] - EL
            Qext = applied_current * dt
            Qleak = gL * uR * dt
            Qpump = 0.0
            Qboundary = Qleak - Qext
            Wext = uR * Qext
            Lleak = uR * Qleak
            Lboundary = Wext - Lleak
            uFinal = uR
            self.v = p["resetPotentialMV"]
            self._refractoryRemainingMs -= dt
            if self._refractoryRemainingMs < REFRACTORY_EPS_MS:
                self._refractoryRemainingMs = 0.0
        else:
            D = C + (gL * dt) / 2.0
            QextSmooth = applied_current * dt
            u1Free = u0 + (QextSmooth - gL * u0 * dt) / D
            uMidFree = 0.5 * (u0 + u1Free)

            x = 0.0
            qCycle = p["pumpChargeFCPerCycle"]
            eCycle = p["pumpEnergyCostAJPerCycle"]
            if qCycle > 0 and p["pumpRateCyclesPerMs"] > 0 and self._metabolicRemainingAJ > 0:
                cPerFC = eCycle / qCycle
                xDesired = p["pumpRateCyclesPerMs"] * dt * qCycle
                xAvailable = self._metabolicRemainingAJ / cPerFC
                driving = cPerFC + uMidFree
                xThermo = 2.0 * D * driving if driving > 0 else 0.0
                x = min(xDesired, xAvailable, xThermo)
                if not (x > 0):
                    x = 0.0
            Qpump = -x
            cycles = x / qCycle if qCycle > 0 else 0.0
            spent = cycles * eCycle
            if spent > self._metabolicRemainingAJ:
                spent = self._metabolicRemainingAJ
                cycles = spent / eCycle if eCycle > 0 else 0.0
                Qpump = -cycles * qCycle
            u1 = u1Free + Qpump / D
            uMid = 0.5 * (u0 + u1)
            Qext = applied_current * dt
            Qleak = gL * uMid * dt
            Wext = uMid * Qext
            Wpump = uMid * Qpump
            Lleak = uMid * Qleak
            v1 = u1 + EL
            if v1 >= p["thresholdMV"]:
                step_spiked = True
                uR = p["resetPotentialMV"] - EL
                Qreset = C * (uR - u1)
                Lreset = 0.5 * C * (u1 * u1 - uR * uR)
                uFinal = uR
                self.v = p["resetPotentialMV"]
                self._refractoryRemainingMs = p["refractoryMs"]
            else:
                uMin = p["vMinMV"] - EL
                uMax = p["vMaxMV"] - EL
                uClamped = u1
                if uClamped < uMin:
                    uClamped = uMin
                elif uClamped > uMax:
                    uClamped = uMax
                if uClamped != u1:
                    Qboundary = C * (uClamped - u1)
                    Lboundary = 0.5 * C * (u1 * u1 - uClamped * uClamped)
                uFinal = uClamped
                self.v = uClamped + EL

        if spent > 0:
            self._metabolicRemainingAJ -= spent
            if self._metabolicRemainingAJ < 0:
                self._metabolicRemainingAJ = 0.0
            if self._metabolicRemainingAJ > p["metabolicCapacityAJ"]:
                self._metabolicRemainingAJ = p["metabolicCapacityAJ"]

        led = self._ledger
        led["metabolic"]["suppliedTotalAJ"] += accepted_supply
        led["metabolic"]["spilledTotalAJ"] += spilled_supply
        led["metabolic"]["spentTotalAJ"] += spent
        led["metabolic"]["remainingAJ"] = self._metabolicRemainingAJ
        led["metabolic"]["pumpCyclesTotal"] += cycles

        dCapFC = C * (uFinal - u0)
        dCapAJ = 0.5 * C * (uFinal * uFinal - u0 * u0)
        residualFC = dCapFC - (Qext + Qpump - Qleak + Qreset + Qboundary)
        residualAJ = dCapAJ - (Wext + Wpump - Lleak - Lreset - Lboundary)
        pumpWaste = spent - Wpump
        systemResidual = (dCapAJ + (accepted_supply - spent) + Lleak + Lreset + Lboundary
                          + pumpWaste - Wext - accepted_supply)

        q = led["charge"]
        q["injectedFC"] += Qext
        q["pumpFC"] += Qpump
        q["leakFC"] += Qleak
        q["spikeResetFC"] += Qreset
        q["boundaryFC"] += Qboundary
        q["capacitiveChangeFC"] += dCapFC
        q["residualFC"] += residualFC
        if abs(residualFC) > q["maxAbsResidualFC"]:
            q["maxAbsResidualFC"] = abs(residualFC)

        e = led["energy"]
        e["externalWorkAJ"] += Wext
        e["metabolicInputAJ"] += accepted_supply
        e["pumpWorkAJ"] += Wpump
        e["leakLossAJ"] += Lleak
        e["spikeResetLossAJ"] += Lreset
        e["boundaryLossAJ"] += Lboundary
        e["capacitiveChangeAJ"] += dCapAJ
        e["residualAJ"] += residualAJ
        if abs(residualAJ) > e["maxAbsResidualAJ"]:
            e["maxAbsResidualAJ"] = abs(residualAJ)
        e["pumpWasteAJ"] += pumpWaste
        e["systemResidualAJ"] += systemResidual
        if abs(systemResidual) > e["maxAbsSystemResidualAJ"]:
            e["maxAbsSystemResidualAJ"] = abs(systemResidual)
        e["capacitiveEnergyAJ"] = 0.5 * C * uFinal * uFinal

        if step_spiked:
            self.spikeCount += 1
        self.spiked = step_spiked
        self._timeMs += dt
        self._stepCount += 1
        self._lastDtMs = dt
        led["dtMs"] = dt

        led["lastStep"] = {
            "dtMs": dt, "spiked": step_spiked, "refractoryAtStart": refractory_at_start,
            "acceptedSupplyAJ": accepted_supply, "spilledSupplyAJ": spilled_supply,
            "requestedCurrentPA": raw_current, "appliedCurrentPA": applied_current,
            "pumpCycles": cycles, "metabolicSpentAJ": spent, "pumpWasteAJ": pumpWaste,
            "charge": {
                "injectedFC": Qext, "leakFC": Qleak, "pumpFC": Qpump,
                "spikeResetFC": Qreset, "boundaryFC": Qboundary,
                "capacitiveChangeFC": dCapFC, "residualFC": residualFC,
            },
            "energy": {
                "externalWorkAJ": Wext, "pumpWorkAJ": Wpump, "leakLossAJ": Lleak,
                "spikeResetLossAJ": Lreset, "boundaryLossAJ": Lboundary,
                "capacitiveChangeAJ": dCapAJ, "residualAJ": residualAJ,
                "systemResidualAJ": systemResidual,
            },
        }
        return {
            "v": self.v, "spiked": self.spiked, "spikeCount": self.spikeCount,
            "refractoryRemainingMs": self._refractoryRemainingMs,
            "metabolicRemainingAJ": self._metabolicRemainingAJ,
            "overpotentialMV": self.v - EL, "timeMs": self._timeMs,
            "stepCount": self._stepCount, "dtMs": dt,
        }

    def get_state(self):
        return {
            "v": self.v, "spiked": self.spiked, "spikeCount": self.spikeCount,
            "refractoryRemainingMs": self._refractoryRemainingMs,
            "metabolicRemainingAJ": self._metabolicRemainingAJ,
            "metabolicCapacityAJ": self.params["metabolicCapacityAJ"],
            "overpotentialMV": self.v - self._EL,
            "timeMs": self._timeMs, "stepCount": self._stepCount,
            "dtMs": self._lastDtMs, "calibrated": False,
        }

    def get_ledger(self):
        return copy.deepcopy(self._ledger)

    def to_snapshot(self):
        return {
            "params": dict(self.params),
            "dtMs": self._dt_default,
            "v": self.v,
            "spiked": self.spiked,
            "spikeCount": self.spikeCount,
            "refractoryRemainingMs": self._refractoryRemainingMs,
            "timeMs": self._timeMs,
            "stepCount": self._stepCount,
            "lastDtMs": self._lastDtMs,
            "metabolicRemainingAJ": self._metabolicRemainingAJ,
            "ledger": copy.deepcopy(self._ledger),
        }

    @classmethod
    def from_snapshot(cls, snap):
        p = snap["params"]
        opts = {"params": {k: v for k, v in p.items() if k != "CALIBRATED"},
                "dtMs": float(snap["lastDtMs"]),
                "initialMetabolicAJ": float(snap["metabolicRemainingAJ"])}
        obj = cls(opts)
        obj.params = dict(p)
        obj.dtMs = float(snap["dtMs"])
        obj._dt_default = float(snap["dtMs"])
        obj.v = float(snap["v"])
        obj.spiked = bool(snap["spiked"])
        obj.spikeCount = int(snap["spikeCount"])
        obj._refractoryRemainingMs = float(snap["refractoryRemainingMs"])
        obj._timeMs = float(snap["timeMs"])
        obj._stepCount = int(snap["stepCount"])
        obj._lastDtMs = float(snap["lastDtMs"])
        obj._metabolicRemainingAJ = float(snap["metabolicRemainingAJ"])
        obj._ledger = copy.deepcopy(snap["ledger"])
        return obj
